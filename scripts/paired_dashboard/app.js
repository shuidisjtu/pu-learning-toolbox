"use strict";

const $ = (id) => document.getElementById(id);
const STATUS = {
  pending: ["等待调度", "neutral"], running: ["正在运行", "active"],
  completed: ["队列已验收", "good"], failed: ["运行失败", "error"],
  held: ["被门槛阻断", "warning"],
};
const LABELS = {adni: "ADNI 替代数据", mnist: "MNIST", cifar10: "CIFAR-10", fashion_mnist: "Fashion-MNIST"};
const ARM_STATUS = {receipt: ["单臂回执已写出", "good"], progress: ["存在训练日志", "active"], pending: ["尚无进度记录", "neutral"], unavailable: ["日志不可用", "warning"]};
let snapshot = null;
let selectedJob = null;
let busy = false;
let timer = null;
let networkError = null;
const rowNodes = new Map();
const gpuNodes = new Map();
const armNodes = new Map();

function node(tag, className, text) {
  const result = document.createElement(tag);
  if (className) result.className = className;
  if (text !== undefined) result.textContent = text;
  return result;
}
function put(id, value) { const content = String(value ?? "—"); if ($(id).textContent !== content) $(id).textContent = content; }
function badge(element, text, color = "neutral") { if (element.textContent !== text) element.textContent = text; element.className = `badge ${color}`; }
function duration(seconds) {
  if (!Number.isFinite(seconds)) return "未知";
  const n = Math.max(0, Math.floor(seconds));
  if (n < 60) return `${n} 秒`;
  if (n < 3600) return `${Math.floor(n / 60)} 分 ${n % 60} 秒`;
  return `${Math.floor(n / 3600)} 小时 ${Math.floor(n % 3600 / 60)} 分`;
}
function dataset(value) { return LABELS[value] || value; }
function clipped(value) { return Math.max(0, Math.min(100, Number(value) || 0)); }
function logText(element, text) {
  if (element.textContent === text) return;
  const top = element.scrollTop;
  const left = element.scrollLeft;
  element.textContent = text;
  element.scrollTop = top;
  element.scrollLeft = left;
}
function updateOptions(id, values, label) {
  const select = $(id);
  const options = [...new Set(values)].sort();
  if (select.dataset.options === JSON.stringify(options)) return;
  const value = select.value;
  select.replaceChildren(node("option", "", label));
  select.firstElementChild.value = "";
  for (const option of options) {
    const item = node("option", "", id === "dataset-filter" ? dataset(option) : option);
    item.value = option;
    select.append(item);
  }
  select.value = options.includes(value) ? value : "";
  select.dataset.options = JSON.stringify(options);
}

function displayNotices() {
  const messages = [];
  if (networkError) messages.push(`连接异常：${networkError}。${snapshot?.available ? "下方保留上次成功快照，并非实时状态。" : "请确认本机服务与端口转发仍在运行。"}`);
  if (snapshot?.available) {
    if (snapshot.queue.stale) messages.push("控制器心跳已过期或缺失。任务状态是最后记录，请检查后台控制器；不要据此判断训练仍在运行。");
    if (snapshot.queue.paused) messages.push("队列已暂停新任务调度；已启动的任务不会因 PAUSE 标记而停止。");
    if (snapshot.queue.dispatch_error) messages.push(`调度异常：${snapshot.queue.dispatch_error}`);
    for (const warning of snapshot.warnings || []) messages.push(warning);
  }
  $("notice").hidden = !messages.length;
  put("notice", messages.join("\n"));
  $("notice").className = `notice${networkError || snapshot?.queue?.dispatch_error ? " error" : ""}`;
  if (networkError) badge($("connection"), "连接中断 · 旧快照", "error");
  else if (!snapshot?.available) badge($("connection"), "数据不可用", "warning");
  else if (!$("auto-refresh").checked) badge($("connection"), "自动刷新已暂停", "neutral");
  else badge($("connection"), "数据连接正常", "good");
}

function renderOverview(data) {
  const q = data.queue;
  const counts = q.counts;
  const complete = clipped(q.completed_percent);
  put("percent", `${complete.toFixed(complete === Math.floor(complete) ? 0 : 1)}%`);
  put("pair-total", `${counts.completed} / ${q.total} 对`);
  $("completion-progress").value = complete;
  put("count-total", q.total);
  put("fit-total", `对 · ${q.planned_fits} 次计划训练`);
  for (const key of Object.keys(STATUS)) put(`count-${key}`, counts[key] ?? 0);
  badge($("mode"), q.mode === "probe" ? "PROBE · 工程短测" : q.mode === "full" ? "FULL · 完整预算" : `${q.mode || "未知"} · 查看任务模式`, q.mode === "probe" ? "warning" : "neutral");
  const health = q.complete ? ["队列全部验收", "good"] : q.paused ? ["暂停新调度", "warning"] : q.stale ? ["心跳需检查", "warning"] : q.dispatch_error ? ["调度异常", "error"] : ["心跳有效", "good"];
  badge($("queue-state"), ...health);
  put("heartbeat", q.heartbeat_age_seconds === null ? "未记录" : `${duration(q.heartbeat_age_seconds)}前${q.complete ? "（已结束）" : ""}`);
  put("device-policy", `${String(q.device).toUpperCase()} / ${q.max_parallel} 对`);
  put("source-commit", q.source_commit ? q.source_commit.slice(0, 12) : "未记录");
  $("source-commit").title = q.source_commit || "";
  put("eta-note", q.eta_note || "剩余时间暂无可靠估计；不同算法、阶段与共享 GPU 的耗时不可直接外推。");
  put("root-path", data.root);
}

function makeGPU() {
  const card = node("article", "gpu-card");
  const top = node("div", "gpu-top");
  const title = node("strong"); const pool = node("span", "badge neutral");
  top.append(title, pool);
  const name = node("p", "gpu-name");
  const utilization = measure("GPU 使用率", false);
  const memory = measure("显存占用", true);
  const ownership = node("p", "gpu-ownership");
  card.append(top, name, utilization.element, memory.element, ownership);
  return {card, title, pool, name, utilization, memory, ownership};
}
function measure(label, memory) {
  const element = node("div", `gpu-measure${memory ? " memory" : ""}`);
  const heading = node("div"); const value = node("strong");
  heading.append(node("span", "", label), value);
  const progress = node("progress"); progress.max = 100; progress.value = 0;
  progress.setAttribute("aria-label", label);
  element.append(heading, progress);
  return {element, value, progress};
}
function renderGPUs(data) {
  const telemetry = data.telemetry;
  const message = !telemetry.available ? `GPU 遥测不可用：${telemetry.error || "无法读取设备信息"}。不将缺失值显示为 0%。` : !telemetry.devices.length ? "当前未返回 GPU 设备。CPU 队列无需 GPU。" : "";
  $("gpu-notice").hidden = !message;
  put("gpu-notice", message);
  const keep = new Set();
  for (const g of telemetry.available ? telemetry.devices : []) {
    const key = String(g.index); keep.add(key);
    if (!gpuNodes.has(key)) { const created = makeGPU(); gpuNodes.set(key, created); $("gpu-grid").append(created.card); }
    const item = gpuNodes.get(key);
    item.card.className = `gpu-card${g.in_pool ? " in-pool" : ""}`;
    item.title.textContent = `GPU ${g.index}`;
    badge(item.pool, g.in_pool ? "允许调度" : "不在本队列池内", g.in_pool ? "good" : "neutral");
    item.name.textContent = g.name;
    item.utilization.value.textContent = `${g.util}%`;
    item.utilization.progress.value = clipped(g.util);
    const total = g.used_mib + g.free_mib;
    item.memory.value.textContent = `${(g.used_mib / 1024).toFixed(1)} / ${(total / 1024).toFixed(1)} GiB`;
    item.memory.progress.value = total > 0 ? clipped(g.used_mib / total * 100) : 0;
    item.ownership.textContent = g.owned_jobs.length ? `本队列记录任务：${g.owned_jobs.map((id) => `#${id}`).join("、")}` : "当前无本队列任务记录 · 设备可能被其他进程使用";
  }
  for (const [key, item] of gpuNodes) if (!keep.has(key)) { item.card.remove(); gpuNodes.delete(key); }
}

function makeRow(id) {
  const tr = node("tr"); const cells = Array.from({length: 6}, () => node("td"));
  tr.append(...cells);
  const method = node("span", "job-method mono"); const job = node("span", "subline"); cells[0].append(method, job);
  const datasetName = node("span"); const params = node("span", "subline mono"); cells[1].append(datasetName, params);
  const state = node("span", "badge"); const retry = node("span", "subline"); cells[2].append(state, retry);
  const device = node("span"); const elapsed = node("span", "subline"); cells[3].append(device, elapsed);
  const frozen = node("span", "arm-summary"); const trainable = node("span", "arm-summary"); cells[4].append(frozen, trainable);
  const button = node("button", "detail-button", "查看详情");
  button.type = "button"; button.setAttribute("aria-controls", "job-detail");
  button.addEventListener("click", () => { selectedJob = id; renderRows(); renderDetail(); $("detail-title").focus({preventScroll: true}); $("job-detail").scrollIntoView({block: "nearest"}); });
  cells[5].append(button);
  return {tr, method, job, datasetName, params, state, retry, device, elapsed, frozen, trainable, button};
}
function filteredJobs() {
  const search = $("search").value.trim().toLowerCase();
  return (snapshot?.jobs || []).filter((job) =>
    (!$("status-filter").value || job.status === $("status-filter").value) &&
    (!$("dataset-filter").value || job.dataset === $("dataset-filter").value) &&
    (!$("method-filter").value || job.method === $("method-filter").value) &&
    (!search || `${job.job_index} ${job.method} ${job.dataset} ${dataset(job.dataset)} seed ${job.seed} c ${job.c}`.toLowerCase().includes(search)));
}
function renderRows() {
  const visible = filteredJobs(); const allowed = new Set(visible.map((j) => j.job_index)); const keep = new Set();
  for (const job of snapshot?.jobs || []) {
    const id = job.job_index; keep.add(id);
    if (!rowNodes.has(id)) { const created = makeRow(id); rowNodes.set(id, created); $("job-rows").append(created.tr); }
    const row = rowNodes.get(id); row.tr.hidden = !allowed.has(id); row.tr.classList.toggle("selected", selectedJob === id);
    row.method.textContent = job.method; row.job.textContent = `#${id} · ${job.mode === "probe" ? "PROBE 短测" : job.mode}`;
    row.datasetName.textContent = dataset(job.dataset); row.params.textContent = `c=${job.c} · seed=${job.seed}`;
    badge(row.state, ...(STATUS[job.status] || [job.status, "neutral"]));
    row.retry.textContent = job.retry_in_seconds > 0 ? `冷却剩余 ${duration(job.retry_in_seconds)}` : job.reason ? job.reason : "";
    row.retry.title = job.reason || "";
    row.device.textContent = job.device || "尚未分配";
    row.elapsed.textContent = job.elapsed_seconds === null ? "尚无用时记录" : `${job.status === "completed" ? "两臂训练" : "本次已用"} ${duration(job.elapsed_seconds)}`;
    for (const arm of ["frozen", "trainable"]) {
      const detail = (job.arms || []).find((a) => a.name === arm);
      row[arm].textContent = `${arm === "frozen" ? "冻结" : "训练"}：${detail?.progress || "尚未开始"}`;
      row[arm].title = row[arm].textContent;
    }
    row.button.setAttribute("aria-label", `查看任务 ${id} ${job.method} 的详情`);
    row.button.setAttribute("aria-expanded", String(selectedJob === id));
  }
  for (const [id, row] of rowNodes) if (!keep.has(id)) { row.tr.remove(); rowNodes.delete(id); }
  put("filtered-count", `${visible.length} / ${snapshot?.jobs.length || 0} 对任务`);
  $("no-matches").hidden = visible.length > 0;
}
function renderDetail() {
  const job = snapshot?.jobs.find((item) => item.job_index === selectedJob);
  $("job-detail").hidden = !job;
  if (!job) return;
  put("detail-title", `#${job.job_index} · ${job.method}`);
  put("detail-meta", `${dataset(job.dataset)} · c=${job.c} · seed=${job.seed} · ${job.mode} · ${job.attempt_count} 次 attempt · ${job.device || "未分配设备"}`);
  const reason = [job.error && `错误：${job.error}`, job.reason && `等待原因：${job.reason}`, job.retry_in_seconds > 0 && `冷却剩余：${duration(job.retry_in_seconds)}`].filter(Boolean).join("\n");
  $("detail-reason").hidden = !reason; put("detail-reason", reason);
  for (const arm of job.arms || []) {
    if (!armNodes.has(arm.name)) {
      const box = node("article", "arm-detail"); const heading = node("div", "arm-heading"); const title = node("h3"); const state = node("span", "badge neutral");
      heading.append(title, state); const progress = node("p", "arm-progress"); const log = node("pre"); log.tabIndex = 0;
      box.append(heading, progress, log); $("arm-details").append(box); armNodes.set(arm.name, {box, title, state, progress, log});
    }
    const item = armNodes.get(arm.name);
    item.title.textContent = arm.name === "frozen" ? "Frozen · 冻结编码器" : "Trainable · 可训练编码器";
    badge(item.state, ...(ARM_STATUS[arm.status] || [arm.status || "未知", "neutral"]));
    item.progress.textContent = arm.progress || "尚无训练进度";
    logText(item.log, arm.log_tail || "尚无可读取的 epoch 日志。任务可能尚未开始或处于准备阶段。");
  }
  for (const [name, item] of armNodes) if (!(job.arms || []).some((arm) => arm.name === name)) { item.box.remove(); armNodes.delete(name); }
  logText($("console-tail"), job.console_tail || "尚无可读取的控制台日志。");
}

function render(data) {
  $("workspace").hidden = !data.available;
  $("empty-state").hidden = data.available;
  $("download").disabled = !data.available;
  put("updated", `快照时间 ${new Date(data.generated_at * 1000).toLocaleTimeString("zh-CN", {hour12: false})}`);
  if (!data.available) {
    put("empty-title", "暂时无法读取队列");
    put("empty-description", `${data.error || "队列文件尚未就绪"}。请检查启动命令的 --root，以及 queue_manifest.json 和 queue_state.json。旧格式实验不会自动导入。`);
    put("root-path", data.root || "未读取到队列路径");
  } else {
    renderOverview(data); renderGPUs(data);
    updateOptions("dataset-filter", data.jobs.map((job) => job.dataset), "全部数据集");
    updateOptions("method-filter", data.jobs.map((job) => job.method), "全部方法");
    renderRows(); renderDetail();
  }
  displayNotices();
}
function schedule() {
  clearTimeout(timer);
  if ($("auto-refresh").checked) timer = setTimeout(refresh, 5000);
}
async function refresh() {
  if (busy) return;
  busy = true; clearTimeout(timer); $("refresh").disabled = true; $("refresh").textContent = "正在刷新…";
  const controller = new AbortController(); const timeout = setTimeout(() => controller.abort(), 30000);
  try {
    const response = await fetch("/api/status", {cache: "no-store", signal: controller.signal});
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    if (data.schema !== "paired-image-dashboard-v1" || typeof data.available !== "boolean") throw new Error("状态接口格式不匹配");
    if (data.available && (!data.queue || !Array.isArray(data.jobs) || !data.telemetry)) throw new Error("状态接口缺少必要字段");
    snapshot = data; networkError = null; render(data);
  } catch (error) {
    networkError = error.name === "AbortError" ? "请求超时" : error.message;
    if (!snapshot) { put("empty-title", "无法连接状态服务"); put("empty-description", "请确认服务仍在运行，VS Code 端口转发已连接，再点击“刷新数据”重试。"); }
    displayNotices();
  } finally {
    clearTimeout(timeout); busy = false; $("refresh").disabled = false; $("refresh").textContent = "刷新数据"; schedule();
  }
}

$("refresh").addEventListener("click", refresh);
function updateNavigation() {
  const active = location.hash || "#overview";
  for (const link of document.querySelectorAll(".sidebar nav a")) {
    if (link.getAttribute("href") === active) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  }
}
window.addEventListener("hashchange", updateNavigation);
updateNavigation();
$("auto-refresh").addEventListener("change", () => { schedule(); displayNotices(); });
for (const id of ["search", "status-filter", "dataset-filter", "method-filter"]) $(id).addEventListener(id === "search" ? "input" : "change", renderRows);
$("reset-filters").addEventListener("click", () => { for (const id of ["search", "status-filter", "dataset-filter", "method-filter"]) $(id).value = ""; renderRows(); });
$("close-detail").addEventListener("click", () => { const previous = selectedJob; selectedJob = null; renderRows(); renderDetail(); rowNodes.get(previous)?.button.focus({preventScroll: true}); });
$("download").addEventListener("click", () => {
  if (!snapshot?.available) return;
  const content = {...snapshot, download_notice: "运行状态快照，不是经过重新核验的实验结果交付。", connection_error_at_download: networkError};
  const url = URL.createObjectURL(new Blob([JSON.stringify(content, null, 2)], {type: "application/json;charset=utf-8"}));
  const link = node("a"); link.href = url; link.download = `pu-queue-status-${new Date(snapshot.generated_at * 1000).toISOString().replace(/[:.]/g, "-")}.json`;
  document.body.append(link); link.click(); link.remove(); setTimeout(() => URL.revokeObjectURL(url), 1000);
});
refresh();
