"""Test local dashboard routes and read-only network boundaries."""

import json
import threading
from http.client import HTTPConnection

import pytest

from scripts import serve_paired_image_dashboard as viewer

pytestmark = pytest.mark.unit


@pytest.fixture
def server(tmp_path, monkeypatch):
    calls = []

    def status(root):
        calls.append(root)
        return {"available": True, "root": str(root)}

    monkeypatch.setattr(viewer, "snapshot", status)
    app = viewer.create_server(tmp_path, 0)
    thread = threading.Thread(target=app.serve_forever, daemon=True)
    thread.start()
    yield app, tmp_path, calls
    app.shutdown()
    app.server_close()
    thread.join(timeout=5)


def request(server, path="/api/status", *, method="GET", headers=None):
    connection = HTTPConnection("127.0.0.1", server[0].server_port, timeout=5)
    try:
        connection.request(method, path, headers=headers or {})
        response = connection.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        connection.close()


def test_basic_determ_status_is_cached_and_does_not_write(server):
    first, second = request(server), request(server)
    assert first[0] == second[0] == 200
    assert first[2] == second[2]
    assert json.loads(first[2])["root"] == str(server[1])
    assert len(server[2]) == 1
    assert list(server[1].iterdir()) == []
    assert server[0].server_address[0] == "127.0.0.1"


@pytest.mark.parametrize("path", ["/", "/style.css", "/app.js"])
def test_param_basic_assets_have_safe_headers(server, path):
    code, headers, body = request(server, path)
    assert code == 200 and body
    assert headers["Cache-Control"] == "no-store"
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]
    assert "Access-Control-Allow-Origin" not in headers


@pytest.mark.parametrize("path", ["/../queue_state.json", "/%2e%2e/secret", "/api/launch"])
def test_param_edge_nonallowlisted_paths_refused(server, path):
    assert request(server, path)[0] == 404


@pytest.mark.parametrize(
    "headers",
    [
        {"Host": "evil.example"},
        {"Origin": "https://evil.example"},
        {"Sec-Fetch-Site": "cross-site"},
    ],
)
def test_param_edge_cross_origin_refused(server, headers):
    assert request(server, headers=headers)[0] == 403
    assert not server[2]


def test_edge_writes_refused_and_root_query_ignored(server):
    assert request(server, method="POST")[0] == 405
    assert request(server, "/api/status?root=/other")[0] == 200
    assert server[2] == [server[1]]


def test_basic_forwarded_local_port_can_differ(server):
    assert (
        request(server, headers={"Host": "localhost:9876", "Origin": "http://localhost:9876"})[0]
        == 200
    )


@pytest.mark.parametrize("port", ["-1", "65536"])
def test_param_edge_invalid_port_rejected(port, tmp_path):
    with pytest.raises(SystemExit) as error:
        viewer.main(["--root", str(tmp_path), "--port", port])
    assert error.value.code == 2
