"""Explicit profile identity, separate from registered algorithms.

No registry aliases are registered. Legacy protocols keep method == algorithm;
only a protocol carrying this schema can attach an algorithm to a profile ID.
"""

from __future__ import annotations

import re

SCHEMA = "survey-profile-identity-1"
FIELD = "profile_identity_schema_version"
CURRENT_PROTOCOL_VERSION = "survey-v3.3"
PROTOCOL_VERSIONS = ("survey-v3.2", CURRENT_PROTOCOL_VERSION)
_NAME = re.compile(r"[a-z][a-z0-9_]*\Z")


def has_profile_identities(protocol):
    """Presence is explicit; an unknown/false marker is not a legacy protocol."""
    return FIELD in protocol


def historical_linear_profile(protocol, profile_id):
    """Identify the recorded method in the historical matrix, not a registry alias."""
    return (
        protocol.get("protocol_version") == "survey-v3.2"
        and profile_id == "lbe"
        and protocol.get("method_profiles", {}).get(profile_id, {}).get("algorithm") == "lbe"
    )


def validate_profile_identities(protocol):
    """Validate names and mappings before any data loading or model fitting."""
    if not has_profile_identities(protocol):
        profiles = protocol.get("method_profiles", {})
        if any(isinstance(value, dict) and "algorithm" in value for value in profiles.values()):
            raise ValueError(
                "profile algorithm mappings require the explicit profile identity schema"
            )
        return
    profiles = protocol["method_profiles"]
    if protocol[FIELD] != SCHEMA or protocol.get("protocol_version") not in PROTOCOL_VERSIONS:
        raise ValueError(f"profile identity schema requires one of {PROTOCOL_VERSIONS}")
    from ..core.base import BasePUClassifier
    from ..core.exceptions import RegistryError
    from ..registry import get_algorithm, get_algorithm_registry

    registered = get_algorithm_registry()
    reserved = {name: name for name in registered}
    reserved.update(
        {alias.lower(): name for name, meta in registered.items() for alias in meta.aliases}
    )
    reserved["pn_oracle"] = "pn_oracle"
    for profile_id, profile in profiles.items():
        if not isinstance(profile_id, str) or not _NAME.fullmatch(profile_id):
            raise ValueError("profile IDs must be safe lowercase identifiers")
        algorithm = profile.get("algorithm") if isinstance(profile, dict) else None
        if not isinstance(algorithm, str) or not _NAME.fullmatch(algorithm):
            raise ValueError("every draft profile requires an explicit canonical algorithm")
        if profile_id in reserved and reserved[profile_id] != algorithm:
            raise ValueError("profile cannot shadow a registered algorithm/oracle name")
        params = profile.get("params")
        if not isinstance(params, dict):
            raise ValueError("draft profile params must be an object")
        if profile.get("supervision", "pu_only") not in ("pu_only", "independent_clean_support"):
            raise ValueError("unknown profile supervision contract")
        if algorithm == "pn_oracle":
            if profile_id != "pn_oracle":
                raise ValueError("oracle profile aliases are not supported by this draft extension")
            continue
        if historical_linear_profile(protocol, profile_id):
            continue
        if algorithm not in registered:
            raise ValueError(f"unknown canonical profile algorithm: {algorithm}")
        try:
            klass = get_algorithm(algorithm)
        except RegistryError as error:
            raise ValueError(
                f"profile algorithm has no available classifier: {algorithm}"
            ) from error
        if not isinstance(klass, type) or not issubclass(klass, BasePUClassifier):
            raise ValueError("survey profiles require a PU classifier, not a prior estimator")
        if (
            algorithm in ("pulns", "lagam")
            and profile.get("supervision") != "independent_clean_support"
        ):
            raise ValueError(
                "support-dependent algorithm requires independent clean support declaration"
            )
        if (
            algorithm == "self_pu"
            and "require_validation" in params
            and type(params["require_validation"]) is not bool
        ):
            raise ValueError("Self-PU require_validation must be an explicit JSON boolean")
        full_meta = algorithm == "self_pu" and params.get("require_validation") is True
        if full_meta and profile_id == "self_pu":
            raise ValueError("full-meta needs a separate profile ID; self_pu stays no-meta")
        if profile_id == "self_pu_full_meta" and (algorithm != "self_pu" or not full_meta):
            raise ValueError(
                "self_pu_full_meta cannot label the no-meta ablation or another method"
            )
        if full_meta and (
            profile.get("supervision") != "independent_clean_support"
            or params.get("distillation_scope") != "paper_population"
        ):
            raise ValueError(
                "full-meta profile needs independent clean support and paper_population"
            )


def profile_algorithm(protocol, profile_id):
    """Resolve a profile without changing the registry or guessing from its name."""
    validate_profile_identities(protocol)
    if not has_profile_identities(protocol):
        return profile_id
    return protocol["method_profiles"][profile_id]["algorithm"]


def profile_manifest_identity(protocol, profile_id):
    """Only the new extension adds fields; old manifest identities stay unchanged."""
    if not has_profile_identities(protocol):
        return {}
    return {
        FIELD: SCHEMA,
        "profile_id": profile_id,
        "algorithm_id": profile_algorithm(protocol, profile_id),
    }


def is_clean_support_profile(protocol, profile_id) -> bool:
    """Whether a profile trains on the audited five-role clean-support product.

    One predicate, because three readers have to agree about it: the unit script
    decides from it whether ``--support-dir`` is required, the batch driver
    decides from it where a run's data comes from, and
    :func:`require_four_role_profile` refuses it without the artifact.  A driver
    that planned a support unit the script then refused (or the reverse) would be
    two different matrices wearing one protocol's name.

    A protocol without the profile-identity schema declares no support contract,
    so it answers ``False`` -- the same answer the four-role gate gives it.
    """
    if not has_profile_identities(protocol):
        return False
    algorithm = profile_algorithm(protocol, profile_id)
    profile = protocol["method_profiles"][profile_id]
    return (
        algorithm in ("pulns", "lagam")
        or profile.get("supervision") == "independent_clean_support"
        or (algorithm == "self_pu" and profile["params"].get("require_validation") is True)
    )


def profile_training_view_request(protocol, profile_id, requested):
    """Use the full-meta profile's OS adapter, not the ablation's TS default.

    The canonical Self-PU algorithm defaults to TS, but the versioned full-meta
    adapter is OS-only. Its separate TS adapter remains exploratory and rejects
    registry bindings. Resolve the *profile* before the algorithm in both CLI
    and resume planning so an unsupported TS request cannot enter the plan.
    Leave legacy defaults and other profiles unchanged.
    """
    if is_clean_support_profile(protocol, profile_id) and (
        profile_algorithm(protocol, profile_id) == "self_pu"
    ):
        if requested == "ts":
            raise ValueError(
                f"{profile_id} is an OS-only Survey clean-support profile; "
                "omit --os-or-ts or use --os-or-ts os."
            )
        if requested is None:
            return "os"
    return requested


def require_four_role_profile(protocol, profile_id, *, clean_support=False):
    """Do not use an alias to bypass the still-missing formal support adapter.

    ``clean_support`` is set only when the caller supplies an audited five-role
    artifact; without it these profiles must not run through the generic path.
    """
    if not has_profile_identities(protocol):
        return
    if historical_linear_profile(protocol, profile_id):
        raise ValueError("historical linear LBE runs with its original source revision")
    algorithm = profile_algorithm(protocol, profile_id)
    if is_clean_support_profile(protocol, profile_id) and not clean_support:
        raise ValueError(
            "clean-support profile requires the versioned five-role adapter; "
            "four-role execution unavailable"
        )
    if algorithm == "cvir" and not (
        protocol.get("protocol_version") in PROTOCOL_VERSIONS
        and protocol["method_profiles"][profile_id].get("execution_adapter") == "survey-backlog-1"
    ):
        raise ValueError(
            "CVIR requires a versioned per-view prior/pool adapter; generic execution unavailable"
        )


def valid_manifest_profile_identity(payload):
    """Check new artifact shape, not its algorithm mapping against a source matrix."""
    if not has_profile_identities(payload):
        return True
    if payload[FIELD] != SCHEMA or payload.get("protocol_version") not in PROTOCOL_VERSIONS:
        return False
    unit = payload.get("execution_unit")
    if not isinstance(unit, dict) or type(payload.get("seed")) is not int:
        return False
    for field in ("profile_id", "algorithm_id"):
        value = payload.get(field)
        if not isinstance(value, str) or not _NAME.fullmatch(value):
            return False
    return payload["profile_id"] == unit.get("method")
