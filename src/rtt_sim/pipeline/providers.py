"""Classify RTT providers as NHS, independent sector or other, using NHS ODS roles.

NHS trust codes start with ``R``, so only the other codes are looked up in the
NHS Organisation Data Service (ODS) API. Each response is cached on disk, so a
refresh only queries codes it has not seen before.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable

import httpx

from rtt_sim.config import RAW_DIR, USER_AGENT

ODS_URL = "https://directory.spineservices.nhs.uk/ORD/2-0-0/organisations/{code}"
CACHE_DIR = RAW_DIR / "ods"

#: ODS role codes, from https://directory.spineservices.nhs.uk/ORD/2-0-0/roles
INDEPENDENT_ROLES = frozenset({"RO172", "RO176"})  # IS healthcare provider (and site)
NHS_ROLES = frozenset(
    {"RO197", "RO198", "RO57", "RO24", "RO107", "RO108"}
)  # trusts, FTs, care trusts


def classify_roles(record: dict) -> str:
    """Classify one ODS organisation record by its primary role.

    Args:
        record: Parsed JSON from the ODS ``organisations`` endpoint.

    Returns:
        ``"independent"``, ``"nhs"`` or ``"other"``.
    """
    roles = record.get("Organisation", {}).get("Roles", {}).get("Role", [])
    primary = [r.get("id") for r in roles if r.get("primaryRole")]
    ids = primary or [r.get("id") for r in roles]
    if any(i in INDEPENDENT_ROLES for i in ids):
        return "independent"
    if any(i in NHS_ROLES for i in ids):
        return "nhs"
    return "other"


def _lookup(client: httpx.Client, code: str) -> dict | None:
    cache = CACHE_DIR / f"{code}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    for attempt in range(3):
        try:
            response = client.get(ODS_URL.format(code=code))
            if response.status_code == 404:
                cache.write_text("{}", encoding="utf-8")
                return {}
            response.raise_for_status()
            cache.write_text(response.text, encoding="utf-8")
            return response.json()
        except (httpx.HTTPError, httpx.TransportError, ValueError):
            time.sleep(2**attempt)
    return None


def provider_types(codes: Iterable[str]) -> dict[str, str]:
    """Return a provider-type map for the given codes.

    Args:
        codes: Provider organisation codes seen in the extracts.

    Returns:
        Code to ``"nhs"``, ``"independent"`` or ``"other"``. ``R`` codes are NHS
        without a lookup; codes the API cannot resolve are ``"other"``.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, str] = {}
    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=30.0) as client:
        for code in sorted(set(codes)):
            if code.startswith("R"):
                out[code] = "nhs"
                continue
            record = _lookup(client, code)
            out[code] = classify_roles(record) if record else "other"
    return out
