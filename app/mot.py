"""DVSA MOT History lookups with aggregate-only counters.

Plates are used for a single API call, then discarded. Daily counters never
persist registration numbers — only aggregates on disk, and an in-memory
dedupe set for the current process.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

log = logging.getLogger("mot")

API_BASE = "https://history.mot.api.gov.uk"
DEFAULT_SCOPE = "https://tapi.dvsa.gov.uk/.default"
DEFAULT_TOKEN_URL = (
    "https://login.microsoftonline.com/"
    "a455b827-244f-4c97-b5b4-ce5d13b4d00c/oauth2/v2.0/token"
)


def normalize_plate(raw: str) -> str:
    return "".join(c for c in raw.upper() if c.isalnum())


@dataclass(frozen=True)
class MotResult:
    """Ephemeral lookup result — never written to disk with a plate."""

    status: str  # valid | not_valid | not_found | error | skipped
    expiry_date: str | None = None
    test_result: str | None = None
    detail: str | None = None
    make: str | None = None
    model: str | None = None
    colour: str | None = None


def _norm_make(raw: Any) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    return text.upper()


class MotClient:
    """OAuth + MOT History registration lookup."""

    def __init__(
        self,
        client_id: str,
        client_secret: str,
        api_key: str,
        token_url: str = DEFAULT_TOKEN_URL,
        scope: str = DEFAULT_SCOPE,
    ):
        self._client_id = client_id
        self._client_secret = client_secret
        self._api_key = api_key
        self._token_url = token_url
        self._scope = scope
        self._lock = threading.Lock()
        self._token: str | None = None
        self._token_expires = 0.0

    @classmethod
    def from_env(cls) -> MotClient | None:
        client_id = os.environ.get("MOT_CLIENT_ID", "").strip()
        client_secret = os.environ.get("MOT_CLIENT_SECRET", "").strip()
        api_key = os.environ.get("MOT_API_KEY", "").strip()
        if not (client_id and client_secret and api_key):
            return None
        return cls(
            client_id=client_id,
            client_secret=client_secret,
            api_key=api_key,
            token_url=os.environ.get("MOT_TOKEN_URL", DEFAULT_TOKEN_URL).strip()
            or DEFAULT_TOKEN_URL,
            scope=os.environ.get("MOT_SCOPE", DEFAULT_SCOPE).strip() or DEFAULT_SCOPE,
        )

    def _fetch_token(self) -> str:
        data = urllib.parse.urlencode(
            {
                "grant_type": "client_credentials",
                "client_id": self._client_id,
                "client_secret": self._client_secret,
                "scope": self._scope,
            }
        ).encode()
        req = urllib.request.Request(
            self._token_url,
            data=data,
            method="POST",
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            body = json.loads(resp.read().decode())
        token = body["access_token"]
        # Refresh a minute early; DVSA tokens are typically ~1 hour.
        expires_in = int(body.get("expires_in", 3600))
        self._token = token
        self._token_expires = time.time() + max(60, expires_in - 60)
        return token

    def _access_token(self) -> str:
        with self._lock:
            if self._token and time.time() < self._token_expires:
                return self._token
            return self._fetch_token()

    def lookup(self, registration: str) -> MotResult:
        plate = normalize_plate(registration)
        if not plate:
            return MotResult(status="error", detail="empty registration")

        url = f"{API_BASE}/v1/trade/vehicles/registration/{urllib.parse.quote(plate)}"
        try:
            token = self._access_token()
            req = urllib.request.Request(
                url,
                method="GET",
                headers={
                    "Authorization": f"Bearer {token}",
                    "X-API-Key": self._api_key,
                    "Accept": "application/json",
                },
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")
            if e.code == 404:
                return MotResult(status="not_found", detail="vehicle not found")
            log.warning("MOT lookup HTTP %s: %s", e.code, body[:200])
            return MotResult(status="error", detail=f"http_{e.code}")
        except Exception as e:
            log.warning("MOT lookup failed: %s", e)
            return MotResult(status="error", detail=type(e).__name__)

        return classify_vehicle(data)


def classify_vehicle(data: dict[str, Any], today: date | None = None) -> MotResult:
    """Decide MOT validity from a DVSA vehicle payload (no plate kept)."""
    today = today or date.today()
    tests = data.get("motTests") or []
    make = _norm_make(data.get("make"))
    model = _norm_make(data.get("model"))
    colour = _norm_make(data.get("primaryColour") or data.get("colour"))

    def _parse_day(raw: Any) -> date | None:
        if not raw:
            return None
        try:
            return date.fromisoformat(str(raw)[:10])
        except ValueError:
            return None

    if not tests:
        # New vehicles often have no tests yet — DVSA returns motTestDueDate.
        due = _parse_day(data.get("motTestDueDate"))
        if due is not None and due >= today:
            return MotResult(
                status="valid",
                expiry_date=due.isoformat(),
                detail="first_mot_not_due",
                make=make,
                model=model,
                colour=colour,
            )
        if due is not None:
            return MotResult(
                status="not_valid",
                expiry_date=due.isoformat(),
                detail="first_mot_overdue",
                make=make,
                model=model,
                colour=colour,
            )
        return MotResult(
            status="not_valid",
            detail="no_mot_tests",
            make=make,
            model=model,
            colour=colour,
        )

    latest = tests[0]
    test_result = str(latest.get("testResult") or "")
    expiry_date = _parse_day(latest.get("expiryDate"))

    if test_result.upper() == "PASSED" and expiry_date is not None and expiry_date >= today:
        return MotResult(
            status="valid",
            expiry_date=expiry_date.isoformat(),
            test_result=test_result,
            make=make,
            model=model,
            colour=colour,
        )

    return MotResult(
        status="not_valid",
        expiry_date=expiry_date.isoformat() if expiry_date else None,
        test_result=test_result or None,
        detail="expired_or_failed",
        make=make,
        model=model,
        colour=colour,
    )


class MotChecker:
    """Lookup + aggregate counters. Plates never written to disk."""

    def __init__(self, client: MotClient | None, log_dir: str | Path):
        self._client = client
        self._dir = Path(log_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._day: str | None = None
        self._seen: set[str] = set()
        self._counts = self._empty_counts()
        self._makes: dict[str, str] = {}
        self._makes_loaded = False

    @staticmethod
    def _empty_counts() -> dict[str, int]:
        return {
            "checked": 0,
            "valid": 0,
            "not_valid": 0,
            "not_found": 0,
            "errors": 0,
            "skipped_duplicate": 0,
        }

    def _path(self, day: str) -> Path:
        return self._dir / f"mot-stats-{day}.json"

    def _ensure_day(self, day: str) -> None:
        if self._day == day:
            return
        self._day = day
        self._seen = set()
        path = self._path(day)
        if path.exists():
            try:
                data = json.loads(path.read_text())
                counts = self._empty_counts()
                for k in counts:
                    counts[k] = int(data.get(k, 0))
                self._counts = counts
            except (OSError, ValueError, TypeError):
                self._counts = self._empty_counts()
        else:
            self._counts = self._empty_counts()

    def _persist(self) -> None:
        assert self._day is not None
        payload = {
            "date": f"{self._day[:4]}-{self._day[4:6]}-{self._day[6:]}",
            **self._counts,
            "updated": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        tmp = self._path(self._day).with_suffix(".tmp")
        tmp.write_text(json.dumps(payload) + "\n")
        tmp.replace(self._path(self._day))

    @property
    def enabled(self) -> bool:
        return self._client is not None

    def today_stats(self) -> dict[str, Any]:
        day = datetime.now().astimezone().strftime("%Y%m%d")
        with self._lock:
            self._ensure_day(day)
            return {
                "enabled": self.enabled,
                "date": f"{day[:4]}-{day[4:6]}-{day[6:]}",
                **self._counts,
            }

    def check(self, registration: str) -> MotResult:
        """Look up a plate, bump counters once per plate per day, discard plate."""
        if self._client is None:
            return MotResult(status="error", detail="mot_not_configured")

        plate = normalize_plate(registration)
        # Drop the caller's string from scope as soon as we have a normalised form.
        del registration
        if not plate:
            return MotResult(status="error", detail="empty registration")

        day = datetime.now().astimezone().strftime("%Y%m%d")
        with self._lock:
            self._ensure_day(day)
            if plate in self._seen:
                self._counts["skipped_duplicate"] += 1
                self._persist()
                self._load_makes()
                return MotResult(
                    status="skipped",
                    detail="duplicate_today",
                    make=self._makes.get(plate),
                )
            # Reserve the slot before the network call so concurrent OCR hits
            # on the same plate do not double-count.
            self._seen.add(plate)

        result = self._client.lookup(plate)

        with self._lock:
            self._ensure_day(day)
            if result.status == "valid":
                self._counts["checked"] += 1
                self._counts["valid"] += 1
            elif result.status == "not_valid":
                self._counts["checked"] += 1
                self._counts["not_valid"] += 1
            elif result.status == "not_found":
                self._counts["checked"] += 1
                self._counts["not_found"] += 1
            else:
                self._counts["errors"] += 1
                # Transient failure — allow a later retry for this plate.
                self._seen.discard(plate)
            self._persist()
            if result.make:
                self._makes[plate] = result.make
                self._persist_makes()

        return result

    def make_for(self, registration: str) -> str | None:
        plate = normalize_plate(registration)
        if not plate:
            return None
        with self._lock:
            self._load_makes()
            return self._makes.get(plate)

    def _makes_path(self) -> Path:
        return self._dir / "plate-makes.json"

    def _load_makes(self) -> None:
        if self._makes_loaded:
            return
        self._makes_loaded = True
        path = self._makes_path()
        if not path.exists():
            self._makes = {}
            return
        try:
            data = json.loads(path.read_text())
            if isinstance(data, dict):
                self._makes = {
                    normalize_plate(k): _norm_make(v)
                    for k, v in data.items()
                    if _norm_make(v)
                }
            else:
                self._makes = {}
        except (OSError, ValueError, TypeError):
            self._makes = {}

    def _persist_makes(self) -> None:
        path = self._makes_path()
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._makes, sort_keys=True) + "\n")
        tmp.replace(path)
