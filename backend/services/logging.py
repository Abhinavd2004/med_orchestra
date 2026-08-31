"""Structured logging for MedOrchestrate.

JSON-lines structured logging over Python's stdlib `logging`, writing
one JSON object per line to BOTH stdout and a rotating file
(logs/medorchestrate.log, 5 MB x 3 backups) — stdout for whatever's
tailing the process live (a container's log driver, a terminal),
the file so logs survive even when nothing is capturing stdout.
backend/services/orchestrator.py calls log_event() once per agent call:
case_id, agent_name, iteration, status (success/failure/skipped),
latency_ms, and the confidence known at that point (if any).

redact_sensitive() is allowlist-based, not a blocklist: only fields
explicitly known to be safe (case_id, agent_name, iteration, status,
latency_ms, confidence, timestamp, error) are ever written to a log
line. Anything else — clinical_text, patient name/MRN/demographics,
free-text notes, labs, API keys, or any field not on the allowlist — is
dropped silently rather than logged or masked. For a prototype
handling clinical free text, "drop what we don't recognize" is safer
than "mask what we do recognize": a blocklist only catches PII/PHI
shapes someone thought to name in advance, while this allowlist can't
leak a field nobody anticipated. log_event() applies it automatically
to every record, so even a future call site that accidentally passes
`clinical_text=...` can't leak it — the field is dropped before the
line is ever written or forwarded to Langfuse.

Langfuse: OFF by default (LANGFUSE_ENABLED=false in .env). When
enabled, every log_event() call is also forwarded to Langfuse as a
lightweight event (see _send_to_langfuse()) — using only the same
already-redacted record written to stdout/file, never raw fields. The
`langfuse` package is imported lazily, only inside the enabled path, so
the app runs fine with it uninstalled entirely as long as
LANGFUSE_ENABLED stays false (the default). Any Langfuse failure
(missing package, bad credentials, network error) is caught and
swallowed — telemetry must never crash or block the pipeline.
"""

import json
import logging
import logging.handlers
import os
import sys
import time
from pathlib import Path

logger = logging.getLogger("medorchestrate")
logger.setLevel(logging.INFO)

LOG_DIR = Path("logs")

if not logger.handlers:
    _stdout_handler = logging.StreamHandler(sys.stdout)
    _stdout_handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_stdout_handler)

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    _file_handler = logging.handlers.RotatingFileHandler(
        LOG_DIR / "medorchestrate.log", maxBytes=5 * 1024 * 1024, backupCount=3
    )
    _file_handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_file_handler)

    logger.propagate = False


# Allowlist-based redaction (see module docstring for why allowlist,
# not blocklist). Add a field here ONLY after confirming it can never
# carry clinical free text or an identifier.
_ALLOWED_FIELDS = {
    "timestamp",
    "case_id",
    "agent_name",
    "iteration",
    "status",
    "latency_ms",
    "confidence",
    "error",
}


def redact_sensitive(data: dict) -> dict:
    """Return a copy of `data` containing only allowlisted fields.
    Everything else — clinical_text, patient identifiers, free-text
    notes, API keys, or any unrecognized field — is dropped."""
    return {key: value for key, value in data.items() if key in _ALLOWED_FIELDS}


LANGFUSE_ENABLED = os.environ.get("LANGFUSE_ENABLED", "false").strip().lower() == "true"

_langfuse_client = None
_langfuse_init_failed = False


def _get_langfuse_client():
    global _langfuse_client, _langfuse_init_failed
    if not LANGFUSE_ENABLED or _langfuse_init_failed:
        return None
    if _langfuse_client is None:
        try:
            from langfuse import Langfuse

            _langfuse_client = Langfuse()
        except Exception:
            _langfuse_init_failed = True
            return None
    return _langfuse_client


def _send_to_langfuse(record: dict) -> None:
    client = _get_langfuse_client()
    if client is None:
        return
    try:
        client.create_event(
            name=f"{record.get('agent_name', 'unknown')}.{record.get('status', 'unknown')}",
            metadata=record,
            level="ERROR" if record.get("status") == "failure" else "DEFAULT",
        )
    except Exception:
        pass  # best-effort telemetry; must never break the pipeline


def log_event(**fields) -> None:
    """Write one redacted JSON line (timestamp + whatever allowlisted
    fields the caller passes — case_id, agent_name, iteration, status,
    latency_ms, confidence, error) to stdout and the rotating log file,
    and forward it to Langfuse if LANGFUSE_ENABLED."""
    record = redact_sensitive({"timestamp": time.time(), **fields})
    logger.info(json.dumps(record))
    _send_to_langfuse(record)
