"""Adapters for forwarding confirmed orders to an external shop API."""

import json
import os
import urllib.error
import urllib.request
from typing import Any


class OrderApiError(Exception):
    """The configured order API could not accept an order."""


def submit_order(session_id: str, order: dict[str, Any]) -> dict[str, Any] | None:
    """POST a confirmed order; return None when no endpoint is configured."""
    url = os.getenv("ORDER_API_URL", "").strip()
    if not url:
        return None

    payload = json.dumps({"session_id": session_id, "order": order}).encode("utf-8")
    headers = {"Content-Type": "application/json", "Idempotency-Key": session_id}
    token = os.getenv("ORDER_API_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            body = response.read(65536).decode("utf-8", errors="replace")
            try:
                result = json.loads(body) if body else {}
            except json.JSONDecodeError:
                result = {"response": body}
            return result if isinstance(result, dict) else {"response": result}
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise OrderApiError("The order API could not be reached or rejected the request.") from exc

