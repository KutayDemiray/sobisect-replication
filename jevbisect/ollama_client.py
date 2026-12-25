"""Minimal HTTP client for a local Ollama System One endpoint (no API key, no SDK).

The endpoint accepts the same JSON body as TypeSafe's ``system_one`` call::

    POST http://<host>:<port>/v1/systemone
    {"model": "...", "state": ..., "questions": {...}}

Only the Python standard library is used, so this works without ``typesafe_sdk``.
"""

import json
import time
import urllib.error
import urllib.request

DEFAULT_HOST = "localhost"
DEFAULT_PORT = 11434
DEFAULT_PATH = "/v1/systemone"
DEFAULT_OLLAMA_MODEL = "nimble"
DEFAULT_TIMEOUT = 300.0
RETRY_STATUSES = {429, 500, 502, 503, 504, 529}


class OllamaError(RuntimeError):
    """An HTTP or protocol failure; ``status`` is None for connection errors."""

    def __init__(self, message, status=None, body=None):
        super().__init__(message)
        self.status = status
        self.body = body


def build_url(host=DEFAULT_HOST, port=DEFAULT_PORT, path=DEFAULT_PATH, scheme="http"):
    if not isinstance(host, str) or not host.strip():
        raise ValueError("host must be a nonempty string")
    host = host.strip()
    if host.startswith(("http://", "https://")):
        raise ValueError("pass only the host or IP to --host; use --scheme for http/https")
    if not isinstance(port, int) or isinstance(port, bool) or not 1 <= port <= 65535:
        raise ValueError("port must be an integer in [1, 65535]")
    if scheme not in {"http", "https"}:
        raise ValueError("scheme must be http or https")
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"  # bare IPv6 literal
    if not path.startswith("/"):
        path = "/" + path
    return f"{scheme}://{host}:{port}{path}"


def _error_message(body):
    try:
        data = json.loads(body)
    except (TypeError, ValueError):
        return body.strip()[:500] if body else ""
    if isinstance(data, dict):
        error = data.get("error", data)
        if isinstance(error, dict):
            return str(error.get("message") or error)
        return str(error)
    return str(data)


class OllamaSystemOneClient:
    """Posts System One request bodies and returns the decoded JSON response."""

    def __init__(self, host=DEFAULT_HOST, port=DEFAULT_PORT, path=DEFAULT_PATH, scheme="http",
                 timeout=DEFAULT_TIMEOUT, max_retries=3):
        if timeout is not None and timeout <= 0:
            raise ValueError("timeout must be positive")
        if max_retries < 0:
            raise ValueError("max_retries must be nonnegative")
        self.url = build_url(host, port, path, scheme)
        self.timeout = timeout
        self.max_retries = max_retries

    def _post_once(self, body):
        data = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
        request = urllib.request.Request(
            self.url, data=data, method="POST",
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                text = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            text = exc.read().decode("utf-8", errors="replace")
            raise OllamaError(f"HTTP {exc.code} from {self.url}: {_error_message(text)}",
                              status=exc.code, body=text) from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            reason = getattr(exc, "reason", exc)
            raise OllamaError(f"Cannot reach {self.url}: {reason}") from exc
        try:
            decoded = json.loads(text)
        except ValueError as exc:
            raise OllamaError(f"Non-JSON response from {self.url}: {text[:200]!r}", body=text) from exc
        if not isinstance(decoded, dict):
            raise OllamaError(f"Unexpected response from {self.url}: {text[:200]!r}", body=text)
        if "error" in decoded and "answers" not in decoded:
            raise OllamaError(f"Error from {self.url}: {_error_message(text)}", body=text)
        return decoded

    def system_one(self, body):
        """POST one request body; retry transient HTTP/connection failures with backoff."""
        for attempt in range(self.max_retries + 1):
            try:
                return self._post_once(body)
            except OllamaError as exc:
                connection_error = exc.status is None and exc.body is None
                too_long = "too large to process" in str(exc)  # llama.cpp sends this as HTTP 500.
                transient = (connection_error or exc.status in RETRY_STATUSES) and not too_long
                if not transient or attempt == self.max_retries:
                    raise
                time.sleep(2 ** (attempt + 1))
        raise AssertionError("unreachable")


def extract_noul(response, question_id):
    """Return the Noul probability for ``question_id`` from a System One response.

    Expected shape (as in TypeSafe): ``{"answers": {qid: {"type": "noul", "noul": p}}}``.
    """
    answers = response.get("answers")
    if not isinstance(answers, dict) or question_id not in answers:
        raise OllamaError(f"Response lacks answers.{question_id}: {json.dumps(response)[:300]}")
    answer = answers[question_id]
    value = answer.get("noul") if isinstance(answer, dict) else answer
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise OllamaError(f"answers.{question_id} has no numeric noul: {json.dumps(answer)[:300]}")
    return value
