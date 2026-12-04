import json
import logging
from collections import Counter
from datetime import datetime, timezone
from numbers import Integral
from threading import Lock
from time import perf_counter
from typing import Any, Callable, TypeVar

T = TypeVar("T")


class JsonEventFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "event": record.getMessage(),
            **getattr(record, "event_fields", {}),
        }
        return json.dumps(payload, separators=(",", ":"), default=str)


_logger = logging.getLogger("budget_tracker.telemetry")
_logger.setLevel(logging.INFO)
_logger.propagate = False
if not _logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(JsonEventFormatter())
    _logger.addHandler(_handler)


class RuntimeMetrics:
    def __init__(self) -> None:
        self._lock = Lock()
        self._counters: Counter[str] = Counter()
        self._timings: dict[str, dict[str, float | int]] = {}
        self._token_usage: Counter[str] = Counter()

    def increment(self, name: str, amount: int = 1) -> None:
        with self._lock:
            self._counters[name] += amount

    def observe(self, name: str, duration_ms: float) -> None:
        with self._lock:
            timing = self._timings.setdefault(
                name,
                {"count": 0, "total_ms": 0.0, "max_ms": 0.0},
            )
            timing["count"] += 1
            timing["total_ms"] += duration_ms
            timing["max_ms"] = max(timing["max_ms"], duration_ms)

    def add_tokens(self, name: str, amount: int) -> None:
        with self._lock:
            self._token_usage[name] += amount

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            timings = {}
            for name, timing in self._timings.items():
                count = int(timing["count"])
                total_ms = float(timing["total_ms"])
                timings[name] = {
                    "count": count,
                    "total_ms": round(total_ms, 3),
                    "average_ms": round(total_ms / count, 3),
                    "max_ms": round(float(timing["max_ms"]), 3),
                }
            return {
                "counters": dict(self._counters),
                "latency_ms": timings,
                "token_usage": dict(self._token_usage),
            }


metrics = RuntimeMetrics()


def _token_count(value: Any) -> int | None:
    if isinstance(value, Integral) and not isinstance(value, bool):
        return int(value)
    return None


def log_event(event: str, **fields: Any) -> None:
    _logger.info(event, extra={"event_fields": fields})


def instrument_call(
    operation: str,
    callback: Callable[[], T],
    **fields: Any,
) -> T:
    started_at = perf_counter()
    try:
        result = callback()
    except Exception as exc:
        duration_ms = (perf_counter() - started_at) * 1000
        metrics.increment(f"{operation}_attempts_total")
        metrics.increment(f"{operation}_failures_total")
        metrics.observe(f"{operation}_duration_ms", duration_ms)
        log_event(
            f"{operation}_completed",
            outcome="error",
            duration_ms=round(duration_ms, 3),
            error_type=type(exc).__name__,
            **fields,
        )
        raise

    duration_ms = (perf_counter() - started_at) * 1000
    metrics.increment(f"{operation}_attempts_total")
    metrics.increment(f"{operation}_successes_total")
    metrics.observe(f"{operation}_duration_ms", duration_ms)
    log_event(
        f"{operation}_completed",
        outcome="success",
        duration_ms=round(duration_ms, 3),
        **fields,
    )
    return result


def record_sql_outcome(connection: Any, operation: str, action: str) -> None:
    if action not in {"commit", "rollback"}:
        raise ValueError(f"Unsupported SQL transaction action: {action}")

    started_at = perf_counter()
    try:
        getattr(connection, action)()
    except Exception as exc:
        duration_ms = (perf_counter() - started_at) * 1000
        metrics.increment("sql_transaction_attempts_total")
        metrics.increment("sql_transaction_failures_total")
        metrics.observe("sql_transaction_duration_ms", duration_ms)
        log_event(
            "sql_transaction",
            operation=operation,
            outcome=f"{action}_failed",
            duration_ms=round(duration_ms, 3),
            error_type=type(exc).__name__,
        )
        raise

    duration_ms = (perf_counter() - started_at) * 1000
    metrics.increment("sql_transaction_attempts_total")
    metrics.increment(f"sql_{action}s_total")
    metrics.observe("sql_transaction_duration_ms", duration_ms)
    outcome = "committed" if action == "commit" else "rolled_back"
    log_event(
        "sql_transaction",
        operation=operation,
        outcome=outcome,
        duration_ms=round(duration_ms, 3),
    )


def record_model_token_usage(response: Any, model: str) -> None:
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return

    input_tokens = _token_count(getattr(usage, "prompt_token_count", None))
    output_tokens = _token_count(getattr(usage, "candidates_token_count", None))
    total_tokens = _token_count(getattr(usage, "total_token_count", None))
    if input_tokens is None and output_tokens is None and total_tokens is None:
        return

    input_tokens = input_tokens or 0
    output_tokens = output_tokens or 0
    total_tokens = (
        total_tokens
        if total_tokens is not None
        else input_tokens + output_tokens
    )
    metrics.add_tokens("model_input_tokens_total", input_tokens)
    metrics.add_tokens("model_output_tokens_total", output_tokens)
    metrics.add_tokens("model_total_tokens_total", total_tokens)
    log_event(
        "model_token_usage",
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
    )


def record_embedding_token_usage(response: Any, model: str) -> None:
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return

    token_count = _token_count(getattr(usage, "total_token_count", None))
    if token_count is None:
        token_count = _token_count(getattr(usage, "prompt_token_count", None))
    if token_count is None:
        token_count = _token_count(getattr(usage, "token_count", None))
    if token_count is None:
        return

    metrics.add_tokens("embedding_tokens_total", token_count)
    log_event("embedding_token_usage", model=model, tokens=token_count)
