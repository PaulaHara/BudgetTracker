import json
import logging
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.observability import (
    JsonEventFormatter,
    instrument_call,
    metrics,
    record_model_token_usage,
    record_sql_outcome,
)


def test_instrument_call_tracks_success_and_failure():
    before = metrics.snapshot()

    assert instrument_call("test_operation", lambda: "ok") == "ok"

    def fail():
        raise RuntimeError("expected")

    with pytest.raises(RuntimeError, match="expected"):
        instrument_call("test_operation", fail)

    after = metrics.snapshot()
    assert (
        after["counters"]["test_operation_attempts_total"]
        - before["counters"].get("test_operation_attempts_total", 0)
        == 2
    )
    assert (
        after["counters"]["test_operation_failures_total"]
        - before["counters"].get("test_operation_failures_total", 0)
        == 1
    )
    assert (
        after["latency_ms"]["test_operation_duration_ms"]["count"]
        - before["latency_ms"].get("test_operation_duration_ms", {}).get("count", 0)
        == 2
    )


def test_sql_commit_outcome_is_counted():
    connection = Mock()
    before = metrics.snapshot()["counters"].get("sql_commits_total", 0)

    record_sql_outcome(connection, "test_operation", "commit")

    connection.commit.assert_called_once()
    assert metrics.snapshot()["counters"]["sql_commits_total"] == before + 1


def test_model_token_usage_is_aggregated():
    before = metrics.snapshot()["token_usage"]
    response = SimpleNamespace(
        usage_metadata=SimpleNamespace(
            prompt_token_count=12,
            candidates_token_count=3,
            total_token_count=15,
        )
    )

    record_model_token_usage(response, "test-model")

    after = metrics.snapshot()["token_usage"]
    assert after["model_input_tokens_total"] - before.get("model_input_tokens_total", 0) == 12
    assert after["model_output_tokens_total"] - before.get("model_output_tokens_total", 0) == 3
    assert after["model_total_tokens_total"] - before.get("model_total_tokens_total", 0) == 15


def test_json_event_formatter_includes_structured_fields():
    record = logging.LogRecord(
        "test",
        logging.INFO,
        "",
        0,
        "sql_transaction",
        (),
        None,
    )
    record.event_fields = {
        "operation": "log_transaction",
        "outcome": "committed",
        "duration_ms": 1.5,
    }

    payload = json.loads(JsonEventFormatter().format(record))

    assert payload["event"] == "sql_transaction"
    assert payload["operation"] == "log_transaction"
    assert payload["outcome"] == "committed"
    assert payload["duration_ms"] == 1.5
