from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from google.genai import types

import app.agent as agent
from app.observability import metrics
from app.schemas import ExpenseExtraction


def test_extract_expense_returns_parsed_result(monkeypatch):
    expected_result = ExpenseExtraction(
        amount=42.50,
        category="Groceries",
        merchant="Trader Joe's",
        description="Weekly grocery shopping",
        transaction_date="2024-06-15",
    )

    def mock_generate_with_retry(contents, config, max_retries=3):
        assert "Extract structured expense details" in contents
        return SimpleNamespace(parsed=expected_result)

    monkeypatch.setattr(agent, "_generate_with_retry", mock_generate_with_retry)

    result = agent.extract_expense_from_text("I spent $42.50 at Trader Joe's for groceries on June 15, 2024.")
    
    assert result == expected_result

def test_run_budget_agent_returns_response_text(monkeypatch):

    def mock_send_chat_message_with_retry(message, config, max_retries=3):
        assert message == "How much did I spend?"
        return SimpleNamespace(text="You spent $42.50 at Trader Joe's")
    
    monkeypatch.setattr(
        agent, "_send_chat_message_with_retry", mock_send_chat_message_with_retry
    )

    assert agent.run_budget_agent("How much did I spend?") == (
        "You spent $42.50 at Trader Joe's"
    )

def test_run_budget_agent_handles_api_error(monkeypatch):
    from google.genai.errors import APIError

    def mock_send_chat_message_with_retry(message, config, max_retries=3):
        raise APIError(503, {"message": "Service unavailable"})

    monkeypatch.setattr(
        agent, "_send_chat_message_with_retry", mock_send_chat_message_with_retry
    )

    with pytest.raises(APIError) as exc_info:
        agent.run_budget_agent("How much did I spend?")
    assert exc_info.value.code == 503

def test_run_budget_agent_uses_fallback_when_response_is_empty(monkeypatch):
    def mock_send_chat_message_with_retry(message, config, max_retries=3):
        return SimpleNamespace(text="")

    monkeypatch.setattr(
        agent, "_send_chat_message_with_retry", mock_send_chat_message_with_retry
    )

    response = agent.run_budget_agent("How much did I spend?")
    assert response == "I processed your request, but had no text response to display."


def test_send_chat_message_uses_chat_api(monkeypatch):
    client = Mock()
    chat = Mock()
    expected_response = SimpleNamespace(text="Your balance is $100.")
    chat.send_message.return_value = expected_response
    client.chats.create.return_value = chat
    monkeypatch.setattr(agent, "get_genai_client", lambda: client)

    config = types.GenerateContentConfig(
        tools=agent.BUDGET_TOOLS,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(
            maximum_remote_calls=6,
        ),
    )
    response = agent._send_chat_message_with_retry(
        "What's my balance?",
        config,
        max_retries=1,
    )

    assert response is expected_response
    client.chats.create.assert_called_once_with(
        model=agent.PRIMARY_MODEL,
        config=config,
    )
    chat.send_message.assert_called_once_with("What's my balance?")
    client.models.generate_content.assert_not_called()


def test_send_chat_message_falls_back_after_service_unavailable(monkeypatch):
    from google.genai.errors import APIError

    client = Mock()
    primary_chat = Mock()
    fallback_chat = Mock()
    expected_response = SimpleNamespace(text="Fallback model response.")
    primary_chat.send_message.side_effect = APIError(
        503,
        {"message": "Service unavailable"},
    )
    fallback_chat.send_message.return_value = expected_response
    client.chats.create.side_effect = [primary_chat, fallback_chat]
    monkeypatch.setattr(agent, "get_genai_client", lambda: client)
    monkeypatch.setattr(agent.time, "sleep", lambda _: None)
    fallbacks_before = metrics.snapshot()["counters"].get("model_fallbacks_total", 0)

    response = agent._send_chat_message_with_retry(
        "What's my balance?",
        types.GenerateContentConfig(),
        max_retries=1,
    )

    assert response is expected_response
    assert [
        call.kwargs["model"] for call in client.chats.create.call_args_list
    ] == [agent.PRIMARY_MODEL, agent.FALLBACK_MODEL]
    assert (
        metrics.snapshot()["counters"]["model_fallbacks_total"]
        == fallbacks_before + 1
    )


def test_instrumented_tool_preserves_name_and_tracks_latency():
    def sample_tool(value: int) -> int:
        return value + 1

    calls_before = metrics.snapshot()["counters"].get("tool_call_attempts_total", 0)
    wrapped_tool = agent._instrument_tool(sample_tool)

    assert wrapped_tool.__name__ == sample_tool.__name__
    assert wrapped_tool(4) == 5
    assert (
        metrics.snapshot()["counters"]["tool_call_attempts_total"]
        == calls_before + 1
    )