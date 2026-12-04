import time
from collections.abc import Callable
from datetime import date
from functools import wraps
from typing import Any, TypeVar

from google.genai import types
from google.genai.errors import APIError
from app.embeddings import get_genai_client
from app.observability import (
    instrument_call,
    log_event,
    metrics,
    record_model_token_usage,
)
from app.schemas import ExpenseExtraction
from app.tools.budget_tools import (
    get_budget_status,
    log_transaction,
    update_log_transaction,
    semantic_search_expenses,
    set_budget_limit,
)

PRIMARY_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODEL = "gemini-3.8-flash"
ResponseT = TypeVar("ResponseT")

def _instrument_tool(tool: Callable[..., ResponseT]) -> Callable[..., ResponseT]:
    @wraps(tool)
    def invoke(*args: Any, **kwargs: Any) -> ResponseT:
        return instrument_call(
            "tool_call",
            lambda: tool(*args, **kwargs),
            tool=tool.__name__,
        )

    return invoke


BUDGET_TOOLS = [
    _instrument_tool(tool)
    for tool in (
        log_transaction,
        update_log_transaction,
        get_budget_status,
        semantic_search_expenses,
        set_budget_limit,
    )
]


def _with_model_retry(
    request: Callable[[str], ResponseT],
    max_retries: int = 3,
) -> ResponseT:
    if max_retries < 1:
        raise ValueError("max_retries must be at least 1.")

    models = [PRIMARY_MODEL, FALLBACK_MODEL]

    for model_name in models:
        for attempt in range(max_retries):
            try:
                response = instrument_call(
                    "model_call",
                    lambda: request(model_name),
                    model=model_name,
                    attempt=attempt + 1,
                )
                record_model_token_usage(response, model_name)
                return response
            except APIError as exc:
                if exc.code != 503:
                    raise
                if attempt < max_retries - 1:
                    time.sleep(1.5 * (2**attempt))
                    continue
                if model_name == FALLBACK_MODEL:
                    raise
                metrics.increment("model_fallbacks_total")
                log_event(
                    "model_fallback",
                    from_model=model_name,
                    to_model=FALLBACK_MODEL,
                    trigger="http_503",
                    failed_attempts=max_retries,
                )
                break

    raise RuntimeError("No model request was made.")


def _generate_with_retry(
    contents: str,
    config: types.GenerateContentConfig,
    max_retries: int = 3,
) -> types.GenerateContentResponse:
    """
    This is a task-specific helper function that generates content with retry logic for model failures.
    It uses the primary model first, and if it encounters a 503 Service Unavailable error, it falls back to the secondary model. 
    The function will retry the request up to `max_retries` times for each model before giving up.

    It takes an expense description, asks Gemini to return a structured expense data, and return a Gemini response 
    with an ExpenseExtraction object. `extract_expense_from_text` uses `_generate_with_retry()` 
    because it doesn't use tool calling.
    """
    client = get_genai_client()
    return _with_model_retry(
        lambda model_name: client.models.generate_content(
            model=model_name,
            contents=contents,
            config=config,
        ),
        max_retries,
    )


def _send_chat_message_with_retry(
    message: str,
    config: types.GenerateContentConfig,
    max_retries: int = 3,
) -> types.GenerateContentResponse:
    """
    This is a low-level helper function that sends a chat message to the budget agent with retry logic for model failures.
    It uses the primary model first, and if it encounters a 503 Service Unavailable error, it falls back to the secondary model. 
    The function will retry the request up to `max_retries` times for each model before giving up.

    It sends a message through Gemini's chat API. The function `run_budget_agent()` uses it for the conversational agent, 
    which can call `budget_tools.py` functions.
    """
    client = get_genai_client()
    return _with_model_retry(
        lambda model_name: client.chats.create(
            model=model_name,
            config=config,
        ).send_message(message),
        max_retries,
    )


def extract_expense_from_text(text: str) -> ExpenseExtraction:
    today_str = date.today().isoformat()
    response = _generate_with_retry(
        contents=(
            f"Today's date is {today_str}. "
            f"Extract structured expense details from: {text}"
        ),
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ExpenseExtraction,
            temperature=0.0,
        ),
    )
    return response.parsed


def run_budget_agent(user_message: str) -> str:
    today_str = date.today().isoformat()

    system_instruction = f"""
      You are a personal budget assistant. Today's date is {today_str}.
      - Call `log_transaction` when the user reports a purchase or expense. Convert relative dates like 'today' or 'yesterday' into YYYY-MM-DD using {today_str}.
      - Call `get_budget_status` whenever the user asks about totals, remaining budget, or category summaries. Never compute budget totals mentally when SQL can return exact figures.
      - Call `semantic_search_expenses` for thematic or fuzzy lookups across past expenses.
      - Format currency values clearly (e.g., $42.50).
      - If the user asks for advice or recommendations, provide general guidance without making financial decisions for them.
      - If the user asks for a budget limit, call `set_budget_limit` to set or update the monthly limit for a category.
      - When logging in an expense, pass monthly_limit only if the user specify it, otherwise leave it unset so the existing limits are preserved.
      - If `log_transaction` reports `indexing_status` as `pending`, tell the user the expense was saved and indexing will be retried; do not ask them to log it again.
      - If the user asks to update an expense, call `update_log_transaction` with the transaction_id and any updated fields.
      - If `update_log_transaction` reports `indexing_status` as `pending`, tell the user the expense was updated and indexing will be retried; do not ask them to update it again.
      """

    response = _send_chat_message_with_retry(
        message=user_message,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=BUDGET_TOOLS,
            temperature=0.2,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                maximum_remote_calls=6,
            ),
        ),
    )
    return response.text or "I processed your request, but had no text response to display."