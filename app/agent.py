import time
from datetime import date
from google.genai import types
from google.genai.errors import APIError
from app.embeddings import get_genai_client
from app.schemas import ExpenseExtraction
from app.tools.budget_tools import (
    get_budget_status,
    log_transaction,
    semantic_search_expenses,
    set_budget_limit,
)

PRIMARY_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODEL = "gemini-3.8-flash"
BUDGET_TOOLS = [
    log_transaction,
    get_budget_status,
    semantic_search_expenses,
    set_budget_limit,
]

def _generate_with_retry(contents, config: types.GenerateContentConfig, max_retries: int = 3):
    client = get_genai_client()
    models = [PRIMARY_MODEL, FALLBACK_MODEL]

    for model_name in models:
        for attempt in range(max_retries):
            try:
                return client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
            except APIError as exc:
                if exc.code == 503 and attempt < max_retries - 1:
                    time.sleep(1.5 * (2**attempt))
                    continue
                if exc.code == 503 and model_name != models[-1]:
                    break
                raise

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
      - When logging in an expense, pass monthly_budget only if the user specify it, otherwise leave it unset so the existing limits are preserved."""

    response = _generate_with_retry(
        contents=user_message,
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