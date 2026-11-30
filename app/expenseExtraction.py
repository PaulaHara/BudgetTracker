from datetime import date
import json
from dataclasses import dataclass
from embeddings import get_genai_client
from db import get_connection

@dataclass
class ExpenseExtraction:
    amount: float
    category: str  # Groceries, Dining, Transport, Utilities, etc
    merchant: str
    description: str
    transaction_date: str      # YYYY-MM-DD

client = get_genai_client()

def parse_expense(user_input: str) -> ExpenseExtraction:
    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=(
            f"Today's date is {date.today().isoformat()}." 
            f"Extract expense details from: {user_input}."
            "Convert relative dates like 'yesterday' or 'last week' to absolute dates in YYYY-MM-DD format."
        ),
        config={
            "response_mime_type": "application/json",
            "response_schema": {
                "type": "OBJECT",
                "properties": {
                    "amount": {"type": "NUMBER"},
                    "category": {"type": "STRING"},
                    "merchant": {"type": "STRING"},
                    "description": {"type": "STRING"},
                    "transaction_date": {"type": "STRING"},
                },
                "required": ["amount", "category", "merchant", "description", "transaction_date"],
            },
        },
    )
    return ExpenseExtraction(**json.loads(response.text))

def save_expense(expense: ExpenseExtraction, embedding: list[float] | None = None) -> int:
    if expense.amount <= 0:
        raise ValueError("Expense amount must be greater than 0.")

    if embedding is not None and len(embedding) != 768:
        raise ValueError(f"Expected 768-dim embedding, got {len(embedding)}")

    conn = get_connection()
    try:
        cursor = conn.cursor()

        # Make sure the category exists in `budgets` so the foreign key constraint passes
        cursor.execute(
            "INSERT IGNORE INTO budgets (category, monthly_limit) VALUES (%s, %s)",
            (expense.category, 500.00),
        )

        embedding_json = json.dumps(embedding) if embedding is not None else None

        cursor.execute(
            """
            INSERT INTO transactions
                (amount, category, merchant, description, transaction_date, embedding)
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            (
                expense.amount,
                expense.category,
                expense.merchant,
                expense.description,
                expense.transaction_date,
                embedding_json,
            ),
        )

        conn.commit()
        return cursor.lastrowid
    except Exception:
        conn.rollback()
        raise
    finally:
        cursor.close()
        conn.close()

extracted = parse_expense("Spent $52.32 at Winners on clothes last week. It was a great deal!")
new_tx_id = save_expense(extracted)
print(f"Saved transaction #{new_tx_id}")