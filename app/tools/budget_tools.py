import json
from datetime import date
from sqlite3 import OperationalError
from app.db import get_connection, tx_collection
from app.embeddings import get_embedding
from app.schemas import ExpenseExtraction

DEFAULT_MONTHLY_LIMIT = 500.00  # Default monthly limit for new categories

def set_budget_limit(category: str, monthly_limit: float) -> dict:
    """Set or update the monthly budget limit for a specific category.

    Args:
        category: Budget category name (e.g., 'Groceries', 'Dining').
        monthly_limit: Positive dollar amount for the monthly limit.

    Returns:
        Dictionary with the updated budget status.
    """
    if monthly_limit <= 0:
        raise ValueError("Monthly limit must be greater than 0.")

    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO budgets (category, monthly_limit) VALUES (%s, %s) ON DUPLICATE KEY UPDATE monthly_limit = %s",
            (category, monthly_limit, monthly_limit)
        )
        conn.commit()
        return f"Budget limit for category '{category}' set to ${monthly_limit:.2f}."
    except OperationalError:
        conn.rollback()
        raise OperationalError("Failed to set budget limit.")
    finally:
        cursor.close()
        conn.close()

def log_transaction(
        amount: float,
        category: str,
        merchant: str,
        description: str,
        transaction_date: str,
        monthly_limit: float | None = None
    ) -> dict:
    """Log a new expense into MySQL and index its description in ChromaDB.

    Args:
        amount: Positive dollar amount of the expense (e.g., 42.50).
        category: Budget category name (e.g., 'Groceries', 'Dining', 'Transport').
        merchant: Merchant or store name (e.g., 'Trader Joe's', 'Kinton Ramen').
        description: Short summary of items purchased or context.
        transaction_date: Date in YYYY-MM-DD format.

    Returns:
        Dictionary with the created transaction ID, logged fields, and updated
        monthly spend vs. budget limit for the category.
    """
    if amount <= 0:
        raise ValueError("Amount must be greater than 0.")
    if monthly_limit <= 0:
        raise ValueError("Monthly limit must be greater than 0.")
    
    validated = ExpenseExtraction(
        amount=amount,
        category=category.strip(),
        merchant=merchant.strip(),
        description=description.strip(),
        transaction_date=transaction_date.strip(),
        monthly_limit=monthly_limit
    )

    embedding = get_embedding(f"{validated.merchant} | {validated.category}| {validated.description}")

    conn = get_connection()
    try:
        cursor = conn.cursor(dictionary=True)
        if validated.monthly_limit is not None:
            cursor.execute(
                "INSERT INTO budgets (category, monthly_limit) VALUES (%s, %s) ON DUPLICATE KEY UPDATE monthly_limit = %s",
                (validated.category, validated.monthly_limit, validated.monthly_limit)
            )
        else:
            cursor.execute(
                "INSERT IGNORE INTO budgets (category, monthly_limit) VALUES (%s, %s)",
                (validated.category, DEFAULT_MONTHLY_LIMIT)
            )

        cursor.execute(
            """
            INSERT INTO transactions (amount, category, merchant, description, transaction_date, embedding)
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            (
                validated.amount,
                validated.category,
                validated.merchant,
                validated.description,
                validated.transaction_date,
                json.dumps(embedding),
            ),
        )
        tx_id = cursor.lastrowid

        cursor.execute(
            """
            SELECT
                b.category,
                b.monthly_limit,
                COALESCE(SUM(t.amount), 0) AS month_spent
            FROM budgets b
            LEFT JOIN transactions t
                ON b.category = t.category
                AND YEAR(t.transaction_date) = YEAR(%s)
                AND MONTH(t.transaction_date) = MONTH(%s)
            WHERE b.category = %s
            GROUP BY b.category, b.monthly_limit
            """,
            (
                validated.transaction_date,
                validated.transaction_date,
                validated.category,
            ),
        )
        budget_row = cursor.fetchone()
        conn.commit()
    except OperationalError:
        conn.rollback()
        raise OperationalError("Failed to log transaction and retrieve budget status.")
    except Exception:
        conn.rollback()
        raise Exception("An unexpected error occurred while logging the transaction.")
    finally:
        cursor.close()
        conn.close()

    tx_collection.upsert(
        ids=[str(tx_id)],
        embeddings=[embedding],
        documents=[
            f"{validated.transaction_date} | {validated.merchant} | {validated.category} | "
            f"{validated.description} | ${validated.amount:.2f}"
        ],
        metadatas=[{
            "tx_id": tx_id,
            "category": validated.category,
            "transaction_date": validated.transaction_date,
        }]
    )

    limit_val = float(budget_row["monthly_limit"]) if budget_row else 0.0
    spent_val = float(budget_row["month_spent"]) if budget_row else 0.0

    return {
        "transaction_id": tx_id,
        "logged": validated.model_dump(),
        "budget_status": {
            "category": validated.category,
            "monthly_limit": round(limit_val, 2),
            "month_spent": round(spent_val, 2),
            "remaining_budget": round(limit_val - spent_val, 2)
        }
    }

def get_budget_status(category: str | None = None, month: str | None = None) -> dict:
    """Search for exact monthly spending, budget limits, and remaining balance.

    Args:
        category: Optional category filter (e.g., 'Groceries', 'Dining').
        month: Optional month in YYYY-MM format. Defaults to current month.

    Returns:
        Deterministic SQL-calculated totals per category.
    """
    target_month = month or date.today().strftime("%Y-%m")
    year_int, month_int = map(int, target_month.split("-"))

    conn = get_connection()
    try:
        cursor = conn.cursor(dictionary=True)
        sql ="""
            SELECT b.category, b.monthly_limit, 
                   COALESCE(SUM(t.amount), 0) AS total_spent,
                   COUNT(t.id) AS transaction_count
            FROM budgets b
            LEFT JOIN transactions t 
                ON b.category = t.category
                AND YEAR(t.transaction_date) = %s
                AND MONTH(t.transaction_date) = %s
            """
        paramas: list = [year_int, month_int]
        
        if category:
            sql += " WHERE b.category = %s"
            paramas.append(category)

        sql += " GROUP BY b.category, b.monthly_limit ORDER BY b.category ASC"
        cursor.execute(sql, tuple(paramas))
        rows = cursor.fetchall()
    finally:
        cursor.close()
        conn.close()

    categories = []
    for row in rows:
        limit_val = float(row["monthly_limit"]) if row["monthly_limit"] is not None else 0.0
        spent_val = float(row["total_spent"]) if row["total_spent"] is not None else 0.0
        categories.append({
            "category": row["category"],
            "monthly_limit": round(limit_val, 2),
            "month_spent": round(spent_val, 2),
            "remaining_budget": round(limit_val - spent_val, 2),
            "transaction_count": row["transaction_count"]
        })
    return {"month": target_month, "categories": categories}

def semantic_search_expenses(query: str, top_k: int = 5) -> dict:
    """Find past expenses matching a natural-language topic using ChromaDB + MySQL.

    Args:
        query: Search phrase such as 'coffee', 'takeout', or 'pet supplies'.
        top_k: Number of top matching expenses to return (1 to 20).

    Returns:
        Matching transactions fetched from MySQL in relevance order.
    """
    clamped_top_k = max(1, min(top_k, 20))  # Clamp top_k to [1, 20]
    embedding = get_embedding(query)
    # Compare the query embedding (vectors) with the ChromaDB collection 
    # to find the most similar transactions, and return their IDs in order of similarity.
    results = tx_collection.query(
        query_embeddings=[embedding],
        n_results=clamped_top_k
    )

    raw_ids = results.get("ids", [[]])[0]  # Get the first list of IDs
    if not raw_ids:
        return {"matches": []}

    tx_ids = [int(tx_id) for tx_id in raw_ids]
    placeholders = ', '.join(['%s'] * len(tx_ids))
    conn = get_connection()
    try:
        cursor = conn.cursor(dictionary=True)
        cursor.execute(
            f"""
            SELECT id, amount, category, merchant, description, transaction_date 
            FROM transactions 
            WHERE id IN ({placeholders})
            """,
            tuple(tx_ids),
        )
        transactions = cursor.fetchall()
    finally:
        cursor.close()
        conn.close()

    by_id = {tx['id']: tx for tx in transactions}
    matches = []
    for tx_id in tx_ids:
        if tx_id in by_id:
            item = by_id[tx_id]
            item["amount"] = float(item["amount"])  # Ensure amount is a float
            item["transaction_date"] = item["transaction_date"].isoformat() if isinstance(item["transaction_date"], date) else item["transaction_date"]
            matches.append(item)
    return {"matches": matches}