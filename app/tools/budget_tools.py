import logging
import json
import math
import time
from datetime import date
from typing import Any

from chromadb.errors import InternalError, RateLimitError

from app.db import get_connection, tx_collection
from app.embeddings import get_embedding
from app.observability import record_sql_outcome
from app.schemas import ExpenseExtraction

DEFAULT_MONTHLY_LIMIT = 500.00  # Default monthly limit for new categories
logger = logging.getLogger(__name__)

def set_budget_limit(category: str, monthly_limit: float) -> str:
    """Set or update the monthly budget limit for a specific category.

    Args:
        category: Budget category name (e.g., 'Groceries', 'Dining').
        monthly_limit: Positive dollar amount for the monthly limit.

    Returns:
        String with the updated budget status.
    """
    if monthly_limit is not None and monthly_limit <= 0:
        raise ValueError("Monthly limit must be greater than 0.")

    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO budgets (category, monthly_limit) VALUES (%s, %s) ON DUPLICATE KEY UPDATE monthly_limit = %s",
            (category, monthly_limit, monthly_limit)
        )
        record_sql_outcome(conn, "set_budget_limit", "commit")
        return f"Budget limit for category '{category}' set to ${monthly_limit:.2f}."
    except Exception:
        record_sql_outcome(conn, "set_budget_limit", "rollback")
        raise
    finally:
        cursor.close()
        conn.close()

def log_transaction(
        amount: float,
        category: str,
        merchant: str,
        description: str,
        transaction_date: date,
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
    if monthly_limit is not None and monthly_limit <= 0:
        raise ValueError("Monthly limit must be greater than 0.")
    
    validated = ExpenseExtraction(
        amount=amount,
        category=category.strip(),
        merchant=merchant.strip(),
        description=description.strip(),
        transaction_date=transaction_date,
        monthly_limit=monthly_limit
    )

    embedding = get_embedding(f"{validated.merchant} | {validated.category}| {validated.description}")

    conn = get_connection()
    chroma_indexed = False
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
            INSERT INTO transactions (amount, category, merchant, description, transaction_date, embedding, chroma_indexed)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            (
                validated.amount,
                validated.category,
                validated.merchant,
                validated.description,
                validated.transaction_date,
                json.dumps(embedding),
                False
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
        record_sql_outcome(conn, "log_transaction", "commit")

        try:
            upsert_chroma_db_bounded_retry(
                tx_id=tx_id,
                embedding=embedding,
                validated=validated,
                conn=conn,
                cursor=cursor,
            )
            chroma_indexed = True
        except Exception:
            record_sql_outcome(conn, "log_transaction_indexing", "rollback")
            logger.exception(
                "Transaction %s was saved, but Chroma indexing is pending.",
                tx_id,
            )
        
    except Exception:
        record_sql_outcome(conn, "log_transaction", "rollback")
        raise
    finally:
        cursor.close()
        conn.close()

    limit_val = float(budget_row["monthly_limit"]) if budget_row else 0.0
    spent_val = float(budget_row["month_spent"]) if budget_row else 0.0

    return {
        "transaction_id": tx_id,
        "logged": validated.model_dump(mode="json"),
        "chroma_indexed": chroma_indexed,
        "indexing_status": "indexed" if chroma_indexed else "pending",
        "budget_status": {
            "category": validated.category,
            "monthly_limit": round(limit_val, 2),
            "month_spent": round(spent_val, 2),
            "remaining_budget": round(limit_val - spent_val, 2)
        }
    }

def update_log_transaction(
        amount: float,
        category: str,
        merchant: str,
        description: str,
        transaction_date: date,
        transaction_id: int,
        monthly_limit: float | None = None,
    ) -> dict:
    """Update an existing transaction in MySQL and re-index its description in ChromaDB.

    Args:
        amount: Positive dollar amount of the expense (e.g., 42.50).
        category: Budget category name (e.g., 'Groceries', 'Dining', 'Transport').
        merchant: Merchant or store name (e.g., 'Trader Joe's', 'Kinton Ramen').
        description: Short summary of items purchased or context.
        transaction_date: Date in YYYY-MM-DD format.

    Returns:
        Dictionary with the updated transaction ID, logged fields, and updated
        monthly spend vs. budget limit for the category.
    """
    if amount <= 0:
        raise ValueError("Amount must be greater than 0.")
    if monthly_limit is not None and monthly_limit <= 0:
        raise ValueError("Monthly limit must be greater than 0.")
    
    validated = ExpenseExtraction(
        amount=amount,
        category=category.strip(),
        merchant=merchant.strip(),
        description=description.strip(),
        transaction_date=transaction_date,
        monthly_limit=monthly_limit
    )

    embedding = get_embedding(f"{validated.merchant} | {validated.category}| {validated.description}")

    conn = get_connection()
    chroma_indexed = False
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
            "SELECT id FROM transactions WHERE id = %s",
            (transaction_id,)
        )
        if not cursor.fetchone():
            raise ValueError("Transaction not found.")

        cursor.execute(
            """
            UPDATE transactions
            SET amount = %s, category = %s, merchant = %s, description = %s, transaction_date = %s, embedding = %s, chroma_indexed = %s
            WHERE id = %s
            """,
            (
                validated.amount,
                validated.category,
                validated.merchant,
                validated.description,
                validated.transaction_date,
                json.dumps(embedding),
                False,
                transaction_id
            ),
        )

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
        record_sql_outcome(conn, "update_log_transaction", "commit")

        try:
            upsert_chroma_db_bounded_retry(
                tx_id=transaction_id,
                embedding=embedding,
                validated=validated,
                conn=conn,
                cursor=cursor,
            )
            chroma_indexed = True
        except Exception:
            record_sql_outcome(conn, "update_log_transaction_indexing", "rollback")
            logger.exception(
                "Transaction %s was saved, but Chroma indexing is pending.",
                transaction_id,
            )
        
    except Exception:
        record_sql_outcome(conn, "update_log_transaction", "rollback")
        raise
    finally:
        cursor.close()
        conn.close()

    limit_val = float(budget_row["monthly_limit"]) if budget_row else 0.0
    spent_val = float(budget_row["month_spent"]) if budget_row else 0.0

    return {
        "transaction_id": transaction_id,
        "logged": validated.model_dump(mode="json"),
        "chroma_indexed": chroma_indexed,
        "indexing_status": "indexed" if chroma_indexed else "pending",
        "budget_status": {
            "category": validated.category,
            "monthly_limit": round(limit_val, 2),
            "month_spent": round(spent_val, 2),
            "remaining_budget": round(limit_val - spent_val, 2)
        }
    }

def upsert_chroma_db_bounded_retry(
    tx_id: int,
    embedding: list[float],
    validated: ExpenseExtraction,
    conn: Any,
    cursor: Any,
    max_attempts: int = 3,
) -> None:
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1.")

    for attempt in range(max_attempts):
        try:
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
                    "transaction_date": validated.transaction_date.isoformat(),
                }]
            )
            break
        except (InternalError, RateLimitError):
            if attempt == max_attempts - 1:
                raise
            time.sleep(0.5 * (2**attempt))

    cursor.execute(
        "UPDATE transactions SET chroma_indexed = %s WHERE id = %s",
        (True, tx_id),
    )
    record_sql_outcome(conn, "mark_chroma_indexed", "commit")


def reindex_pending_transactions(batch_size: int = 50) -> int:
    """Retry indexing saved transactions that are still pending in ChromaDB."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    conn = get_connection()
    try:
        cursor = conn.cursor(dictionary=True)
        indexed_count = 0
        last_id = 0

        while True:
            cursor.execute(
                """
                SELECT id, amount, category, merchant, description, transaction_date, embedding
                FROM transactions
                WHERE (chroma_indexed = FALSE OR chroma_indexed IS NULL)
                    AND id > %s
                ORDER BY id
                LIMIT %s
                """,
                (last_id, batch_size),
            )
            pending_transactions = cursor.fetchall()
            if not pending_transactions:
                break

            for row in pending_transactions:
                last_id = row["id"]
                try:
                    embedding = row["embedding"]
                    try:
                        if isinstance(embedding, str):
                            embedding = json.loads(embedding)
                        if not isinstance(embedding, list) or len(embedding) != 768:
                            raise ValueError("Stored embedding is missing or invalid.")
                        embedding = [float(value) for value in embedding]
                        if not all(math.isfinite(value) for value in embedding):
                            raise ValueError("Stored embedding contains non-finite values.")
                    except (TypeError, ValueError):
                        logger.warning(
                            "Transaction %s has no valid stored embedding; regenerating it.",
                            row["id"],
                        )
                        embedding = get_embedding(
                            f"{row['merchant']} | {row['category']}| {row['description'] or ''}"
                        )
                        cursor.execute(
                            "UPDATE transactions SET embedding = %s WHERE id = %s",
                            (json.dumps(embedding), row["id"]),
                        )
                        record_sql_outcome(
                            conn,
                            "refresh_transaction_embedding",
                            "commit",
                        )

                    validated = ExpenseExtraction(
                        amount=float(row["amount"]),
                        category=row["category"],
                        merchant=row["merchant"],
                        description=row["description"],
                        transaction_date=row["transaction_date"],
                    )
                    upsert_chroma_db_bounded_retry(
                        tx_id=row["id"],
                        embedding=embedding,
                        validated=validated,
                        conn=conn,
                        cursor=cursor,
                    )
                    indexed_count += 1
                except Exception:
                    record_sql_outcome(
                        conn,
                        "reindex_pending_transaction",
                        "rollback",
                    )
                    logger.exception(
                        "Could not reindex pending transaction %s.",
                        row["id"],
                    )

        return indexed_count
    finally:
        cursor.close()
        conn.close()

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
    except Exception:
        record_sql_outcome(conn, "get_budget_status", "rollback")
        raise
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
    except Exception:
        record_sql_outcome(conn, "semantic_search_expenses", "rollback")
        raise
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