import json
from datetime import date
from types import SimpleNamespace
from unittest.mock import Mock

from chromadb.errors import InternalError
import pytest

import app.embeddings as embeddings
from app.tools import budget_tools

def test_set_budget_limit_valid_limit(monkeypatch):
    # Mock the database connection and cursor
    cursor_mock = Mock()
    connection_mock = Mock()
    connection_mock.cursor.return_value = cursor_mock
    
    monkeypatch.setattr(budget_tools, "get_connection", lambda: connection_mock)

    category = "Groceries"
    monthly_limit = 500.00
    result = budget_tools.set_budget_limit(category, monthly_limit)

    assert result == f"Budget limit for category '{category}' set to ${monthly_limit:.2f}."
    assert cursor_mock.execute.call_args.args[1] == (category, monthly_limit, monthly_limit)
    
    connection_mock.commit.assert_called_once()
    cursor_mock.close.assert_called_once()
    connection_mock.close.assert_called_once()

def test_set_budget_limit_invalid_limit():
    category = "Dining"
    monthly_limit = -100.00  # Invalid negative limit

    with pytest.raises(ValueError, match="Monthly limit must be greater than 0."):
        budget_tools.set_budget_limit(category, monthly_limit)

def test_set_budget_unexpected_exception(monkeypatch):
    # Mock the database connection and cursor to raise a generic Exception
    cursor_mock = Mock()
    connection_mock = Mock()
    connection_mock.cursor.return_value = cursor_mock
    cursor_mock.execute.side_effect = Exception("An unexpected error occurred.")
    
    monkeypatch.setattr(budget_tools, "get_connection", lambda: connection_mock)

    category = "Utilities"
    monthly_limit = 200.00
    
    with pytest.raises(Exception, match="An unexpected error occurred."):
        budget_tools.set_budget_limit(category, monthly_limit)
    
    connection_mock.rollback.assert_called_once()
    cursor_mock.close.assert_called_once()
    connection_mock.close.assert_called_once()

def test_log_transaction_with_valid_data(monkeypatch):
    # Mock the database connection and cursor
    cursor_mock = Mock()
    connection_mock = Mock()
    connection_mock.cursor.return_value = cursor_mock
    cursor_mock.lastrowid = 123
    cursor_mock.fetchone.return_value = {
        "monthly_limit": 500.0,
        "month_spent": 42.5,
    }
    tx_collection_mock = Mock()
    
    monkeypatch.setattr(budget_tools, "get_connection", lambda: connection_mock)
    monkeypatch.setattr(budget_tools, "get_embedding", lambda x: [0.0] * 768)  # Mock embedding
    monkeypatch.setattr(budget_tools, "tx_collection", tx_collection_mock)

    amount = 42.50
    category = "Groceries"
    merchant = "Trader Joe's"
    description = "Weekly grocery shopping"
    transaction_date = "2024-06-15"
    monthly_limit = 500.00

    result = budget_tools.log_transaction(
        amount=amount,
        category=category,
        merchant=merchant,
        description=description,
        transaction_date=transaction_date,
        monthly_limit=monthly_limit
    )

    assert cursor_mock.execute.call_args_list[0].args[1] == (
        category,
        monthly_limit,
        monthly_limit,
    )
    assert cursor_mock.execute.call_args_list[1].args[1][:5] == (
        amount,
        category,
        merchant,
        description,
        date(2024, 6, 15),
    )
    assert result["transaction_id"] == 123
    assert result["chroma_indexed"] is True
    assert result["indexing_status"] == "indexed"
    assert result["logged"]["transaction_date"] == "2024-06-15"
    json.dumps(result)
    assert result["budget_status"]["category"] == category
    assert result["budget_status"]["monthly_limit"] == monthly_limit

    assert connection_mock.commit.call_count == 2
    assert cursor_mock.execute.call_args_list[-1].args[1] == (True, 123)
    cursor_mock.close.assert_called_once()
    connection_mock.close.assert_called_once()
    tx_collection_mock.upsert.assert_called_once()
    assert tx_collection_mock.upsert.call_args.kwargs["metadatas"][0]["transaction_date"] == transaction_date


def test_update_log_transaction_returns_json_serializable_result(monkeypatch):
    cursor_mock = Mock()
    cursor_mock.fetchone.side_effect = [
        {"id": 123},
        {"monthly_limit": 500.0, "month_spent": 42.5},
    ]
    connection_mock = Mock()
    connection_mock.cursor.return_value = cursor_mock

    monkeypatch.setattr(budget_tools, "get_connection", lambda: connection_mock)
    monkeypatch.setattr(budget_tools, "get_embedding", lambda _: [0.0] * 768)
    monkeypatch.setattr(
        budget_tools,
        "upsert_chroma_db_bounded_retry",
        lambda **_: None,
    )

    result = budget_tools.update_log_transaction(
        amount=42.50,
        category="Groceries",
        merchant="Trader Joe's",
        description="Weekly grocery shopping",
        transaction_date=date(2024, 6, 15),
        transaction_id=123,
    )

    assert result["logged"]["transaction_date"] == "2024-06-15"
    json.dumps(result)


def test_log_transaction_returns_pending_when_chroma_indexing_fails(monkeypatch):
    cursor_mock = Mock()
    connection_mock = Mock()
    connection_mock.cursor.return_value = cursor_mock
    cursor_mock.lastrowid = 123
    cursor_mock.fetchone.return_value = {
        "monthly_limit": 500.0,
        "month_spent": 42.5,
    }
    tx_collection_mock = Mock()
    tx_collection_mock.upsert.side_effect = ValueError("Invalid Chroma data.")

    monkeypatch.setattr(budget_tools, "get_connection", lambda: connection_mock)
    monkeypatch.setattr(budget_tools, "get_embedding", lambda _: [0.0] * 768)
    monkeypatch.setattr(budget_tools, "tx_collection", tx_collection_mock)

    result = budget_tools.log_transaction(
        amount=42.50,
        category="Groceries",
        merchant="Trader Joe's",
        description="Weekly grocery shopping",
        transaction_date="2024-06-15",
    )

    assert result["transaction_id"] == 123
    assert result["chroma_indexed"] is False
    assert result["indexing_status"] == "pending"
    assert connection_mock.commit.call_count == 1
    connection_mock.rollback.assert_called_once()
    tx_collection_mock.upsert.assert_called_once()


def test_chroma_retry_retries_transient_errors_with_backoff(monkeypatch):
    cursor_mock = Mock()
    connection_mock = Mock()
    validated = budget_tools.ExpenseExtraction(
        amount=42.50,
        category="Groceries",
        merchant="Trader Joe's",
        description="Weekly grocery shopping",
        transaction_date=date(2024, 6, 15),
    )
    tx_collection_mock = Mock()
    tx_collection_mock.upsert.side_effect = [InternalError("temporary"), None]
    sleep_mock = Mock()

    monkeypatch.setattr(budget_tools, "tx_collection", tx_collection_mock)
    monkeypatch.setattr(budget_tools.time, "sleep", sleep_mock)

    budget_tools.upsert_chroma_db_bounded_retry(
        tx_id=123,
        embedding=[0.0] * 768,
        validated=validated,
        conn=connection_mock,
        cursor=cursor_mock,
    )

    assert tx_collection_mock.upsert.call_count == 2
    sleep_mock.assert_called_once_with(0.5)
    assert cursor_mock.execute.call_args.args[1] == (True, 123)
    connection_mock.commit.assert_called_once()


def test_reindex_pending_transactions_uses_saved_id_and_embedding(monkeypatch):
    cursor_mock = Mock()
    connection_mock = Mock()
    connection_mock.cursor.return_value = cursor_mock
    cursor_mock.fetchall.side_effect = [
        [
            {
                "id": 123,
                "amount": 42.50,
                "category": "Groceries",
                "merchant": "Trader Joe's",
                "description": "Weekly grocery shopping",
                "transaction_date": date(2024, 6, 15),
                "embedding": json.dumps([0.0] * 768),
            }
        ],
        [],
    ]
    tx_collection_mock = Mock()

    monkeypatch.setattr(budget_tools, "get_connection", lambda: connection_mock)
    monkeypatch.setattr(budget_tools, "tx_collection", tx_collection_mock)

    assert budget_tools.reindex_pending_transactions() == 1
    assert tx_collection_mock.upsert.call_args.kwargs["ids"] == ["123"]
    assert tx_collection_mock.upsert.call_args.kwargs["embeddings"] == [[0.0] * 768]
    assert cursor_mock.execute.call_args_list[-2].args[1] == (True, 123)
    connection_mock.commit.assert_called_once()


def test_reindex_pending_transactions_regenerates_missing_embedding(monkeypatch):
    cursor_mock = Mock()
    connection_mock = Mock()
    connection_mock.cursor.return_value = cursor_mock
    cursor_mock.fetchall.side_effect = [
        [
            {
                "id": 123,
                "amount": 12.00,
                "category": "Dining",
                "merchant": "Cafe",
                "description": "Lunch",
                "transaction_date": date(2024, 6, 15),
                "embedding": None,
            }
        ],
        [],
    ]
    tx_collection_mock = Mock()
    embedding = [0.25] * 768
    get_embedding_mock = Mock(return_value=embedding)

    monkeypatch.setattr(budget_tools, "get_connection", lambda: connection_mock)
    monkeypatch.setattr(budget_tools, "get_embedding", get_embedding_mock)
    monkeypatch.setattr(budget_tools, "tx_collection", tx_collection_mock)

    assert budget_tools.reindex_pending_transactions() == 1
    get_embedding_mock.assert_called_once_with("Cafe | Dining| Lunch")
    assert cursor_mock.execute.call_args_list[1].args[1] == (
        json.dumps(embedding),
        123,
    )
    assert tx_collection_mock.upsert.call_args.kwargs["ids"] == ["123"]
    assert tx_collection_mock.upsert.call_args.kwargs["embeddings"] == [embedding]
    assert connection_mock.commit.call_count == 2


def test_reindex_pending_transactions_continues_after_a_failed_row(monkeypatch):
    cursor_mock = Mock()
    connection_mock = Mock()
    connection_mock.cursor.return_value = cursor_mock
    pending_row = {
        "amount": 12.00,
        "category": "Dining",
        "merchant": "Cafe",
        "description": "Lunch",
        "transaction_date": date(2024, 6, 15),
        "embedding": json.dumps([0.0] * 768),
    }
    cursor_mock.fetchall.side_effect = [
        [{**pending_row, "id": 123}],
        [{**pending_row, "id": 124}],
        [],
    ]
    tx_collection_mock = Mock()
    tx_collection_mock.upsert.side_effect = [
        ValueError("Invalid Chroma data."),
        None,
    ]

    monkeypatch.setattr(budget_tools, "get_connection", lambda: connection_mock)
    monkeypatch.setattr(budget_tools, "tx_collection", tx_collection_mock)

    assert budget_tools.reindex_pending_transactions(batch_size=1) == 1
    assert [
        call.kwargs["ids"] for call in tx_collection_mock.upsert.call_args_list
    ] == [["123"], ["124"]]
    assert any(
        call.args[1] == (True, 124) for call in cursor_mock.execute.call_args_list
    )

def test_log_transaction_with_invalid_amount():
    amount = -10.00  # Invalid negative amount
    category = "Dining"
    merchant = "Kinton Ramen"
    description = "Lunch with friends"
    transaction_date = "2024-06-15"
    monthly_limit = 500.00

    with pytest.raises(ValueError, match="Amount must be greater than 0."):
        budget_tools.log_transaction(
            amount=amount,
            category=category,
            merchant=merchant,
            description=description,
            transaction_date=transaction_date,
            monthly_limit=monthly_limit
        )

def test_log_transaction_with_invalid_monthly_limit():
    amount = 25.00
    category = "Transport"
    merchant = "Uber"
    description = "Ride to airport"
    transaction_date = "2024-06-15"
    monthly_limit = -100.00  # Invalid negative monthly limit

    with pytest.raises(ValueError, match="Monthly limit must be greater than 0."):
        budget_tools.log_transaction(
            amount=amount,
            category=category,
            merchant=merchant,
            description=description,
            transaction_date=transaction_date,
            monthly_limit=monthly_limit
        )

def test_log_transaction_with_invalid_embedding(monkeypatch):
    client_mock = Mock()
    client_mock.models.embed_content.return_value.embeddings = [
        SimpleNamespace(values=[0.0] * 10)
    ]
    get_connection_mock = Mock()

    monkeypatch.setattr(embeddings, "get_genai_client", lambda: client_mock)
    monkeypatch.setattr(budget_tools, "get_connection", get_connection_mock)

    amount = 30.00
    category = "Entertainment"
    merchant = "Movie Theater"
    description = "Movie night"
    transaction_date = "2024-06-15"
    monthly_limit = 200.00

    with pytest.raises(ValueError, match="Expected 768-dim embedding, got 10"):
        budget_tools.log_transaction(
            amount=amount,
            category=category,
            merchant=merchant,
            description=description,
            transaction_date=transaction_date,
            monthly_limit=monthly_limit
        )

    get_connection_mock.assert_not_called()

def test_log_transaction_with_unexpected_exception(monkeypatch):
    # Mock the database connection and cursor to raise an Exception
    cursor_mock = Mock()
    connection_mock = Mock()
    connection_mock.cursor.return_value = cursor_mock
    cursor_mock.execute.side_effect = Exception("An unexpected error occurred.")
    
    monkeypatch.setattr(budget_tools, "get_connection", lambda: connection_mock)
    monkeypatch.setattr(budget_tools, "get_embedding", lambda x: [0.0] * 768)  # Valid embedding

    amount = 50.00
    category = "Utilities"
    merchant = "Electric Company"
    description = "Monthly electricity bill"
    transaction_date = "2024-06-15"
    monthly_limit = 150.00

    with pytest.raises(Exception, match="An unexpected error occurred."):
        budget_tools.log_transaction(
            amount=amount,
            category=category,
            merchant=merchant,
            description=description,
            transaction_date=transaction_date,
            monthly_limit=monthly_limit
        )
    
    connection_mock.rollback.assert_called_once()
    cursor_mock.close.assert_called_once()
    connection_mock.close.assert_called_once()

def test_get_budget_status_with_existing_category(monkeypatch):
    # Mock the database connection and cursor
    cursor_mock = Mock()
    connection_mock = Mock()
    connection_mock.cursor.return_value = cursor_mock

    monthly_limit = 500.0
    total_spent = 42.5
    transaction_count = 1

    cursor_mock.fetchall.return_value = [
        {
            "category": "Groceries",
            "monthly_limit": monthly_limit,
            "total_spent": total_spent,
            "transaction_count": transaction_count
        }
    ]
    
    monkeypatch.setattr(budget_tools, "get_connection", lambda: connection_mock)

    category = "Groceries"
    month = "2024-06"
    result = budget_tools.get_budget_status(category, month)

    categories = [{
                "category": category,
                "monthly_limit": monthly_limit,
                "month_spent": total_spent,
                "remaining_budget": round(monthly_limit - total_spent, 2),
                "transaction_count": transaction_count
            }]

    assert result["categories"] == categories
    assert result["month"] == month
    assert cursor_mock.execute.call_args.args[1] == (2024, 6, category)

    cursor_mock.execute.assert_called_once()
    connection_mock.close.assert_called_once()

def test_get_budget_status_with_no_transactions(monkeypatch):
    # Mock the database connection and cursor
    cursor_mock = Mock()
    connection_mock = Mock()
    connection_mock.cursor.return_value = cursor_mock

    cursor_mock.fetchall.return_value = []  # No transactions for the category
    
    monkeypatch.setattr(budget_tools, "get_connection", lambda: connection_mock)

    category = "Dining"
    month = "2024-06"
    result = budget_tools.get_budget_status(category, month)

    assert result["categories"] == []
    assert result["month"] == month
    assert cursor_mock.execute.call_args.args[1] == (2024, 6, category)

    cursor_mock.execute.assert_called_once()
    connection_mock.close.assert_called_once()

def test_get_budget_status_with_unexpected_exception(monkeypatch):
    # Mock the database connection and cursor to raise an Exception
    cursor_mock = Mock()
    connection_mock = Mock()
    connection_mock.cursor.return_value = cursor_mock
    cursor_mock.execute.side_effect = Exception("An unexpected error occurred.")
    
    monkeypatch.setattr(budget_tools, "get_connection", lambda: connection_mock)

    category = "Utilities"
    month = "2024-06"

    with pytest.raises(Exception, match="An unexpected error occurred."):
        budget_tools.get_budget_status(category, month)
    
    connection_mock.rollback.assert_called_once()
    cursor_mock.close.assert_called_once()
    connection_mock.close.assert_called_once()

def test_semantic_search_expenses_with_results(monkeypatch):
    # Mock the database connection and cursor
    cursor_mock = Mock()
    connection_mock = Mock()
    connection_mock.cursor.return_value = cursor_mock

    # Mock the ChromaDB query results
    tx_collection_mock = Mock()
    tx_collection_mock.query.return_value = {
        "ids": [["1", "2"]]
    }
    
    # Mock the database fetch results
    cursor_mock.fetchall.return_value = [
        {
            "id": 1,
            "amount": 42.50,
            "category": "Groceries",
            "merchant": "Trader Joe's",
            "description": "Weekly grocery shopping",
            "transaction_date": "2024-06-15"
        },
        {
            "id": 2,
            "amount": 25.00,
            "category": "Dining",
            "merchant": "Kinton Ramen",
            "description": "Lunch with friends",
            "transaction_date": "2024-06-16"
        }
    ]
    
    monkeypatch.setattr(budget_tools, "get_connection", lambda: connection_mock)
    monkeypatch.setattr(budget_tools, "tx_collection", tx_collection_mock)
    monkeypatch.setattr(budget_tools, "get_embedding", lambda x: [0.0] * 768)  # Mock embedding

    query = "groceries"
    top_k = 5
    result = budget_tools.semantic_search_expenses(query, top_k)

    assert len(result["matches"]) == 2
    assert result["matches"][0]["id"] == 1
    assert result["matches"][1]["id"] == 2

    assert cursor_mock.execute.call_args.args[1] == (1, 2)

    tx_collection_mock.query.assert_called_once()
    cursor_mock.execute.assert_called_once()

def test_semantic_search_expenses_with_no_results(monkeypatch):
    # Mock the database connection and cursor
    cursor_mock = Mock()
    connection_mock = Mock()
    connection_mock.cursor.return_value = cursor_mock

    # Mock the ChromaDB query results with no matches
    tx_collection_mock = Mock()
    tx_collection_mock.query.return_value = {
        "ids": [[]]  # No matches
    }
    
    monkeypatch.setattr(budget_tools, "get_connection", lambda: connection_mock)
    monkeypatch.setattr(budget_tools, "tx_collection", tx_collection_mock)
    monkeypatch.setattr(budget_tools, "get_embedding", lambda x: [0.0] * 768)  # Mock embedding

    query = "nonexistent category"
    top_k = 5
    result = budget_tools.semantic_search_expenses(query, top_k)

    assert len(result["matches"]) == 0

    tx_collection_mock.query.assert_called_once()

def test_semantic_search_expenses_with_unexpected_exception(monkeypatch):
    # Mock the database connection and cursor to raise an Exception
    cursor_mock = Mock()
    connection_mock = Mock()
    connection_mock.cursor.return_value = cursor_mock
    cursor_mock.execute.side_effect = Exception("An unexpected error occurred.")
    tx_collection_mock = Mock()
    tx_collection_mock.query.return_value = {
        "ids": [[1]]  # No matches
    }
    
    monkeypatch.setattr(budget_tools, "get_connection", lambda: connection_mock)
    monkeypatch.setattr(budget_tools, "tx_collection", tx_collection_mock)
    monkeypatch.setattr(budget_tools, "get_embedding", lambda x: [0.0] * 768)  # Mock embedding

    query = "groceries"
    top_k = 5

    with pytest.raises(Exception, match="An unexpected error occurred."):
        budget_tools.semantic_search_expenses(query, top_k)
    
    connection_mock.rollback.assert_called_once()
    cursor_mock.close.assert_called_once()
    connection_mock.close.assert_called_once()