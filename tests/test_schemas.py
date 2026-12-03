from datetime import date

import pytest
from pydantic import ValidationError
from app.schemas import ExpenseExtraction, ChatRequest, ChatResponse, ExtractAndLogRequest

def test_expense_extraction_accepts_valid_data():
    valid_data = {
        "amount": 42.50,
        "category": "Groceries",
        "merchant": "Trader Joe's",
        "description": "Weekly grocery shopping",
        "transaction_date": "2024-06-15",
        "monthly_limit": 500.00
    }
    expense = ExpenseExtraction(**valid_data)
    assert expense.amount == 42.50
    assert expense.category == "Groceries"
    assert expense.merchant == "Trader Joe's"
    assert expense.description == "Weekly grocery shopping"
    assert expense.transaction_date == date(2024, 6, 15)
    assert expense.monthly_limit == 500.00

def test_expense_extraction_without_monthly_limit():
    valid_data = {
        "amount": 42.50,
        "category": "Groceries",
        "merchant": "Trader Joe's",
        "description": "Weekly grocery shopping",
        "transaction_date": "2024-06-15"
    }
    expense = ExpenseExtraction(**valid_data)
    assert expense.amount == 42.50
    assert expense.category == "Groceries"
    assert expense.merchant == "Trader Joe's"
    assert expense.description == "Weekly grocery shopping"
    assert expense.transaction_date == date(2024, 6, 15)

def test_expense_extraction_rejects_negative_amount():
    invalid_data = {
        "amount": -10.00,  # Invalid negative amount
        "category": "Dining",
        "merchant": "Kinton Ramen",
        "description": "Lunch with friends",
        "transaction_date": "2024-06-15"
    }
    with pytest.raises(ValidationError):
        ExpenseExtraction(**invalid_data)

def test_expense_extraction_rejects_invalid_date_format():
    invalid_data = {
        "amount": 25.00,
        "category": "Transport",
        "merchant": "Uber",
        "description": "Ride to airport",
        "transaction_date": "15-06-2024"  # Invalid date format
    }
    with pytest.raises(ValidationError):
        ExpenseExtraction(**invalid_data)

def test_chat_request_accepts_valid_message():
    valid_data = {
        "message": "What is my remaining budget for Groceries this month?"
    }
    chat_request = ChatRequest(**valid_data)
    assert chat_request.message == "What is my remaining budget for Groceries this month?"

def test_chat_request_rejects_empty_message():
    invalid_data = {
        "message": ""  # Invalid empty message
    }
    with pytest.raises(ValidationError):
        ChatRequest(**invalid_data)

def test_extract_and_log_request_accepts_valid_input():
    valid_data = {
        "user_input": "I spent $42.50 at Trader Joe's on groceries yesterday."
    }
    extract_request = ExtractAndLogRequest(**valid_data)
    assert extract_request.user_input == "I spent $42.50 at Trader Joe's on groceries yesterday."

def test_extract_and_log_request_rejects_empty_input():
    invalid_data = {
        "user_input": ""  # Invalid empty input
    }
    with pytest.raises(ValidationError):
        ExtractAndLogRequest(**invalid_data)

def test_chat_response_accepts_valid_reply():
    valid_data = {
        "reply": "Your remaining budget for Groceries this month is $150.00."
    }
    chat_response = ChatResponse(**valid_data)
    assert chat_response.reply == "Your remaining budget for Groceries this month is $150.00."

def test_chat_response_rejects_empty_reply():
    invalid_data = {
        "reply": ""  # Invalid empty reply
    }
    with pytest.raises(ValidationError):
        ChatResponse(**invalid_data)