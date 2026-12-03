from typing import Annotated
from datetime import date
from pydantic import BaseModel, Field, StringConstraints

class ExpenseExtraction(BaseModel):
    amount: float = Field(..., gt=0, description="The amount of the expense")
    category: str = Field(..., description="The category of the expense")
    merchant: str = Field(..., description="The merchant where the expense occurred")
    description: str = Field(..., description="A brief description of the expense")
    transaction_date: date = Field(..., description="The date of the expense in YYYY-MM-DD format")
    monthly_limit: float | None = Field(None, gt=0, description="Optional monthly limit for the category")

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="The message to send to the chat model")

class ChatResponse(BaseModel):
    reply: Annotated[
        str, 
        StringConstraints(strip_whitespace=True, min_length=1)
    ] = Field(..., description="The reply from the chat model")

class ExtractAndLogRequest(BaseModel):
    user_input: str = Field(..., min_length=1, description="The user's input describing the expense")