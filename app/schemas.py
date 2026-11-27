from pydantic import BaseModel, Field

class ExpenseExtraction(BaseModel):
    amount: float = Field(..., gt=0, description="The amount of the expense")
    category: str = Field(..., description="The category of the expense")
    merchant: str = Field(..., description="The merchant where the expense occurred")
    description: str = Field(..., description="A brief description of the expense")
    transaction_date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$", description="The date of the expense in YYYY-MM-DD format")

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="The message to send to the chat model")

class ChatResponse(BaseModel):
    reply: str

class ExtractAndLogRequest(BaseModel):
    user_input: str = Field(..., min_length=1, description="The user's input describing the expense")