from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from app.agent import extract_expense_from_text, run_budget_agent
from app.schemas import ChatRequest, ChatResponse, ExtractAndLogRequest
from app.tools.budget_tools import get_budget_status, log_transaction

load_dotenv()

app = FastAPI(title="Agentic AI Budget Tracker API", version="0.1.0")

# Allow your local React/TypeScript dev server to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {"message": "Agentic AI Budget Tracker API is running", "docs": "/docs"}

@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/api/extract-and-log")
def extract_and_log(payload: ExtractAndLogRequest):
    try:
        extracted = extract_expense_from_text(payload.text)
        logged = log_transaction(
            amount=extracted.amount,
            category=extracted.category,
            merchant=extracted.merchant,
            description=extracted.description,
            transaction_date=extracted.date,
        )
        return {"extracted": extracted.model_dump(), "result": logged}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/agent/chat", response_model=ChatResponse)
def agent_chat(payload: ChatRequest):
    try:
        reply = run_budget_agent(payload.message)
        return ChatResponse(reply=reply)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/budgets")
def list_budgets(category: str | None = None, month: str | None = None):
    try:
        return get_budget_status(category=category, month=month)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc