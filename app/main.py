import asyncio
import logging
from contextlib import asynccontextmanager
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from app.agent import extract_expense_from_text, run_budget_agent
from app.schemas import ChatRequest, ChatResponse, ExtractAndLogRequest
from app.observability import metrics
from app.tools.budget_tools import (
    get_budget_status,
    log_transaction,
    reindex_pending_transactions,
    set_budget_limit,
)
from pathlib import Path
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

load_dotenv()

logger = logging.getLogger(__name__)


async def _recover_pending_indexes() -> None:
    while True:
        try:
            indexed_count = await asyncio.to_thread(reindex_pending_transactions)
            if indexed_count:
                logger.info("Reindexed %s pending transaction(s).", indexed_count)
        except Exception:
            logger.exception("Could not check for pending Chroma indexes.")
        await asyncio.sleep(60)


@asynccontextmanager
async def lifespan(app: FastAPI):
    recovery_task = asyncio.create_task(_recover_pending_indexes())
    try:
        yield
    finally:
        recovery_task.cancel()
        try:
            await recovery_task
        except asyncio.CancelledError:
            pass


app = FastAPI(
    title="Agentic AI Budget Tracker API",
    version="0.1.0",
    lifespan=lifespan,
)

# Allow your local React/TypeScript dev server to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
print(f"Serving frontend from: {FRONTEND_DIR}")
if FRONTEND_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

@app.get("/")
def serve_frontend():
    index_file = FRONTEND_DIR / "index.html"
    if index_file.is_file():
        return FileResponse(index_file)
    else:
        raise HTTPException(status_code=404, detail="Frontend index.html not found")


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/metrics")
def metrics_endpoint():
    return metrics.snapshot()


@app.post("/api/extract-and-log")
def extract_and_log(payload: ExtractAndLogRequest):
    try:
        extracted = extract_expense_from_text(payload.user_input)
        logged = log_transaction(
            amount=extracted.amount,
            category=extracted.category,
            merchant=extracted.merchant,
            description=extracted.description,
            transaction_date=extracted.transaction_date,
            monthly_limit=extracted.monthly_limit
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


@app.post("/api/budgets/limit")
def budget_limit(category: str, monthly_limit: float):
    try:
        return set_budget_limit(category=category, monthly_limit=monthly_limit)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc