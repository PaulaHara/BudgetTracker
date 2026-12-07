import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

from app.observability import (
    instrument_call,
    record_embedding_token_usage,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

def get_genai_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable is not set.")
    return genai.Client(api_key=api_key)

def get_embedding(text: str) -> list[float]:
    client = get_genai_client()
    model = "gemini-embedding-001"
    result = instrument_call(
        "embedding_call",
        lambda: client.models.embed_content(
            model=model,
            contents=text,
            config=types.EmbedContentConfig(output_dimensionality=768),
        ),
        model=model,
    )
    record_embedding_token_usage(result, model)
    embedding = list(result.embeddings[0].values)
    if len(embedding) != 768:
        raise ValueError(f"Expected 768-dim embedding, got {len(embedding)}")
    return embedding