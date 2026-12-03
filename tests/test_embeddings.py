import app.embeddings as embeddings
import pytest

def test_get_embedding_returns_correct_length():
    text = "Test embedding"
    embedding = embeddings.get_embedding(text)
    assert isinstance(embedding, list)
    assert len(embedding) == 768

def test_get_embedding_raises_value_error_for_incorrect_length(monkeypatch):
    # Mock the get_genai_client to return a client that produces an incorrect embedding length
    class MockClient:
        class Models:
            def embed_content(self, model, contents, config):
                class Result:
                    embeddings = [type('Embedding', (object,), {'values': [0.0] * 500})()]  # Incorrect length
                return Result()
        models = Models()

    monkeypatch.setattr(embeddings, "get_genai_client", lambda: MockClient())

    with pytest.raises(ValueError, match="Expected 768-dim embedding, got 500") as e:
        embeddings.get_embedding("Test embedding")

def test_get_genai_client_raises_value_error_when_api_key_not_set(monkeypatch):
    # Temporarily unset the GEMINI_API_KEY environment variable
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(ValueError, match="GEMINI_API_KEY environment variable is not set.") as e:
        embeddings.get_genai_client()