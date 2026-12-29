import pytest
from fastapi.testclient import TestClient

from transformer.api import create_app


def fake_translator(text: str, beam_size: int) -> str:
    if text == "too long":
        raise ValueError("Text is longer than 128 tokens")
    return f"de({beam_size}): {text}"


@pytest.fixture
def client():
    with TestClient(create_app(fake_translator)) as test_client:
        yield test_client


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_translate_uses_greedy_by_default(client):
    response = client.post("/translate", json={"text": "  A dog.  "})
    assert response.status_code == 200
    assert response.json() == {"translation": "de(1): A dog."}


@pytest.mark.parametrize(
    "payload",
    [
        {"text": "   "},
        {"text": "a" * 501},
        {"text": "A dog.", "beam_size": 9},
        {"text": "too long"},
        {},
    ],
)
def test_bad_input_is_rejected(client, payload):
    assert client.post("/translate", json=payload).status_code == 422
