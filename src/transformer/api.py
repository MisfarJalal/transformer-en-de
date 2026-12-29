"""Web service for English-to-German translation."""

import logging
import os
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, StringConstraints
from tokenizers import Tokenizer

from transformer.decoding import load_model, translate

MAX_TOKENS = 128
Translator = Callable[[str, int], str]
logger = logging.getLogger("transformer.api")


class TranslationRequest(BaseModel):
    text: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)
    ]
    beam_size: int = Field(default=1, ge=1, le=4)


class TranslationResponse(BaseModel):
    translation: str


def load_translator() -> Translator:
    model = load_model(os.getenv("MODEL_PATH", "models/best.pt"))
    tokenizer = Tokenizer.from_file(
        os.getenv("TOKENIZER_PATH", "data/tokenizer/tokenizer.json")
    )

    def run(text: str, beam_size: int) -> str:
        if len(tokenizer.encode(text).ids) > MAX_TOKENS:
            raise ValueError(f"Text is longer than {MAX_TOKENS} tokens")
        return translate(model, tokenizer, text, beam_size)

    return run


def create_app(translator: Translator | None = None) -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    state: dict[str, Translator] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state["translate"] = translator or load_translator()
        yield

    app = FastAPI(title="English to German translator", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/translate")
    def translate_text(request: TranslationRequest) -> TranslationResponse:
        start = time.perf_counter()
        try:
            result = state["translate"](request.text, request.beam_size)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        logger.info(
            "translated chars=%d beam=%d ms=%.0f",
            len(request.text),
            request.beam_size,
            (time.perf_counter() - start) * 1000,
        )
        return TranslationResponse(translation=result)

    return app
