"""FastAPI surface serving the compiled (optimized) router."""

from fastapi import FastAPI
from pydantic import BaseModel

from carerouter.run import compile_router

app = FastAPI(title="carerouter", version="0.1.0")
_router = compile_router()  # compiled once at startup


class Message(BaseModel):
    message: str


class Route(BaseModel):
    category: str
    confidence: float


@app.post("/route", response_model=Route)
def route(body: Message) -> Route:
    category, confidence = _router.forward(body.message)
    return Route(category=category, confidence=confidence)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "demos": len(_router.demos)}
