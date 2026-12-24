"""OpenAI-compatible FastAPI streaming HTTP server for NemoChonk-Nano-95B."""

from __future__ import annotations

import json
import threading
import time
import uuid
from typing import Any, Optional

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .config import SamplingParams
from .model import NemoChonkEngine


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "nemochonk-nano-95b"
    messages: list[ChatMessage]
    max_tokens: int = Field(default=512, ge=1, le=16384)
    temperature: float = Field(default=0.6, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, ge=0.0, le=1.0)
    top_k: int = Field(default=0, ge=0)
    min_p: float = Field(default=0.005, ge=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.0, ge=0.5, le=2.0)
    stream: bool = False
    seed: Optional[int] = None
    thinking: bool = False


class CompletionRequest(BaseModel):
    model: str = "nemochonk-nano-95b"
    prompt: str
    max_tokens: int = Field(default=256, ge=1, le=16384)
    temperature: float = Field(default=0.6, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, ge=0.0, le=1.0)
    top_k: int = Field(default=0, ge=0)
    min_p: float = Field(default=0.005, ge=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.0, ge=0.5, le=2.0)
    stream: bool = False
    seed: Optional[int] = None


def create_app(engine: NemoChonkEngine) -> FastAPI:
    app = FastAPI(title="NemoChonk SweetSpot Engine", version="1.0.0")
    gen_lock = threading.Lock()

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
            "vram_slots": engine.expert_cache.vram_cap,
            "ram_slots": engine.expert_cache.ram_cap,
        }

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": "nemochonk-nano-95b",
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "mistralai",
                }
            ],
        }

    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatCompletionRequest):
        prompt_ids = engine.tokenizer.format_chat(
            [m.model_dump() for m in req.messages],
            add_generation_prompt=True,
            thinking=req.thinking,
        )
        sp = SamplingParams(
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
            min_p=req.min_p,
            repetition_penalty=req.repetition_penalty,
            seed=req.seed,
        )
        req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        if req.stream:
            def event_gen():
                with gen_lock:
                    for text, stats in engine.generate_stream(prompt_ids, sp, reset=True):
                        if text:
                            chunk = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": req.model,
                                "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}],
                            }
                            yield f"data: {json.dumps(chunk)}\n\n"
                        if stats is not None:
                            done = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": req.model,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                                "usage": {
                                    "prompt_tokens": stats.prompt_tokens,
                                    "completion_tokens": stats.generated_tokens,
                                    "total_tokens": stats.prompt_tokens + stats.generated_tokens,
                                },
                            }
                            yield f"data: {json.dumps(done)}\n\n"
                    yield "data: [DONE]\n\n"

            return StreamingResponse(event_gen(), media_type="text/event-stream")

        with gen_lock:
            parts = []
            final_stats = None
            for text, stats in engine.generate_stream(prompt_ids, sp, reset=True):
                if text:
                    parts.append(text)
                if stats is not None:
                    final_stats = stats
        full_text = "".join(parts)
        return {
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": req.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": full_text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": final_stats.prompt_tokens if final_stats else len(prompt_ids),
                "completion_tokens": final_stats.generated_tokens if final_stats else 0,
                "total_tokens": (final_stats.prompt_tokens + final_stats.generated_tokens) if final_stats else len(prompt_ids),
            },
        }

    @app.post("/v1/completions")
    def completions(req: CompletionRequest):
        prompt_ids = engine.tokenizer.encode(req.prompt, add_bos=True)
        sp = SamplingParams(
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
            min_p=req.min_p,
            repetition_penalty=req.repetition_penalty,
            seed=req.seed,
        )
        req_id = f"cmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        if req.stream:
            def event_gen():
                with gen_lock:
                    for text, stats in engine.generate_stream(prompt_ids, sp, reset=True):
                        if text:
                            chunk = {
                                "id": req_id,
                                "object": "text_completion",
                                "created": created,
                                "model": req.model,
                                "choices": [{"index": 0, "text": text, "finish_reason": None}],
                            }
                            yield f"data: {json.dumps(chunk)}\n\n"
                        if stats is not None:
                            done = {
                                "id": req_id,
                                "object": "text_completion",
                                "created": created,
                                "model": req.model,
                                "choices": [{"index": 0, "text": "", "finish_reason": "stop"}],
                            }
                            yield f"data: {json.dumps(done)}\n\n"
                    yield "data: [DONE]\n\n"

            return StreamingResponse(event_gen(), media_type="text/event-stream")

        with gen_lock:
            parts = []
            final_stats = None
            for text, stats in engine.generate_stream(prompt_ids, sp, reset=True):
                if text:
                    parts.append(text)
                if stats is not None:
                    final_stats = stats
        return {
            "id": req_id,
            "object": "text_completion",
            "created": created,
            "model": req.model,
            "choices": [{"index": 0, "text": "".join(parts), "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": final_stats.prompt_tokens if final_stats else len(prompt_ids),
                "completion_tokens": final_stats.generated_tokens if final_stats else 0,
                "total_tokens": (final_stats.prompt_tokens + final_stats.generated_tokens) if final_stats else len(prompt_ids),
            },
        }

    return app
