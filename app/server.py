"""
Speculative Decoding Inference Server
======================================
Serves a target LLM accelerated by a smaller draft model using speculative
decoding. Exposes a FastAPI endpoint compatible with a minimal OpenAI-style
chat completion schema, and logs latency/throughput metrics that can be
scraped by Prometheus or pushed to MLflow (see benchmarks/run_benchmark.py).

Design notes
------------
- Draft model proposes K tokens greedily (or via sampling) per step.
- Target model verifies the K draft tokens in a single forward pass.
- Accepted tokens are kept; on first rejection we resample from the
  target distribution and discard the rest of the draft continuation.
- This is the standard speculative decoding algorithm (Leviathan et al.,
  Chen et al. 2023), implemented here in a minimal, readable form rather
  than relying on a framework default, so the acceptance-rate / latency
  tradeoff is fully inspectable and tunable for the benchmark suite.
"""

import os
import time
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("spec-decode")

TARGET_MODEL = os.environ.get("TARGET_MODEL", "gpt2-medium")
DRAFT_MODEL = os.environ.get("DRAFT_MODEL", "gpt2")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DRAFT_K = int(os.environ.get("DRAFT_K", "4"))  # tokens proposed per step


@dataclass
class ModelBundle:
    target_model: AutoModelForCausalLM
    draft_model: AutoModelForCausalLM
    tokenizer: AutoTokenizer


models: dict[str, ModelBundle] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"Loading target model: {TARGET_MODEL} on {DEVICE}")
    tokenizer = AutoTokenizer.from_pretrained(TARGET_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    target_model = AutoModelForCausalLM.from_pretrained(TARGET_MODEL).to(DEVICE)
    target_model.eval()

    logger.info(f"Loading draft model: {DRAFT_MODEL} on {DEVICE}")
    draft_model = AutoModelForCausalLM.from_pretrained(DRAFT_MODEL).to(DEVICE)
    draft_model.eval()

    models["bundle"] = ModelBundle(target_model, draft_model, tokenizer)
    logger.info("Models loaded. Server ready.")
    yield
    models.clear()


app = FastAPI(title="Speculative Decoding Inference Server", lifespan=lifespan)


class CompletionRequest(BaseModel):
    prompt: str = Field(..., description="Input prompt text")
    max_new_tokens: int = Field(64, ge=1, le=512)
    use_speculative: bool = Field(True, description="If false, falls back to plain target-only decoding")
    temperature: float = Field(0.0, ge=0.0, le=2.0)


class CompletionResponse(BaseModel):
    text: str
    new_tokens_generated: int
    latency_ms: float
    tokens_per_sec: float
    accepted_draft_tokens: int
    proposed_draft_tokens: int
    acceptance_rate: float
    mode: str


@torch.no_grad()
def speculative_generate(prompt: str, max_new_tokens: int, temperature: float) -> dict:
    bundle = models["bundle"]
    tok, target, draft = bundle.tokenizer, bundle.target_model, bundle.draft_model

    input_ids = tok(prompt, return_tensors="pt").input_ids.to(DEVICE)
    generated = 0
    accepted_total = 0
    proposed_total = 0

    while generated < max_new_tokens:
        k = min(DRAFT_K, max_new_tokens - generated)

        # 1. Draft model proposes k tokens autoregressively (cheap, small model)
        draft_ids = input_ids.clone()
        proposed_tokens = []
        for _ in range(k):
            logits = draft(draft_ids).logits[:, -1, :]
            next_id = _sample(logits, temperature)
            proposed_tokens.append(next_id.item())
            draft_ids = torch.cat([draft_ids, next_id], dim=-1)

        # 2. Target model verifies all k proposed tokens in ONE forward pass
        verify_ids = torch.cat(
            [input_ids, torch.tensor([proposed_tokens], device=DEVICE)], dim=-1
        )
        target_logits = target(verify_ids).logits

        # 3. Accept/reject tokens left-to-right
        accepted = 0
        base_len = input_ids.shape[1]
        for i, tok_id in enumerate(proposed_tokens):
            target_next = _sample(target_logits[:, base_len - 1 + i, :], temperature)
            if target_next.item() == tok_id:
                accepted += 1
            else:
                break

        proposed_total += k
        accepted_total += accepted

        if accepted > 0:
            input_ids = torch.cat(
                [input_ids, torch.tensor([proposed_tokens[:accepted]], device=DEVICE)], dim=-1
            )
            generated += accepted

        # 4. Resample one token from target distribution at the rejection point
        if accepted < k and generated < max_new_tokens:
            correction_logits = target_logits[:, base_len - 1 + accepted, :]
            correction_token = _sample(correction_logits, temperature)
            input_ids = torch.cat([input_ids, correction_token], dim=-1)
            generated += 1

        if input_ids[0, -1].item() == tok.eos_token_id:
            break

    text = tok.decode(input_ids[0], skip_special_tokens=True)
    return {
        "text": text,
        "generated": generated,
        "accepted": accepted_total,
        "proposed": proposed_total,
    }


@torch.no_grad()
def target_only_generate(prompt: str, max_new_tokens: int, temperature: float) -> dict:
    bundle = models["bundle"]
    tok, target = bundle.tokenizer, bundle.target_model
    input_ids = tok(prompt, return_tensors="pt").input_ids.to(DEVICE)

    for _ in range(max_new_tokens):
        logits = target(input_ids).logits[:, -1, :]
        next_id = _sample(logits, temperature)
        input_ids = torch.cat([input_ids, next_id], dim=-1)
        if next_id.item() == tok.eos_token_id:
            break

    text = tok.decode(input_ids[0], skip_special_tokens=True)
    return {"text": text, "generated": input_ids.shape[1], "accepted": 0, "proposed": 0}


def _sample(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature <= 0.0:
        return logits.argmax(dim=-1, keepdim=True)
    probs = torch.softmax(logits / temperature, dim=-1)
    return torch.multinomial(probs, num_samples=1)


@app.post("/v1/completions", response_model=CompletionResponse)
def completions(req: CompletionRequest):
    if "bundle" not in models:
        raise HTTPException(503, "Models not loaded yet")

    start = time.perf_counter()
    if req.use_speculative:
        result = speculative_generate(req.prompt, req.max_new_tokens, req.temperature)
        mode = "speculative"
    else:
        result = target_only_generate(req.prompt, req.max_new_tokens, req.temperature)
        mode = "target_only"
    elapsed_ms = (time.perf_counter() - start) * 1000

    acceptance_rate = (
        result["accepted"] / result["proposed"] if result["proposed"] > 0 else 0.0
    )
    tokens_per_sec = result["generated"] / (elapsed_ms / 1000) if elapsed_ms > 0 else 0.0

    return CompletionResponse(
        text=result["text"],
        new_tokens_generated=result["generated"],
        latency_ms=round(elapsed_ms, 2),
        tokens_per_sec=round(tokens_per_sec, 2),
        accepted_draft_tokens=result["accepted"],
        proposed_draft_tokens=result["proposed"],
        acceptance_rate=round(acceptance_rate, 3),
        mode=mode,
    )


@app.get("/healthz")
def healthz():
    return {"status": "ok", "device": DEVICE, "models_loaded": "bundle" in models}


@app.get("/readyz")
def readyz():
    if "bundle" not in models:
        raise HTTPException(503, "not ready")
    return {"status": "ready"}
