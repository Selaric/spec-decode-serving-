# Speculative Decoding Inference Server

A production-style LLM serving system that accelerates autoregressive
generation using **speculative decoding** — a small draft model proposes
multiple tokens per step, and the target model verifies them in a single
forward pass, cutting wall-clock latency without changing output
distribution (for greedy/temperature-0 decoding).

This project demonstrates the full path from a research technique to a
deployable service: model serving, containerization, Kubernetes deployment
with autoscaling, and experiment tracking for benchmark results.

## Why speculative decoding

Standard autoregressive decoding generates one token per forward pass
through the full target model — expensive when the target model is large.
Speculative decoding amortizes that cost: a cheap draft model proposes a
short continuation, and the target model checks all proposed tokens in one
pass. Accepted tokens are "free" relative to baseline decoding; rejected
tokens fall back to standard sampling from the target model, so output
quality is unaffected.

## Architecture

```
                    ┌─────────────────────┐
   POST /v1/        │   FastAPI Server     │
   completions  ───► │  (app/server.py)    │
                    └──────────┬───────────┘
                               │
                ┌──────────────┴──────────────┐
                │                              │
        ┌───────▼───────┐            ┌─────────▼────────┐
        │  Draft Model   │            │   Target Model    │
        │  (gpt2, small) │            │ (gpt2-medium)      │
        │  proposes K    │            │ verifies K tokens   │
        │  tokens        │            │ in ONE forward pass │
        └────────────────┘            └────────────────────┘
```

Deployed behind a Kubernetes `Deployment` + `Service`, with a
`HorizontalPodAutoscaler` reacting to CPU utilization, and GPU resources
requested per pod via `nvidia.com/gpu`.

## Repo layout

```
app/server.py            FastAPI server + speculative decoding algorithm
benchmarks/run_benchmark.py   Latency/throughput benchmark harness, logs to MLflow
tests/test_sampling.py   Unit tests for the sampling/verification logic
k8s/deployment.yaml       Deployment + Service manifest (GPU requests, probes)
k8s/hpa.yaml              HorizontalPodAutoscaler manifest
Dockerfile                 CUDA-base image for the server
.github/workflows/ci.yml  Lint, test, build & push image to GHCR
```

## Running locally

```bash
pip install -r requirements.txt
uvicorn app.server:app --host 0.0.0.0 --port 8000

curl -X POST localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt": "The future of AI is", "max_new_tokens": 64, "use_speculative": true}'
```

## Benchmarking

```bash
mlflow ui &   # view results at localhost:5000
python benchmarks/run_benchmark.py --server http://localhost:8000
```

The benchmark harness runs both speculative and target-only decoding across
a fixed prompt set, logging mean/p50/p95 latency, tokens/sec, and draft
acceptance rate to MLflow so results are versioned across model/config
changes (e.g. different `DRAFT_K` values or draft model choices).

## Deploying to Kubernetes

```bash
docker build -t ghcr.io/<you>/spec-decode-serving:latest .
docker push ghcr.io/<you>/spec-decode-serving:latest

kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/hpa.yaml
```

## Configuration

| Env var        | Default       | Description                          |
|----------------|---------------|---------------------------------------|
| `TARGET_MODEL` | `gpt2-medium` | HF model id for the target model      |
| `DRAFT_MODEL`  | `gpt2`        | HF model id for the draft model       |
| `DRAFT_K`      | `4`           | Tokens proposed per speculative step  |

## Notes on scope

The draft/target pair here uses small GPT-2 variants so the project runs
without a GPU cluster for development and CI. The same architecture swaps
in directly for larger pairs (e.g. a distilled draft model alongside a
7B+ target model), which is where speculative decoding's latency win
becomes most significant in production serving.
