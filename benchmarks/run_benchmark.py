"""
Benchmark harness: compares speculative decoding vs. target-only decoding
across prompt lengths and draft-token-K values, logging every run to MLflow
so results are versioned and comparable across commits/configs.

Usage:
    python benchmarks/run_benchmark.py --server http://localhost:8000
"""

import argparse
import statistics
import time

import mlflow
import requests

PROMPTS = [
    "The future of artificial intelligence is",
    "In a distant galaxy, explorers discovered",
    "The key principles of distributed systems include",
    "Climate change mitigation strategies often involve",
]


def run_single(server: str, prompt: str, use_speculative: bool, max_new_tokens: int = 64):
    resp = requests.post(
        f"{server}/v1/completions",
        json={
            "prompt": prompt,
            "max_new_tokens": max_new_tokens,
            "use_speculative": use_speculative,
            "temperature": 0.0,
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()


def benchmark_mode(server: str, use_speculative: bool, runs_per_prompt: int = 3):
    latencies, tps, acceptance_rates = [], [], []
    for prompt in PROMPTS:
        for _ in range(runs_per_prompt):
            result = run_single(server, prompt, use_speculative)
            latencies.append(result["latency_ms"])
            tps.append(result["tokens_per_sec"])
            if use_speculative:
                acceptance_rates.append(result["acceptance_rate"])
    return {
        "mean_latency_ms": statistics.mean(latencies),
        "p50_latency_ms": statistics.median(latencies),
        "p95_latency_ms": sorted(latencies)[int(len(latencies) * 0.95) - 1],
        "mean_tokens_per_sec": statistics.mean(tps),
        "mean_acceptance_rate": statistics.mean(acceptance_rates) if acceptance_rates else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", default="http://localhost:8000")
    parser.add_argument("--runs-per-prompt", type=int, default=3)
    parser.add_argument("--experiment", default="spec-decode-serving-benchmarks")
    args = parser.parse_args()

    mlflow.set_experiment(args.experiment)

    with mlflow.start_run(run_name=f"benchmark-{int(time.time())}"):
        mlflow.log_param("runs_per_prompt", args.runs_per_prompt)
        mlflow.log_param("num_prompts", len(PROMPTS))

        print("Running target-only baseline...")
        baseline = benchmark_mode(args.server, use_speculative=False, runs_per_prompt=args.runs_per_prompt)
        for k, v in baseline.items():
            if v is not None:
                mlflow.log_metric(f"baseline_{k}", v)
        print(baseline)

        print("Running speculative decoding...")
        spec = benchmark_mode(args.server, use_speculative=True, runs_per_prompt=args.runs_per_prompt)
        for k, v in spec.items():
            if v is not None:
                mlflow.log_metric(f"speculative_{k}", v)
        print(spec)

        speedup = baseline["mean_latency_ms"] / spec["mean_latency_ms"]
        mlflow.log_metric("latency_speedup_factor", speedup)
        print(f"\nSpeedup from speculative decoding: {speedup:.2f}x")
        print(f"Mean draft acceptance rate: {spec['mean_acceptance_rate']:.1%}")


if __name__ == "__main__":
    main()
