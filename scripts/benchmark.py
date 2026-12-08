"""Reproducible llama.cpp decode benchmark for a local GGUF model."""
import argparse
import json
import os
import platform
import statistics
import time

from llama_cpp import Llama


def cpu_description():
    return platform.processor() or platform.machine() or "unknown"


def peak_rss_mib():
    # resource is not available on every platform (notably standard Windows Python).
    try:
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if platform.system() == "Darwin":
            return round(value / (1024 ** 2), 1)
        return round(value / 1024, 1)  # Linux reports KiB.
    except (ImportError, AttributeError, OSError):
        return None


def main():
    parser = argparse.ArgumentParser(description="Benchmark NOVA GGUF decode speed")
    parser.add_argument("--model", default=os.getenv("NOVA_MODEL_PATH"))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()

    if not args.model:
        parser.error("provide --model or set NOVA_MODEL_PATH")
    if min(args.threads, args.context, args.tokens, args.runs) < 1 or args.warmup < 0:
        parser.error("threads, context, tokens and runs must be positive; warmup cannot be negative")

    llm = Llama(
        model_path=args.model,
        n_ctx=args.context,
        n_threads=args.threads,
        n_batch=min(128, args.context),
        use_mmap=True,
        use_mlock=False,
        verbose=False,
    )
    prompt = "User: سلام. Please introduce yourself briefly in Persian and English.\nAssistant:"
    samples = []

    for index in range(args.warmup + args.runs):
        llm.reset()
        started = time.perf_counter()
        result = llm.create_completion(
            prompt=prompt,
            max_tokens=args.tokens,
            temperature=0.0,
            seed=1234,
            echo=False,
        )
        wall_seconds = time.perf_counter() - started
        timing = result.get("timings", {})
        decode_tps = timing.get("predicted_per_second")
        prompt_tps = timing.get("prompt_per_second")
        completion_tokens = result.get("usage", {}).get("completion_tokens", 0)
        if index >= args.warmup:
            samples.append({
                "decode_tokens_per_second": round(float(decode_tps), 2) if decode_tps else None,
                "prompt_tokens_per_second": round(float(prompt_tps), 2) if prompt_tps else None,
                "completion_tokens": completion_tokens,
                "wall_seconds": round(wall_seconds, 3),
            })

    decode_values = [x["decode_tokens_per_second"] for x in samples if x["decode_tokens_per_second"]]
    report = {
        "model": args.model,
        "cpu": cpu_description(),
        "platform": platform.platform(),
        "threads": args.threads,
        "context": args.context,
        "requested_tokens": args.tokens,
        "warmup_runs": args.warmup,
        "measured_runs": args.runs,
        "median_decode_tokens_per_second": round(statistics.median(decode_values), 2) if decode_values else None,
        "peak_process_rss_mib": peak_rss_mib(),
        "runs": samples,
        "acceptance_target_tokens_per_second": 50,
        "passed_speed_target": bool(decode_values) and statistics.median(decode_values) >= 50,
        "note": "Record full CPU model, SIMD flags, RAM and whole-system memory separately; this script cannot certify 2 GB system RAM by itself.",
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
