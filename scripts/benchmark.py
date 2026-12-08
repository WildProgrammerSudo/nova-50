"""Measure prompt processing and decode throughput for a local GGUF model.

Decode throughput is measured separately from prompt prefill using llama-cpp-
python's low-level eval/generate interface. The final generated token is not
fed back into the context before stopping, so the decode estimate is slightly
conservative for short runs.
"""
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
    try:
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if platform.system() == "Darwin":
            return round(value / (1024 ** 2), 1)
        return round(value / 1024, 1)
    except (ImportError, AttributeError, OSError):
        return None


def run_once(llm, prompt, requested_tokens):
    prompt_tokens = llm.tokenize(prompt.encode("utf-8"), add_bos=True)
    llm.reset()
    prefill_started = time.perf_counter()
    llm.eval(prompt_tokens)
    prefill_seconds = time.perf_counter() - prefill_started

    generated = []
    decode_started = time.perf_counter()
    generator = llm.generate([], reset=False, temp=0.0, top_k=1, top_p=1.0)
    try:
        for token in generator:
            generated.append(token)
            if token == llm.token_eos() or len(generated) >= requested_tokens:
                break
    finally:
        generator.close()
    decode_seconds = time.perf_counter() - decode_started

    return {
        "prompt_tokens": len(prompt_tokens),
        "completion_tokens": len(generated),
        "prompt_tokens_per_second": round(len(prompt_tokens) / prefill_seconds, 2) if prefill_seconds else None,
        "decode_tokens_per_second": round(len(generated) / decode_seconds, 2) if decode_seconds else None,
        "prompt_seconds": round(prefill_seconds, 4),
        "decode_seconds": round(decode_seconds, 4),
        "sample_output": llm.detokenize(generated).decode("utf-8", errors="replace"),
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark NOVA GGUF prompt and decode throughput")
    parser.add_argument("--model", default=os.getenv("NOVA_MODEL_PATH"))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()

    if not args.model:
        parser.error("provide --model or set NOVA_MODEL_PATH")
    if min(args.threads, args.context, args.tokens, args.runs) < 1 or args.warmup < 0:
        parser.error("threads, context, tokens and runs must be positive; warmup cannot be negative")

    llm = Llama(
        model_path=args.model,
        n_ctx=args.context,
        n_threads=args.threads,
        n_threads_batch=args.threads,
        n_batch=min(64, args.context),
        use_mmap=True,
        use_mlock=False,
        verbose=False,
    )
    prompt = "System: You are a concise bilingual assistant.\nUser: سلام. Introduce yourself briefly in Persian and English.\nAssistant:"
    for _ in range(args.warmup):
        run_once(llm, prompt, args.tokens)
    samples = [run_once(llm, prompt, args.tokens) for _ in range(args.runs)]

    decode_values = [row["decode_tokens_per_second"] for row in samples if row["decode_tokens_per_second"]]
    prompt_values = [row["prompt_tokens_per_second"] for row in samples if row["prompt_tokens_per_second"]]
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
        "median_prompt_tokens_per_second": round(statistics.median(prompt_values), 2) if prompt_values else None,
        "peak_process_rss_mib": peak_rss_mib(),
        "runs": samples,
        "acceptance_target_tokens_per_second": 50,
        "passed_speed_target": bool(decode_values) and statistics.median(decode_values) >= 50,
        "note": "Decode timing excludes prompt prefill. Record whole-system RAM and SIMD flags separately; process RSS alone does not certify a 2 GB system.",
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
