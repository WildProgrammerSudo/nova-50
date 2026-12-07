import argparse, os, time
from llama_cpp import Llama

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=os.getenv("NOVA_MODEL_PATH"))
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--tokens", type=int, default=128)
    args = p.parse_args()
    if not args.model:
        p.error("provide --model or set NOVA_MODEL_PATH")
    llm = Llama(model_path=args.model, n_threads=args.threads, n_ctx=2048, verbose=False)
    prompt = "User: سلام، خودت را به فارسی معرفی کن.\nAssistant:"
    t0 = time.perf_counter()
    out = llm(prompt, max_tokens=args.tokens, temperature=0.0)
    elapsed = time.perf_counter() - t0
    usage = out.get("usage", {})
    count = usage.get("completion_tokens", 0)
    print({"seconds": round(elapsed, 3), "completion_tokens": count,
           "total_tokens_per_second": round(count / elapsed, 2),
           "threads": args.threads, "model": args.model})
if __name__ == "__main__":
    main()
