"""Verify saved A100-80GB explorer evidence without Colab or model weights."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def check(ok, label):
    if not ok:
        raise ValueError(label)


def verify():
    sums = read("SHA256SUMS").splitlines()
    check(len(sums) == 64, "File count")
    for line in sums:
        digest, name = line.split(maxsplit=1)
        check(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name)
    print("64 checksums verified")
    summary = json.loads(read("bonus_summary.json"))
    rows = list(csv.DictReader(read("telemetry/telemetry.csv").splitlines()))
    runs = {}
    for r in summary["bonus_1_long_context"]:
        runs[f"b1_q4km_ctx{r['ctx_size']}"] = (r, ("short", "medium"))
    for r in summary["bonus_2_lazy_mode"]:
        runs[f"b2_q4km_lazy_{r['lazy_mode']}"] = (r, ("cold", "warm"))
    for r in summary["bonus_3_q8_0_vs_q4_k_m"]:
        runs[f"b3_{r['quant'].lower()}_ctx4096"] = (r, ("smoke", "reasoning"))
    check(len(runs) == 9, "Run count")
    print("Launch                    ready MiB  max MiB  cached tokens per call")
    for tag, (run, prompts) in runs.items():
        log = read(f"logs/{tag}.server.log")
        check("n_slots = 4" in log and run["start"]["ok"], tag)
        samples = [t for t in rows if t["tag"].startswith(tag)]
        ready, = [int(t["vram_used_mib"]) for t in samples if t["tag"] == tag + ":ready"]
        high = max(int(t["vram_used_mib"]) for t in samples)
        cached = []
        for prompt in prompts:
            name = f"raw_responses/{tag}_{prompt}.json"
            raw = json.loads(read(name))
            t, u = raw["timings"], raw["usage"]
            reported = run[prompt if prompt in run else prompt + "_prompt"]
            check(reported["ok"] and raw["choices"][0]["finish_reason"] == "stop", name)
            check(raw["choices"][0]["message"]["content"] == reported["text"], name)
            check(u["prompt_tokens"] == reported["prompt_tokens"] == t["prompt_n"] + t["cache_n"], name)
            check(u["completion_tokens"] == reported["completion_tokens"], name)
            check(round(t["predicted_per_second"], 2) == reported["decode_tps"], name)
            check(round(t["prompt_per_second"], 2) == reported["prompt_tps"], name)
            cached.append(t["cache_n"])
        print(f"{tag:26} {ready:8} {high:8}  {cached}")


if __name__ == "__main__":
    verify()
