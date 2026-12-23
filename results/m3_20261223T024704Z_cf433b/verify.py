"""Check the archived M3 evidence offline. Run with Python 3.9+."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def check(ok, label):
    if not ok:
        raise ValueError(label)


def verify():
    sums = read("SHA256SUMS").splitlines()
    check(len(sums) == 37, "File count")
    for line in sums:
        digest, name = line.split(maxsplit=1)
        check(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name)
    print("37 checksums verified")
    manifest = json.loads(read("manifest.json"))
    a, b = [manifest["servers"][key] for key in ("server_A_4k", "server_B_8k")]
    cmd = a["cmd"].copy()
    ctx = cmd.index("--ctx-size") + 1
    check(cmd[ctx] == "4096", "4K command")
    cmd[ctx] = "8192"
    check(cmd == b["cmd"] and a["exit_code"] == b["exit_code"] == 0, "Server controls")
    telemetry = list(csv.DictReader(read("telemetry/telemetry.csv").splitlines()))
    ready = [float(t["gpu_vram_used_mib"]) for t in telemetry if t["phase"] == "ready"]
    print("Ready device MiB", ready, "delta", ready[1] - ready[0])
    prompts = json.loads(read("prompts.json"))
    summaries = json.loads(read("m3_summary.json"))
    calls = [json.loads(line) for line in read("transcripts/requests.jsonl").splitlines()]
    check(len(calls) == 12, "Request count")
    print("Group  tokens  prefill_ms  server_steps/s  notebook_tok/s  wall_s")
    for group, key, n in (("A", "S", 299), ("B", "S", 299), ("C", "L", 4739)):
        messages = [
            {"role": "system", "content": prompts["system_message"]},
            {"role": "user", "content": prompts["prompts"][key]},
        ]
        blob = json.dumps(messages, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        digest = hashlib.sha256(blob.encode()).hexdigest()
        times = []
        subset = [c for c in calls if c["condition"] == group]
        for i, call in enumerate(subset):
            rid = call["request_id"]
            check(rid == f"{group}_{i or 'warmup'}" and call["is_warmup"] == (i == 0), rid)
            check(call["server_group"] == ("server_A_4k" if group == "A" else "server_B_8k"), rid)
            check(call["messages_sha256"] == digest, rid)
            raw = json.loads(read(f"raw_responses/{rid}.json"))
            check(raw == call["raw_api_response"], rid)
            t, u = raw["timings"], raw["usage"]
            check(u["prompt_tokens"] == t["prompt_n"] == n and t["cache_n"] == 0, rid)
            check(raw["choices"][0]["finish_reason"] == "length", rid)
            check(u["completion_tokens"] == t["predicted_n"] == 128, rid)
            seconds = t["predicted_ms"] / 1000
            check(math.isclose(t["predicted_per_second"] * seconds, 127), rid)
            if i:
                times.append((t["prompt_ms"], t["predicted_per_second"],
                              128 / seconds, call["metrics"]["wall_sec_nonstreaming_not_ttft"]))
        check(len(times) == 3, group)
        pre, native, notebook, wall = map(median, zip(*times))
        summary = next(s for s in summaries if s["condition"] == group)
        check(round(notebook, 3) == summary["server_decode_tok_s_median"], group)
        print(f"{group:>5} {n:7} {pre:11.3f} {native:15.2f} {notebook:15.2f} {wall:7.4f}")
    print("C was 61 tokens below the planned minimum.")


if __name__ == "__main__":
    verify()
