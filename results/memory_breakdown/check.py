#!/usr/bin/env python3
"""Where do the 33 GB go? Rebuild the memory breakdown from the archived logs.

Post-release analysis (not part of v1.0.0). CPU only, standard library only:

    python3 results/memory_breakdown/check.py

Buffer sizes are read from llama.cpp's own log lines. Expert sizes are calculated
from the published matrix shapes and the storage cost of each GGUF block type.
The script exits with an error if any stated agreement fails.
"""
import csv
import re
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent
M1 = RESULTS / "m1_20261222T062337Z"
M2 = RESULTS / "m2_20261222T194723Z_731d00"
M3 = RESULTS / "m3_20261223T024704Z_cf433b"
BONUS = RESULTS / "bonus_a100_80gb_20261223T031653Z"
MIB = 2**20

# Published shapes: 40 layers, 256 routed experts, three 2,048 x 512 matrices each.
LAYERS, EXPERTS, WIDTH, INNER = 40, 256, 2048, 512
ROUTED_WEIGHTS = LAYERS * EXPERTS * 3 * WIDTH * INNER

# Average bits per weight, block overhead included.
# Q4_K: 256 weights in 144 bytes. Q8_0: 32 weights in 34 bytes. IQ4_NL: 32 in 18.
BITS = {"q4_K": 144 * 8 / 256, "q8_0": 34 * 8 / 32, "iq4_nl": 18 * 8 / 32}


def mib(weights, kind):
    return weights * BITS[kind] / 8 / MIB


def close(label, a, b, tol):
    print(f"  {label}: {a:,.2f} vs {b:,.2f} MiB (difference {a - b:+,.2f})")
    assert abs(a - b) <= tol, label


def read_log(path):
    text = path.read_text(errors="replace")
    def sizes(pattern):
        return [float(x) for x in re.findall(pattern + r"\s*=\s*([\d.]+) MiB", text)]
    mapped = sizes(r"CPU_Mapped model buffer size")
    return {
        "gpu_weights": sizes(r"CUDA0 model buffer size")[0],
        "ple": max(mapped),
        "token_embedding": min(mapped),
        "kv": sizes(r"llama_kv_cache:\s+CUDA0 KV buffer size"),
        "recurrent": sizes(r"CUDA0 RS buffer size")[0],
        "compute": sizes(r"CUDA0 compute buffer size")[0],
        "tensors": {k: int(n) for k, n in re.findall(r"- type\s+(\w+):\s+(\d+) tensors", text)},
    }


def m2_rows(condition):
    with open(M2 / "telemetry" / "telemetry.csv", newline="") as f:
        return [r for r in csv.DictReader(f) if r["condition"] == condition]


q4 = read_log(M3 / "logs" / "server_A.log")                 # Q4_K_M, 4K, one slot
q8 = read_log(BONUS / "logs" / "b3_q8_0_ctx4096.server.log")  # Q8_0, 4K, four slots
q4_bonus = read_log(BONUS / "logs" / "b3_q4_k_m_ctx4096.server.log")

print("1. The Q4_K_M file, part by part")
experts = mib(ROUTED_WEIGHTS, "q4_K")
total = q4["gpu_weights"] + q4["ple"] + q4["token_embedding"]
rest = total - experts - q4["ple"]
for name, size in [("Routed experts (calculated)", experts), ("PLE n-gram table (logged)", q4["ple"]),
                   ("Everything else", rest), ("Total of the logged buffers", total)]:
    print(f"  {name:<30}{size:>10,.0f} MiB  {size / total:>6.1%}")
file_bytes = int(re.search(r'"total_bytes":\s*(\d+)', (M1 / "run_manifest.json").read_text()).group(1))
close("Logged buffers vs the three files", total, file_bytes / MIB, 12)  # the gap is metadata and vocabulary

print("2. What the GPU held in the M3 4K run")
logged_gpu = q4["gpu_weights"] + sum(q4["kv"]) + q4["recurrent"] + q4["compute"]
print(f"  Weights {q4['gpu_weights']:,.0f} + caches {sum(q4['kv']) + q4['recurrent']:,.0f}"
      f" + working space {q4['compute']:,.0f} = {logged_gpu:,.0f} MiB of 20,696 MiB sampled")

print("3. Q8_0 against Q4_K_M: is the extra memory the experts?")
assert q4_bonus["tensors"]["q4_K"] == 3 * LAYERS and "q4_K" not in q8["tensors"]
assert q8["ple"] == q4_bonus["ple"]
close("GPU weight buffers vs experts at Q8_0 minus Q4_K",
      q8["gpu_weights"] - q4_bonus["gpu_weights"], mib(ROUTED_WEIGHTS, "q8_0") - experts, 0.05)

print("4. M2: do eight of 40 expert layers explain the change?")
eight = experts * 8 / LAYERS
a, b = m2_rows("A"), m2_rows("B")
peak = lambda rows, col: max(float(r[col]) for r in rows if r[col])
ready = lambda rows: next(float(r["gpu_vram_used_mib"]) for r in rows if r["phase"] == "ready")
print(f"  Calculated size of eight expert layers: {eight:,.0f} MiB")
close("Highest sampled server RSS, A minus B", peak(a, "process_rss_mib") - peak(b, "process_rss_mib"), eight, 0.5)
close("GPU memory at readiness, A minus B", ready(a) - ready(b), eight, 100)
close("Highest sampled GPU memory, A minus B", peak(a, "gpu_vram_used_mib") - peak(b, "gpu_vram_used_mib"), eight, 110)

print("5. The fixed-size recurrent state")
delta = 30 * 32 * 128 * 128 * 4 / MIB          # 30 layers, 32 heads, 128 x 128, FP32
conv = 30 * 3 * (2 * 16 * 128 + 32 * 128) * 4 / MIB   # last 3 inputs of each short convolution
ple_conv = 9 * 4 * 2048 * 4 / MIB               # PLE convolution: (4 - 1) x 3 positions, 4 streams
close("60 MiB of memory matrices plus convolution history", delta + conv + ple_conv, q4["recurrent"], 0.01)

print("\nAll checks passed.")
