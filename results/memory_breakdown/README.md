# Where do the 33 GB go?

**Post-release analysis · December 23, 2026.** This note was written after [v1.0.0](../../docs/releases/v1.0.0.md) and is not part of the accepted M4 synthesis. It uses only the archived logs. No model was loaded and no archived file was changed. Claude did the analysis and wrote the check script. Russell merged it in [PR #29](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/pull/29). It is a knowledge note added after the evidence review, so Codex did not check it.

[Walkthrough](../../notebooks/README.md#6--where-do-the-33-gb-go) · [Results index](../README.md) · [Who We Are](../../agent-handoff/README.md#who-we-are)

## The question

M1 left a puzzle. The Q4_K_M files take 30.64 GiB on disk, but the highest sampled GPU memory was about 20.24 GiB. Which part of the model was not on the GPU?

## The answer

The phrase-lookup table (PLE). The experts were all on the GPU, including the idle ones.

| Part | Size | Share | Location in the M3 4K log | Source |
| --- | ---: | ---: | --- | --- |
| Routed experts | 17,280 MiB | 55.1% | GPU | Calculated |
| PLE n-gram table | 10,987 MiB | 35.0% | `CPU_Mapped`, lazy read enabled | Logged |
| Token embeddings | 515 MiB | 1.6% | `CPU_Mapped` | Logged |
| Everything else | 2,581 MiB | 8.2% | GPU | Remainder |
| **Total** | **31,363 MiB** | | | Logged |

The three files add up to 31,374 MiB. The remaining 10 MiB is about the size of the first file, which holds metadata and the vocabulary.

M1's own log is too short to list buffers. The [M3 4K server](../m3_20261223T024704Z_cf433b/logs/server_A.log) used the same model files, window and slot count, and both servers read **20,696 MiB** of GPU memory at readiness. M1 ran on an A100-40GB and M3 on an A100-80GB, so applying M3's breakdown to M1 is an inference.

## How the expert size was calculated

```text
40 layers × 256 experts × 3 matrices × 2,048 × 512 = 32,212,254,720 weights
At 4.5 bits per weight (Q4_K)                      = 17,280 MiB
```

The file has 120 `q4_K` tensors, which is three per layer: one stack of all 256 experts for each of the three matrices.

## Checks against other records

| Check | Calculated | Recorded | Difference |
| --- | ---: | ---: | ---: |
| Growth in GPU weights from Q4_K_M to Q8_0, if only the experts change | 15,360 MiB | 15,360.00 MiB | 0 |
| M2, loading: highest sampled server memory, A minus B | 3,456 MiB | 3,456.07 MiB | 0.07 |
| M2, GPU memory at readiness, A minus B | 3,456 MiB | 3,390 MiB | −66 |
| M2, highest sampled GPU memory, A minus B | 3,456 MiB | 3,354 MiB | −102 |

The last three rows are one check seen from different angles: eight of 40 layers hold a fifth of the experts, or 3,456 MiB.

The recurrent state is explained too. The DeltaNet matrices take 60 MiB, their short convolutions 2.81 MiB, and the PLE convolution 0.28 MiB. That adds up to the logged **63.09 MiB**.

## What this changes

- **M1's open question has an answer.** The gap between disk and GPU comes from the lookup tables, not from sparse routing.
- **The Q8 and Q4 difference can be attributed.** The [M4 synthesis](../../docs/M4_SYNTHESIS.md#4--why-didnt-q8-double-the-footprint) stopped at "tensors have different sizes". The GPU weight buffers differ by exactly the experts.
- **M2's placement is much better supported.** It is still not proven for each tensor.

## What it does not show

- The M2 logs list no buffers. Matching sizes are strong evidence of placement, not a trace.
- A mapped buffer is a size, not a measurement of how much of the table was in host memory.
- The GPU gap in M2 is 66 to 102 MiB smaller than calculated. Extra working space for moving data between CPU and GPU is a possible reason. We did not measure it.
- About 500 MiB of the 20,696 MiB is outside the logged buffers. GPU driver and runtime overhead is the likely cause.
- The indexer cache holds 256 values per position, while the published indexer key has 128. We have not traced what the runtime stores in the rest.

## Repeat it

From the repository root, with Python 3 and nothing else:

```bash
python3 results/memory_breakdown/check.py
```

[`check.py`](check.py) reads the logs, redoes the arithmetic and stops with an error if any agreement above fails.
