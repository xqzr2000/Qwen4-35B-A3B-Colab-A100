# M2 · What changed when we requested CPU expert weights?

**December 22, 2026 UTC · A100-SXM4-40GB · Placement unverified**

With `--n-cpu-moe 8`, the highest sampled GPU memory was **3,354 MiB lower** and median decode throughput was **32.3% lower** than with `--n-cpu-moe 0`. Both configurations served all four requests. Russell accepted the configuration comparison in [PR #14](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/pull/14). The [follow-up review](../../docs/LEARNING_PROGRESS.md#december-22-2026-utc--what-we-will-carry-into-m3) found no additional records identifying final tensor placement.

[Who We Are](../../agent-handoff/README.md#who-we-are) · [Plan as merged](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/blob/4d05225e8c628d112ddec77fa021152d40917208/docs/M2_EXPERIMENT_PLAN.md) · [CPU preparation](../../notebooks/04_Qwen4_M2_Expert_Placement_CPU.ipynb) · [A100 outputs](../../notebooks/04_Qwen4_M2_Expert_Placement_A100.ipynb) · [Results index](../README.md)

Russell and the Colab agent ran the experiment. Codex reviewed the saved outputs against the merged plan and recomputed the figures offline. **View the A100 export only.** It has GPU work enabled and automatic runtime release disabled.

## What we measured

We predicted lower GPU use, more host work and possibly slower generation. We ran A first, stopped its server, then ran B on the same allocation. Both used the same prompt and a fresh server. Each had one application warmup and three sequential measured requests.

| Metric | A · GPU-first (0) | B · first eight requested on CPU (8) | B − A |
| --- | ---: | ---: | ---: |
| Ready after launch, single observation (s) | 8.27 | 6.53 | −1.74 |
| Median prompt processing (tok/s) | 474.83 | 129.15 | −345.68 |
| Median decode, notebook (tok/s) | 106.74 | 72.27 | −34.47 |
| Median decode, server (steps/s) | 106.33 | 71.95 | −34.38 |
| Median request wall time (s) | 2.567 | 3.694 | +1.127 |
| Highest sampled device VRAM (MiB) | 20,726 | 17,372 | −3,354 |
| Highest sampled server RSS during loading (MiB) | 20,806.33 | 17,350.26 | −3,456.07 |
| Highest sampled server RSS during measured requests (MiB) | 1,996.10 | 4,429.40 | +2,433.30 |
| Lowest sampled host MemAvailable (GiB) | 78.934 | 78.886 | −0.048 |

Medians exclude warmups. The [original summary](m2_summary.json) subtracts rounded values, yielding +1.12 s and −0.04 GiB. The table uses the finer precision in the [transcripts](transcripts/m2_transcripts.jsonl) and [telemetry](telemetry/telemetry.csv). These nonstreaming calls measured total request time. Time to first token was unavailable.

### Why the two memory readings tell different stories

![Both profiles reached their highest server RSS during loading. During the measured requests B stayed above 4,300 MiB while A stayed below 2,000 MiB.](rss.svg)

We aligned each trace to its first measured request. Markers show samples from loading through the last measured request. Across the full recording there are 90 rows, including one initial reading, 42 for A and 47 for B. The median interval was 0.500 s. Brief peaks could fall between samples.

The [CSV](telemetry/telemetry.csv) shows **both overall RSS maxima occurred during loading**. By readiness, RSS had fallen to 1,132.03 MiB for A and 1,461.04 MiB for B. During the measured requests, even B’s lowest sample (4,303.11 MiB) exceeded A’s highest. The original summary alone hides this reversal.

The notebook reads Linux `VmRSS`, which includes resident file-backed pages. The [pinned loader](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/src/llama-model-loader.cpp#L2044-L2056) can unmap parts of mapped files at the end of loading. That could contribute to the drop. We lack per-mapping data to attribute it. Host MemAvailable changed little between profiles. Adding process RSS to the host page cache would risk counting shared pages twice.

## What the logs establish about placement

The [actual commands](run_manifest.json) differ only in the value of `--n-cpu-moe`. The [flag handler](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/common/arg.cpp#L2753-L2762) builds [expert weight patterns](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/common/common.h#L1304-L1323) for blocks 0–7 in B.

Only [B, line 5](logs/llama_server_B.log#L5) says “tensor overrides to CPU are used with mmap enabled”. The [loader emits this warning once on a matching CPU override](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/src/llama-model-loader.cpp#L1390-L1433). It logs individual buffer choices at debug level and can fall back to another buffer. Both runs used [verbosity 3](logs/llama_help.txt#L226-L236).

Neither [A](logs/llama_server_A.log) nor [B](logs/llama_server_B.log) lists final per-tensor buffers or a complete device allocation breakdown. Both disable a direct depthwise convolution optimization. That warning identifies no expert tensor. With automatic GPU layer selection, other placement changes remain possible. We cannot establish where all expert arithmetic ran or attribute the timing difference solely to expert transfers.

## Why the answers had different lengths

| Profile | Request | Output tokens | Finish | Prompt tok/s | Notebook decode tok/s | Wall s |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| A | Warmup | 256 | length | 140.23 | 104.78 | 2.975 |
| A | 1 | 256 | length | 494.45 | 106.75 | 2.584 |
| A | 2 | 256 | length | 471.15 | 106.39 | 2.567 |
| A | 3 | 256 | length | 474.83 | 106.74 | 2.558 |
| B | Warmup | 223 | stop | 84.45 | 66.74 | 4.221 |
| B | 1 | 223 | stop | 125.34 | 72.70 | 3.694 |
| B | 2 | 223 | stop | 129.15 | 72.27 | 3.663 |
| B | 3 | 223 | stop | 131.27 | 70.89 | 3.713 |

Each profile repeated its own [answer](transcripts/m2_transcripts.md) verbatim. The texts diverge in sentence one. A hit the 256-token cap mid-sentence after “a potential speed”. B finished all eight sentences in 223 tokens. Even with fewer tokens, B took longer. The unequal workloads limit wall-time comparisons. There are no logits or traces to determine why the text diverged. Both answers overstate the need to transfer expert weights back to the GPU. An implementation can also compute on the CPU.

The notebook divides all generated tokens by generation seconds. The [server counts one fewer decode step](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/tools/server/server-common.h#L494-L515) because the first token comes from the final prompt batch. Both formulas reproduce their respective rates across all eight requests.

## Evidence and limits

- **Plan and preparation.** ChatGPT published [PR #13](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/pull/13) at Russell’s request. Both notebooks record its merge SHA. CPU run `m2_20261222T193907Z_9a656e` passed offline checks and skipped GPU work. Both exports have nine executed code cells without saved errors. Their sources differ only in the GPU switch.
- **Hardware and cost.** The [manifest](run_manifest.json) records 40,960 MiB total VRAM, driver 580.82.07, 81.546 GiB available host RAM and 252.95 GB free local disk. The notebook reports 12 CPUs, 9.59 CU/hour and a 60-minute limit. The rate is a configured value. No billing record was supplied. Budget checks occur between steps and cannot interrupt a long build.
- **Pins.** [CUDA 13.0.88 build](logs/llama_build.log), [llama.cpp 1.2.0-dev build 13368](logs/llama_version.txt), [CUDA0](logs/llama_devices.txt). The commit, model revision and [three recorded shard hashes](logs/model_shards_sha256.txt) match the [M1 manifest](../m1_20261222T062337Z/run_manifest.json). Colab verified 32,897,838,496 bytes locally. Codex did not download weights or rerun inference.
- **Controls.** Both used one 4,096-token slot, mmap, lazy auto, six threads for both generation and batches, reasoning off, zero MoE cache and prompt caching disabled. The planned prompt had 74 tokens in every call, with seed 42, temperature 0 and zero cached tokens reported. Host Cached was already 66.399 GiB before A. The fixed order and OS cache may affect timings.
- **Lifecycle.** The runner required HTTP 200 from `/health` before requests. Both servers listened on `127.0.0.1:8081`, returned four HTTP 200 completions and exited with code 0. Post-stop GPU use read 0 MiB for each. The notebook records a clean Drive flush. Russell confirmed he ended the paid runtime.
- **Export gaps.** We received two notebooks and 13 files. The A100 header still describes CPU preparation. Both notebooks carry the same earlier 19:17:53 UTC cell metadata and static Python 3.11.2 label. We used the printed run IDs, live Python 3.13.18 output and timestamped records. The JSONL retains content, usage, finish reasons and timings, without complete HTTP envelopes. No separate health response body or local time zone was saved.

## Verify without Colab

From the repository root run `python3 results/m2_20261222T194723Z_731d00/verify.py`. The [offline checker](verify.py) uses the Python standard library to check the [12 original digests](checksums.txt), request sequence, rates, sampling cadence and summary. The checksum list itself is the thirteenth original file. This review, chart, checker and Git attributes were added separately.
