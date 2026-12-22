# M1 · First Qwen4 completion with llama.cpp on a Colab A100

**Passed on December 22, 2026 (UTC).** Russell ran the test with the Colab agent. A CUDA build of `llama.cpp` loaded the three Q4_K_M shards, answered the planned question over localhost and exited cleanly. Russell accepted the combined notebook and supporting files for M1. Codex reviewed those records and tested the [revised notebook](../../notebooks/03_Qwen4_A100_Inference.ipynb) on CPU only.

[Merged plan](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/blob/f3a8143503ac106df00d480e97e779b86b24672b/agent-handoff/HANDOFF.md) · [Who We Are](../../agent-handoff/README.md#who-we-are) · [Learning log](../../docs/LEARNING_PROGRESS.md)

## What the model said

**Planned prompt**

> Why does a sparse mixture-of-experts model still need to store experts that are inactive for a particular token? Answer in two sentences.

**Final assistant message** from the [saved API response](m1_transcripts.jsonl)

> A sparse MoE model must store all experts in memory because any expert could be selected for any token during inference, so the full parameter set must be loaded even though only a subset is activated per token. This means the model's memory footprint scales with total parameters rather than active parameters, which is why techniques like expert offloading or model parallelism are often needed to distribute the storage burden across devices.

**Interpretation.** The answer identifies the central point from [M0](../../docs/ARCHITECTURE_STUDY.md). A later token may need a different expert. The phrase “the full parameter set must be loaded” goes too far. Weights must be accessible, and a runtime can place them on different devices or read mapped pages on demand. This test establishes that the API generated an intelligible answer. It leaves actual expert placement and PLE reads unresolved.

## What ran

| Item | Recorded value |
| --- | --- |
| Run and plan | `m1_20261222T062337Z` · [PR #7](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/pull/7) · `f3a8143503ac106df00d480e97e779b86b24672b` |
| Allocation | NVIDIA A100-SXM4-40GB, 40,960 MiB total, 40,437 MiB free at preflight. Host RAM 83.47 GiB. Free disk 252.94 GB. |
| Software | Driver 580.82.07, CUDA 13.0 as reported by PyTorch and `nvidia-smi`, Python 3.13.18, PyTorch 2.14.1+cu130 |
| Engine | [llama.cpp v1.2.0](https://github.com/ggml-org/llama.cpp/tree/7b923e60af99239b876f33c192b736623ab573cf) · `7b923e60af99239b876f33c192b736623ab573cf` · response fingerprint `b13368-7b923e60a` |
| Weights | [ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/3491e7cd686ae33d406931faf76db98fc6cb9c06) · `3491e7cd686ae33d406931faf76db98fc6cb9c06` · Q4_K_M · 32,897,838,496 bytes (30.64 GiB) |
| Request | `POST /v1/chat/completions`, one user message, seed 42, temperature 0, 128-token cap, no streaming, reasoning off |
| Colab rate | Russell confirmed 9.59 CU/hour. The rate alone does not establish total spend. |

The CUDA build command and successful launch were recorded in the [original export](../../notebooks/03_Qwen4_A100_Inference_tested.ipynb). The lines below use shell continuations for readability.

```bash
cmake /content/llama.cpp -B /content/llama.cpp/build -DBUILD_SHARED_LIBS=OFF -DGGML_CUDA=ON
cmake --build /content/llama.cpp/build --config Release -j $(nproc) --target llama-server llama-cli

/content/llama.cpp/build/bin/llama-server \
  --model /content/models/qwen4-35b-a3b-q4_k_m/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
  --host 127.0.0.1 --port 8081 --ctx-size 4096 --parallel 1 \
  --load-mode mmap --lazy-mode auto --n-gpu-layers auto --reasoning off
```

## One request, from load to shutdown

The [server log](llama_server.log) marks the model loaded at 8.05 s. The polling client first observed `/health` HTTP 200 at 9.01 s. The chat request returned HTTP 200 in 1.32 s with a nonempty `message.content` and `finish_reason=stop`. The server recorded 50 prompt tokens in 520.55 ms and 81 generated tokens in 796.87 ms. The API reports 131 total tokens and zero cached prompt tokens. These are observations from a single smoke test with no warmup or repeated trials.

| Phase (UTC) | Device VRAM used (MiB) | Server RSS (MiB) | Host RAM available (GiB) | Disk free (GB) |
| --- | ---: | ---: | ---: | ---: |
| 06:24:01 preflight | 6 | — | 81.15 | 252.94 |
| 06:53:59 before successful launch | 6 | — | 79.85 | 218.76 |
| 06:54:08 after readiness | 20,696 | 1,131.79 | 79.33 | 218.76 |
| 06:54:10 after completion | 20,726 | 1,622.67 | 78.98 | 218.76 |
| 06:54:23 after shutdown | 6 | — | 79.84 | 218.76 |

The [eight samples](telemetry.csv) include the dry check, download and two launch attempts. VRAM rose by **20,690 MiB** between the last pre-launch sample and readiness. The highest sample was **20,726 MiB**. These are device-wide snapshots. A continuous peak and the split across tensors, caches and scratch space remain unknown.

The recorder divides Linux KiB values by powers of 1024. Despite their CSV suffixes, host RAM and `Cached` are in GiB and RSS is in MiB. Disk figures use decimal GB. System-wide `Cached` can overlap process RSS and cannot isolate PLE traffic.

The server warned that the direct depthwise convolution optimization was disabled. This does not identify MoE expert placement. The chat template supports reasoning preservation by default. The test used `--reasoning off`. The loopback server also warned about permissive CORS and no API key. Keep it isolated with no public tunnel.

PID 14984 exited with code 0. The notebook records a successful Drive flush and unmount. Automatic runtime unassignment was off. Russell confirmed he stopped the A100 manually.

## Review of the original evidence

- **Port change.** The first bind to 8080 failed. The exported Markdown retains the error. The successful command and listening log both show 8081. The [manifest](run_manifest.json) and [transcript settings](m1_transcripts.jsonl) retained the earlier 8080 configuration. Their original bytes are preserved.
- **Execution order.** The configuration cell ran again after preflight. The opening and closing Markdown still describe a pending GPU run. The first saved dry-run sample already shows the A100, so this export cannot establish when separate CPU preparation happened. The preflight CU field is null. The top-level manifest and Russell’s confirmation supply the rate.
- **Version and file checks.** The [help capture](llama_help.txt) lists the launch flags but has a blank version section. The original helper kept only stdout on success, while the [pinned version printer](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/common/build-info.h) defaults to stderr. Codex checked the release tag against the notebook’s verified checkout and the API fingerprint. All three filenames, byte sizes and SHA-256 values match the upstream snapshot metadata. The notebook reports hashing the actual shards successfully. Codex did not download or rehash the weights.
- **Packaging.** The plan requested one self-contained notebook. Some evidence was saved to Drive. Russell accepted the six files below together. The original build log and separate shard checksum file appear in the notebook inventory but were not supplied for this review.

## Inspect or repeat

[Original export](../../notebooks/03_Qwen4_A100_Inference_tested.ipynb) · [Manifest](run_manifest.json) · [Full transcript](m1_transcripts.jsonl) · [Server log](llama_server.log) · [CLI help](llama_help.txt) · [Telemetry](telemetry.csv)

**View the saved outputs only.** The `_tested.ipynb` export enables GPU work and reuses the original run ID. For a fresh CPU check or approved repeat, use the [CPU-default edition](../../notebooks/03_Qwen4_A100_Inference.ipynb).

From this directory in a full checkout, run `sha256sum -c SHA256SUMS` to verify the [checksums](SHA256SUMS) for the notebook in `notebooks/` and the five supporting files here.
