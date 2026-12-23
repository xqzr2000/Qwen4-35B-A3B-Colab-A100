# Engineering notes

How we set up the runs, and why. For what Qwen4 is and what we measured, read the [walkthrough](../notebooks/README.md) first.

These notes were part of the walkthrough in [v1.0.0](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/blob/v1.0.0/notebooks/README.md). They moved here so that page can focus on the architecture.

[Who We Are](../agent-handoff/README.md#who-we-are)

## 1. Download model weights to the Colab VM, not the Google Drive mount

![Animated data flow from Hugging Face to Colab VM disk and A100, with small results persisted separately to Drive.](../notebooks/assets/colab-storage.svg)

[View editable SVG source](../notebooks/assets/colab-storage.svg)

**Our data path:**

```text
Hugging Face (pinned GGUF snapshot; 3 large shards)
    → Colab VM's temporary local filesystem
    → CUDA llama.cpp server / A100 inference
    → small logs, responses and telemetry
    → mounted Google Drive for persistence
    → selected evidence committed to this GitHub repository
```

A mounted Drive folder is convenient persistence, but it is not the same as the VM's local filesystem. Putting a ~33 GB, memory-mapped inference artifact on a mounted remote filesystem could add variable access overhead, especially when the runtime reads pages on demand. **We therefore downloaded the pinned Hugging Face shards directly onto Colab's ephemeral VM storage** and kept the active model in that local path.

This is an **engineering rationale, not a measured Drive-versus-local throughput comparison**. We did not benchmark both storage options and cannot claim a specific speedup. The tradeoff is that the downloaded weights are lost when the VM is recycled; a fresh runtime may require another download.

## 2. Persist the experiment's evidence to Drive, then publish a curated record

Colab's runtime can disappear while a research notebook is still useful weeks later. Logs, telemetry, request/response records and configuration manifests are much smaller than the model weights, so **durability outweighs their infrequent mounted-Drive writes**. The M1 export used Drive for some supporting evidence. The notebook alone was not sufficient for review, so I provided the remaining supporting files. Codex checked the combined set, and we kept the originals with checksums under [the M1 results folder](../results/m1_20261222T062337Z/).

The general rule is **large, frequently accessed model data stays local; comparatively small, valuable evidence is copied to persistent storage and verified before shutdown**. In M1, the original build log and separate shard-checksum file were not among the supplied review files. That gap remains documented; the report does not pretend the notebook was fully self-contained.

## 3. Start with Ollama for usability; use llama.cpp to study a controlled configuration

**Ollama + Gradio** let us check the whole experience quickly: installed model → localhost OpenAI-compatible API → streamed conversation. This was the right first demonstration. But it gave us little instrumentation for the architecture questions we wanted to ask.

For M1 we used a **pinned CUDA-enabled llama.cpp checkout** and a **pinned GGUF revision**. That gives us explicit launch settings—context length, one slot, mapped/lazy loading, GPU-layer policy, reasoning mode—and logs we can use as a repeatable baseline. It does **not** prove llama.cpp is generally faster or more accurate than Ollama.

The recorded launch used `--ctx-size 4096`, `--parallel 1`, `--n-gpu-layers auto`, `--load-mode mmap`, `--lazy-mode auto`, and `--reasoning off`. The engine revision was `7b923e60` and the GGUF snapshot `3491e7cd`; see the [full pinned commands](../results/m1_20261222T062337Z/README.md#what-ran).

## 4. Treat GPU time, network exposure and shutdown as engineering constraints

Before a paid session we check the **actual GPU model/VRAM, CPU RAM, disk space, environment and CU rate**, and prepare what we can on CPU first. We keep the experimental API on **127.0.0.1**, stop when a preflight fails rather than silently changing the model, and terminate the server and runtime when evidence is saved.

The *historical* Ollama demonstration opened a temporary Gradio sharing link, which was closed. The cleaned notebook disables public sharing by default. M1 used a loopback API; its permissive CORS/no-key warning is another reason not to expose it publicly. Neither notebook demonstrates a production-hardened service.

## 5. Debug using observed state, not just our intentions

M1's first server attempt failed to bind **port 8080**. We relaunched successfully on **8081**, but the manifest and request settings still contained stale 8080 values. Codex compared the **actual successful command, listening log and API response** with the planned configuration, documented the mismatch and preserved the original bytes. This is a more useful lesson than silently editing the history to make it look perfect.

We also distinguish an **original executed A100 notebook** from a **CPU-default revision** that only passed CPU and simulated-response tests. "Improved code" is not automatically a newly verified A100 result.

## 6. Name the memory you are measuring

"Memory" can mean five different things here. They overlap, so don't add them together.

![Model file size, host memory and GPU memory are measured in different places.](../notebooks/assets/memory-accounting.svg)

| Metric | What it measures | Caution |
| --- | --- | --- |
| GGUF file size | Model shard bytes stored on the VM disk | Not allocated GPU VRAM |
| Device VRAM | GPU-wide allocated/used memory at a sampled time | Includes caches and runtime overhead; not per-expert placement |
| Server RSS (`VmRSS`) | Resident physical pages mapped into the server process | Can include file-backed pages; not “CPU expert weights” alone |
| OS cache / host available memory | Broader VM page residency and available capacity | Overlaps with file-backed mappings; don't add blindly to RSS |
| KV and recurrent state | Model state associated with context processing | Only part of total allocations; depends on engine policy |

M2 shows why the moment matters too. Both profiles used the most server memory while *loading*, and there the GPU-first profile was higher. While *answering*, the order reversed. One "peak memory" number would have hidden that. [See the chart](../results/m2_20261222T194723Z_731d00/README.md#why-the-two-memory-readings-tell-different-stories).

## 7. State how a rate was counted

Our notebooks divide all generated tokens by the generation time. The server counts one step fewer, because the first token comes from reading the prompt. In M2 that is 106.74 and 72.27 tokens/s by our count, and 106.33 and 71.95 by the server's. Both are correct, as long as you don't mix them.

## Before repeating a GPU run

**Do not press Run all in an A100 notebook.** They have GPU work enabled, can start a 32.90 GB download, and don't release the runtime by themselves.

1. Write a plan and get it approved. See the [working agreement](../AGENTS.md).
2. Start from a CPU edition, such as [notebook 03](../notebooks/03_Qwen4_Inference_CPU.ipynb). Its default path runs offline checks only.
3. Check the GPU model, host memory, free disk and hourly rate of the session you were given. In M1 we recorded 40,960 MiB of GPU memory, 83.47 GiB of host memory, 252.94 GB of free disk and 9.59 compute units per hour. Colab doesn't promise you the same.
4. Use the [pinned build, model revision and commands](../results/m1_20261222T062337Z/README.md#what-ran).
5. Keep the server on `127.0.0.1`.
6. Save the notebook, logs and telemetry, check them, and then release the runtime.

To check our saved results without a GPU, follow the [offline review](../results/m4_review/README.md#repeat-the-review).
