# Current handoff · M2 planning

**December 22, 2026 (UTC) · M1 passed · M2 awaits a plan.** Russell and ChatGPT will discuss the next test in Hosting-Qwen. No M2 run is approved or underway.

[Who We Are](README.md#who-we-are) · [Agent instructions](../AGENTS.md) · [Planning prompt](../README.md#prompts-for-each-agent) · [Learning log](../docs/LEARNING_PROGRESS.md)

## What carries forward

Russell and the Colab agent ran [the M1 plan](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/blob/f3a8143503ac106df00d480e97e779b86b24672b/agent-handoff/HANDOFF.md) on an A100-40GB. The [run report](../results/m1_20261222T062337Z/README.md) records the health check, live generation and clean shutdown. The original export wrote some evidence to Drive. Russell accepted the combined files after Codex checked them.

- Start from `llama.cpp` v1.2.0 at `7b923e60af99239b876f33c192b736623ab573cf` and `ggml-org/Qwen4-35B-A3B-GGUF` Q4_K_M at `3491e7cd686ae33d406931faf76db98fc6cb9c06`.
- M1 used `--n-gpu-layers auto`, `--load-mode mmap`, `--lazy-mode auto`, reasoning off, one slot and 4,096 context tokens. The successful port was 8081. The original transcript settings and manifest kept 8080 after a bind failure.
- The largest VRAM sample was 20,726 MiB. M1 had one request and no controlled repeats. It supplies a working configuration. M2 needs a fresh baseline, actual placement evidence and comparable trials.
- [Notebook 03](../notebooks/03_Qwen4_A100_Inference.ipynb) is the CPU-default repeat edition. Codex checked the CPU path and simulated server responses. Only the [original export](../results/m1_20261222T062337Z/03_Qwen4_A100_Inference_tested.ipynb.json) records the live A100 execution.

## Questions for Hosting-Qwen

**How much VRAM would partial expert offloading save, and what would it cost in decode speed?** Use the [Study 1 protocol](../docs/EXPERIMENTS.md) to draft a plan.

1. Which single value of N should we choose for `--n-cpu-moe N`? The [pinned help](../results/m1_20261222T062337Z/llama_help.txt) describes the first N layers. Decide how to verify baseline and changed tensor placement from startup logs.
2. How will we hold the model, prompt, sampling, context and concurrency fixed while controlling prompt-cache reuse? Define one warmup and the measured repeats for each setting.
3. How will we sample device VRAM, process RSS, host memory and timing with explicit units? Define what to save for allocation failures, unsupported options or a slow run.

## Before another Colab session

Russell brings the agreed draft to Codex for a separate M2 plan PR. After Russell merges it, the Colab agent checks both guidance files at the same commit and prepares the notebook on CPU. Paid use requires Russell’s go-ahead. Keep the command, real port, build identity, raw responses, measurements and failures inside the executed notebook. Preserve notebooks 00–03 as prior work.
