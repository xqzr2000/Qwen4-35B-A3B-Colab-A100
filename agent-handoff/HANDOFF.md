# Current handoff — M1 Colab run plan

**M0 complete · M1 plan awaiting Russell's merge · M1 execution not started** · December 22, 2026 (UTC)

[Who We Are](README.md#who-we-are) · [Agent instructions](../AGENTS.md) · [Experiment protocol](../docs/EXPERIMENTS.md) · [Learning log](../docs/LEARNING_PROGRESS.md)

## Decision and handoff gate

Russell and ChatGPT selected **M1: reproducible Qwen4 inference via a pinned CUDA-enabled `llama.cpp` build on Colab A100** as the next task. The first successful **Ollama + Gradio** hosting session and the **M0 CPU teaching notebook** are separate completed milestones. Neither verified this engine, quantized model, or its memory placement.

**Before the Colab agent begins:** Russell reviews and merges the M1 planning PR. The Colab agent opens the latest `main`, verifies there is a merged M1 plan, and reads `AGENTS.md` and this file at the **same `main` commit SHA**. Record that SHA in the notebook. If the PR is still unmerged, the source files disagree, or a newer plan supersedes this one, stop and tell Russell. A pull request by itself is not approval to run.

The intended new artifact is **`notebooks/03_Qwen4_A100_Inference.ipynb`**. Preserve notebooks 00, 01 and 02 unchanged. Return **one executed notebook with saved outputs** to Russell; Codex will review the evidence and prepare the separate results PR.

## M1 research question, prediction and success criteria

**Question.** Can we reproducibly load the ggml-org Q4_K_M GGUF of Qwen4-35B-A3B through a specific, recorded CUDA `llama.cpp` build on whichever A100 Colab allocates, and obtain a real nonempty answer over a loopback-only API?

**Prediction.** With adequate disk, RAM and a compatible build, the localhost server should load the GGUF and return a short answer. The first run will also expose useful allocation and startup logs. A successful response **will not** by itself establish throughput, peak-memory causality, expert placement, PLE paging, or long-context behavior.

**M1 passes only when all are present in the executed notebook:**

1. Actual Colab GPU identity, total/free VRAM, CPU RAM, free disk, runtime/driver/CUDA information and available Colab CU rate or a clear "not available" note.
2. Exact `llama.cpp` git SHA, CUDA build command and binary/version; exact Hugging Face repository snapshot revision, Q4_K_M shard/file names and sizes, and verified startup flags.
3. Local server bound to `127.0.0.1`, with captured startup output, a successful `/health` readiness response **and** an independently saved, nonempty response from `/v1/chat/completions`.
4. The prompt, generation settings, response and relevant error/status information, initial and post-load GPU/host-memory observations, and clean shutdown status. Label measured values separately from estimates.

A health check by itself is **not** enough. If any gate fails, record **M1 incomplete**, the last successful step, error/logs and what would be necessary to retry. An honest failed attempt is an acceptable deliverable.

## Agreed controlled smoke test

- **Serving engine:** CUDA-enabled `llama.cpp`, with Qwen4 compatibility confirmed from the chosen binary's actual output. Pin and record the tested commit; **do not assume the newest build is compatible**.
- **Weights:** `ggml-org/Qwen4-35B-A3B-GGUF`, **Q4_K_M only**, pinned to one full Hugging Face snapshot revision. The Q4_K_M artifact may be sharded: discover all matching required files from that revision and check total disk demand before download. Do not silently change quantization or model repository.
- **Interface:** one local server, `127.0.0.1` and an explicitly selected port. Verify available launch options with the built binary's `--help`; do not copy stale flags from archived L4 plans. Never make a public tunnel or expose the API outside localhost.
- **Context and concurrency:** target **4096 context tokens**, one request at a time, no MTP/speculative decoding. Use only flags whose behavior is verified on the pinned binary. Record any necessary deviation.
- **Prompt (saved verbatim):** "Why does a sparse mixture-of-experts model still need to store experts that are inactive for a particular token? Answer in two sentences."
- **Completion rule:** save the entire JSON response with sensitive fields redacted. Check that the final assistant answer is nonempty and addresses the question intelligibly, rather than relying on HTTP 200, a reasoning-only field or server readiness. Use a short output cap, e.g. 128 tokens, and record actual settings. No quality or speed benchmark is claimed.

This is a **single configuration and short completion**, not M2's GPU-first versus partial CPU-expert-offload experiment or M3's 4K/8K/16K comparisons.

## Instructions for the Colab agent

**Stage A — prepare on free/CPU runtime before using A100**

1. Read the merged plan and standing instructions on `main`; write the merged commit SHA in the notebook's opening cell. Identify what is already documented in the project and preserve the previous notebooks.
2. Build a clearly numbered notebook with sections for goal/prediction; environment; disk/model plan; binary/source revision; server startup; health; completion; resource observations; cleanup; result/limitations. Ensure imports and API payload validation are ready without downloading 33+ GB or requiring a GPU.
3. Check upstream documentation for GGUF shard names, a compatible `llama.cpp` CUDA build and supported flags; do **not** claim the versions tested until actually run. Use the official [GGUF repository](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF), [Qwen4 llama.cpp guidance](https://huggingface.co/blog/qwen4) and [server documentation](https://github.com/ggml-org/llama.cpp/tree/master/tools/server). Plan one cache location and avoid accidental duplicate copies.

**Stage B — GPU preflight, only when Russell approves A100 use**

4. Obtain permission from Russell before switching to/using a paid GPU runtime. Inspect `nvidia-smi`, CPU RAM, free disk, CUDA compatibility and Colab CU rate **before** large downloads. Confirm allocated GPU is suitable, and explicitly account for model shards, cache/build space and runtime headroom. If an A100 is unavailable or space/resources are insufficient, **stop before downloading** and save the preflight evidence.
5. Build and verify the CUDA `llama.cpp` binary; record exact git SHA, compiler/CUDA settings and `--help` output for the flags actually used. Fail clearly if this build lacks Qwen4 support.
6. Download only the chosen Q4_K_M snapshot/shards to the checked location; record revision and file sizes. Prefer reusing a verified existing cache rather than fetching the model twice. Record any failed fetch and **do not silently retry expensive downloads**.
7. Launch a tracked localhost-only server process; capture stdout/stderr, flags and process ID. Poll readiness with a bounded timeout. Once ready, send the exact smoke-test prompt to the local chat-completions endpoint. Record status, answer, timing if available, and resource readings. Do not run benchmarks or offload experiments.
8. Terminate and reap the server and record shutdown status. If an error occurs, preserve diagnostic output and the last successful stage. Do not substitute the earlier Ollama stack to label M1 successful.

**Stage C — hand back to Russell and Codex**

9. Ensure the saved notebook contains the **actual** run date/time (UTC), Russell as operator where applicable, Colab agent's role, plan commit, source/model revisions, commands, output/error evidence, resource observations, and any deviations. Remove tokens, credentials, private paths and temporary links. Distinguish sampled memory readings from a true observed peak.
10. Return the **executed `03_Qwen4_A100_Inference.ipynb` only** to Russell for the results-review stage. Do not independently rewrite the historical notebooks or mark M1 complete in the README. Codex compares that notebook to the merged plan and opens a **results PR**, which Russell reviews.

## Stop conditions and scope boundaries

- **Do not spend without Russell's go-ahead.** CPU preparation can precede this; GPU allocation and paid runtime are a separate decision.
- Stop on missing merged plan, non-A100 allocation (unless Russell approves a revised plan), inadequate disk/RAM/VRAM, build incompatibility, bad model revision, repeated download failure, an unbounded server load, or unexplained OOM. Record observations instead of trying arbitrary flags/quantizations.
- Do not change model family, download multiple quantizations, start a public Gradio/share link, compare GPU/CPU expert offload, or proceed to longer contexts without a new approved scope.
- Keep the notebook reproducible but distinguish **planned code**, **executed code**, **Russell's observations**, and **independent agent checks**.

## Evidence and background

| Prior work | What it established | What it did not establish |
| --- | --- | --- |
| [First Ollama + Gradio hosting milestone](../docs/FIRST_HOSTING_MILESTONE.md) · [PR #1](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/pull/1) · [PR #3](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/pull/3) | Russell had a successful interactive Qwen4 session on Colab A100-40GB with user-supplied transcripts. | Pinned `llama.cpp` setup, throughput or memory placement. Notebook 01 remains untested. |
| [M0 CPU walkthrough](../notebooks/02_Qwen4_Architecture_Walkthrough_CPU.ipynb) · [PR #4](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/pull/4) | Toy MoE routing, calculated cache dimensions, corrected PLE layer diagram; Codex independently reran revised CPU notebook. | Actual Qwen4 weights, live inference, A100 measurements. |
| [Project plan](../docs/PROJECT_PLAN.md) · [Experimental protocol](../docs/EXPERIMENTS.md) | M1–M4 gates and subsequent controlled studies. | Evidence that a planned GPU experiment has run. |

**Next owner:** Russell and the Colab agent, **after** the plan PR is merged and Russell authorizes A100 usage. **Next reviewer:** Codex, after Russell returns the executed notebook. Keep results and date-stamped interpretation in [the learning log](../docs/LEARNING_PROGRESS.md); update this single handoff in place in the results PR.
