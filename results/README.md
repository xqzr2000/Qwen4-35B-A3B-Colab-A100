# Experiment results

**What we measured, what we learned, and what the evidence cannot yet tell us.**

This directory is the evidence index for our Qwen4-35B-A3B architecture and inference study on Google Colab A100 GPUs. We are learning how a sparse Mixture-of-Experts (MoE) model uses memory and compute—not trying to set a general-purpose inference benchmark.

**Start here:** [Project overview](../README.md) · [Illustrated learning walkthrough](../notebooks/README.md) · [Experiment protocol](../docs/EXPERIMENTS.md) · [Current handoff](../agent-handoff/HANDOFF.md) · [Who We Are](../agent-handoff/README.md#who-we-are)

## Results at a glance

| Study | What we asked | What we observed | What it does **not** establish |
| --- | --- | --- | --- |
| [M0 · Architecture on CPU](../notebooks/02_Qwen4_Architecture_Walkthrough_CPU.ipynb) | How can a model store many expert weights but compute only a routed subset per token? | Toy routing and architecture worksheets completed. | A CPU toy is not a Qwen4 hardware trace. |
| [M1 · A100 inference](m1_20261222T062337Z/README.md) | Can pinned CUDA `llama.cpp` serve Q4_K_M on an A100-40GB? | Health check, one chat completion and clean shutdown passed; highest sampled device memory was **20,726 MiB**. | One request is a smoke test, not a throughput benchmark or a tensor-residency map. |
| [M2 · CPU expert request](m2_20261222T194723Z_731d00/README.md) | What changes between `--n-cpu-moe 0` and `8`? | The eight-layer request used **3,354 MiB less highest sampled VRAM**, while median notebook decode fell from **106.74 to 72.27 tokens/s**. | Final tensor placement and the cause of every timing difference remain unverified. |
| [M3 · Context and input length](m3_20261223T024704Z_cf433b/README.md) | Is reserving more context the same as processing more prompt tokens? | With the **same 299-token input**, 4K to 8K increased ready VRAM **100 MiB**, with median prefill **218.5 vs 219.4 ms**. On 8K, **4,739 input tokens** took **1,436.8 ms** median prefill. | The long input was **61 tokens short** of the frozen protocol's 4,800-token minimum. These are not full-window tests. |
| **[M4 · CPU synthesis](../docs/M4_SYNTHESIS.md)** | Can we reconstruct the findings offline? | [119 digests verified and corrected notebook executed](m4_review/README.md); accepted. | No new inference or weight verification. |

## Phase 2 · New M5–M7 investigation (December 29, 2026)

**[Read the complete evidence review](phase2_m5_m7/README.md)** · [CPU notebook 07](../notebooks/07_Qwen4_M5_M6_CPU_Analysis.ipynb) · [A100 notebook 08](../notebooks/08_Qwen4_M7_A100_Arms1_2.ipynb) · [L4 notebook 09](../notebooks/09_Qwen4_M7_L4_Arms3_4_v2.ipynb)

- **M5:** GGUF header-only geometry and pinned `llama.cpp` source confirmed **432 MiB of routed expert tensors per layer** and **3,456 MiB across eight layers**; this is source-derived rather than a runtime-memory sample.
- **M6:** Reanalysis separated M2's A100-40GB/74-token tests from M3's A100-80GB/299-token test. M2 offloading hit prefill **3.68×** versus decode **1.48×**.
- **M7:** All four A100-40GB/L4 configurations served cleanly. Verbose logs verify 24 **unique** host override tensors for each `N=8` arm. Sampled VRAM savings were ~3.35 GiB on both GPUs, with substantial prefill and smaller decode speed penalties. L4 all-GPU serving **worked**. The full table, predictions and warm-cache caveats appear in the evidence review.
- **Integrity:** all **25 of 25** SHA-256 records in the three user-supplied ZIP archives independently matched. This is an archive review, **not** a fresh GPU inference rerun. The executed run bundles remain in linked Google Drive folders; the three notebooks are preserved here.
- **Gate disclosure:** the proposal and proposed CPU→GPU review/approval gate were not merged on `main` before the already-completed sessions. We document the historical run without inventing prior authorization.

M7 improves placement evidence, but it does **not** rewrite M2 history: M2's non-verbose logs still lack a direct tensor assignment trace. [Offline archive verifier](phase2_m5_m7/verify_archives.py).

M1 and M2 ran on an **A100-SXM4-40GB**; M3 used an **A100-SXM4-80GB**. Compare conditions **within** their documented runs, not as if all three shared identical hardware or experimental controls.

## Additional A100-80GB exploration — not part of M3

Russell received an uncommon high-memory Colab allocation and approved a separate bonus exploration. The Colab agent, powered by Gemini, designed and ran it. Codex reviewed the archived evidence offline. Its scope and controls differed from the planned M3 matrix.

[Read the bonus report](bonus_a100_80gb_20261223T031653Z/README.md) · [Raw evidence and offline verifier](bonus_a100_80gb_20261223T031653Z/)

| Exploratory question | Observation | Important limit |
| --- | --- | --- |
| Can the server **configure** 16K, 32K, 64K and 128K windows? | All four configurations served requests. At 128K, the highest sampled device reading was **24,384 MiB**. | Largest actual input: **1,841 tokens**, just **1.4%** of 128K. The server also selected **four slots**, unlike M3's single-slot design. |
| What changes with `--lazy-read` off, auto and on? | The logs show lazy reads for the PLE table with auto/on; one-off timing results were recorded. | Repeated requests reused **68 of 72** prompt tokens. Fixed test order and uncertain OS cache warmth prevent a clean timing conclusion. |
| Can **Q8_0** weights load and answer two questions? | Yes. Highest sampled GPU memory was **36,264 MiB**, versus **20,920 MiB** for Q4_K_M in that comparison: **15,344 MiB more**. | Two short answers are **not** a model-quality evaluation or a general speed comparison. |

The recorded explorer duration was **9.76 minutes** with **2.132 estimated Colab compute units** at the reported rate; this is not a billing statement. No further GPU test is authorized by this archive.

## Post-release analysis

[**Where do the 33 GB go?**](memory_breakdown/README.md) uses the archived logs to split the Q4_K_M file into experts (55%), the PLE table (35%) and everything else (10%), and shows which parts were on the GPU. It was added after v1.0.0 and is not part of the accepted M4 synthesis.

## How to interpret the numbers

These distinctions matter more than any single result:

1. **Configured context is not used context.** A server accepting `--ctx-size 131072` is different from demonstrating 131,072-token processing, retrieval quality or memory at the context limit.
2. **Requested placement is not measured placement.** M2 changed the CPU expert-layer flag; the standard logs did not enumerate final per-tensor buffers. The observed VRAM and decode changes are genuine configuration-level measurements.
3. **Sampled memory is not an absolute peak.** Device figures come from the archived sampling points. Short allocation spikes between samples may be missing. Server RSS, page cache and GPU memory are not interchangeable.
4. **Prefill and decoding are different workloads.** Prefill processes input tokens; decoding generates output. M3's longer prompt had higher measured prefill **tokens/s** but also took much longer in absolute prefill **milliseconds**.
5. **A deviation belongs in the result.** M3's 4,739-token prompt fell below its planned 4,800–5,500 range. The notebook warned but continued. We disclose this instead of silently redefining the target.

For conceptual illustrations, see the [MoE placement animation](../notebooks/assets/expert-placement.svg), [M2 memory trace](m2_20261222T194723Z_731d00/rss.svg), and [M3 measured context illustration](../notebooks/assets/m3-measured.svg). The placement animation shows the **requested** configurations, not an observed device map.

## How the evidence is organized

Each experiment gets its **own immutable run folder**, including a repeat of a prior milestone. Read its `README.md` first, then inspect the saved manifest, responses, logs, telemetry and integrity checks linked there. The runnable or executed notebook is linked separately; the Colab A100 exports may enable paid work, so **view their saved outputs rather than running them without a new approved plan**.

| Evidence | Why it matters |
| --- | --- |
| [Plans and protocol](../docs/EXPERIMENTS.md) | Questions, predictions, controls, measurement definitions and stop conditions; see the milestone-specific frozen plans for M2 and M3. |
| [Saved notebooks](../notebooks/README.md) | Colab records from Russell and the Colab agent, powered by Gemini, alongside separately identified CPU reviews. |
| Run manifests and raw logs | Hardware, model/build versions, server flags, timing fields and source observations. |
| `SHA256SUMS` or `checksums.txt` | The archived file-integrity records; model weights are not stored here. |
| Run-local `verify.py` | Codex's independent **offline** consistency checks. These do not constitute a fresh GPU inference rerun. |
| [Learning log](../docs/LEARNING_PROGRESS.md) | Why we changed the experiment and what we learned along the way. |

To check an archive locally from the repository root:

```bash
(cd results/m1_20261222T062337Z && sha256sum -c SHA256SUMS)
python3 results/m2_20261222T194723Z_731d00/verify.py
python3 results/m3_20261223T024704Z_cf433b/verify.py
python3 results/bonus_a100_80gb_20261223T031653Z/verify.py
```

The M1, M2, M3 and bonus checks cover **6**, **12**, **37** and **64** original file digests, in addition to their documented consistency checks. See each run README for the exact coverage and limitations.

### Reading a run ID

For example, `m1_20261222T062337Z` means **Milestone 1, December 22, 2026 at 06:23:37 UTC**. `T` separates the date from time; `Z` means UTC. M2 and M3 append short random suffixes to avoid collisions. Folder timestamps mark the run start; individual events have their own timestamps. The [M1 telemetry](m1_20261222T062337Z/telemetry.csv), for example, records the completed request at 06:54:10 UTC.

## M4 — Completed CPU synthesis

Read [the findings](../docs/M4_SYNTHESIS.md), inspect the [corrected CPU notebook](../notebooks/06_Qwen4_M4_Synthesis_CPU.ipynb) or follow the [reproduction instructions](m4_review/README.md#repeat-the-review). The [review record](m4_review/README.md) distinguishes the original Colab output from the independent rerun. Russell accepted the study after the independent review and merged PR #23. No additional inference was performed.

The [original M1 A100 notebook](../notebooks/03_Qwen4_Inference_A100.ipynb) is preserved for its saved outputs, and the [notebook guide](../notebooks/README.md) explains the learning journey and engineering choices. This results directory is the evidence trail, not a substitute for either.
