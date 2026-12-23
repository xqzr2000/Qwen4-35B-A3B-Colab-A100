# M4 · Evidence synthesis and reproducibility plan (CPU only)

**Status: planned, not executed.** Russell and ChatGPT agreed to finish the architecture-focused study by synthesizing **existing** M0–M3 and bonus A100-80GB evidence before considering any new tests. **No GPU allocation, model download, extra inference, or new paid Colab run is approved by this plan.**

[Who We Are](../agent-handoff/README.md#who-we-are) · [Current handoff](../agent-handoff/HANDOFF.md) · [Results index](../results/README.md) · [Illustrated learning journey](../notebooks/README.md) · [Project plan](PROJECT_PLAN.md)

## 1 · Research question and stopping rule

**Question:** What do our existing architecture exercises and A100 records actually teach about Qwen4's sparse MoE, expert placement, context caches, lazy reads, and quantization—and which conclusions cannot be established from these runs?

**Prediction:** We can tell a useful, evidence-backed story with no additional GPU time: active expert computation differs from stored model size; a requested CPU expert-layer policy changes sampled memory and speed but does not trace tensor residence; reserving more context differs from processing a longer prompt; and the bonus explorations establish *feasibility of tested configurations*, not full-window behavior or quality equivalence.

**Stop:** If a claim needs a new live measurement, label it **unresolved**. Do not start an A100 or switch on any paid stage. Escalate missing or contradictory evidence to Russell; do not edit historical raw artifacts to make checks pass.

## 2 · Frozen evidence and attribution

| Record | What we can say | What we cannot claim |
| --- | --- | --- |
| [M0 CPU architecture](../notebooks/02_Qwen4_Architecture_Walkthrough_CPU.ipynb) | Top-k toy routing and model-architecture worksheets; shape assertions were tested on CPU. | Runtime routing or per-expert Qwen4 traces. |
| [M1 A100-40GB](../results/m1_20261222T062337Z/README.md) | Local Q4_K_M completion, health response and clean exit; 20,726 MiB highest sampled device use. | Repeated throughput or true continuous peak. |
| [M2 A100-40GB](../results/m2_20261222T194723Z_731d00/README.md) | CPU request for eight expert layers coincided with 3,354 MiB less highest sampled VRAM, 106.74 to 72.27 median notebook decode tokens/s, and higher generation-phase server RSS. | Exact tensor placement, cause of slowdown, or wall-latency parity (outputs differed). |
| [M3 A100-80GB](../results/m3_20261223T024704Z_cf433b/README.md) | 4K to 8K: +80 MiB main KV, +20 MiB key-only and +100 MiB ready VRAM with the same 299-token input. Prefill 218.498 vs 219.445 ms. At 8K, 4,739 tokens took 1,436.805 ms median prefill. | Passing the planned 4,800-token floor: the long prompt missed it by 61 tokens. No time-to-first-token measurement. |
| [Separate bonus A100-80GB](../results/bonus_a100_80gb_20261223T031653Z/README.md) | Configured windows through 128K served short inputs; lazy-read log lines appeared for auto/on; Q8_0 loaded and answered two questions, using 15,344 MiB more highest sampled VRAM than Q4_K_M in its comparison. | Processing 128K input (longest was 1,841 tokens), isolated lazy-mode speed gain (68/72 tokens reused), or statistically supported Q8_0 quality parity. |

**Hardware boundary:** M1/M2 used one A100-40GB allocation for each run; M3 and the bonus used an A100-80GB. Do not merge their readings into a single controlled hardware scaling series. **Attribution:** Russell and the Colab agent operated the GPU runs; Codex independently inspected saved evidence offline. M4's CPU verification must be credited to its actual operator and runtime, not retroactively called a fresh A100 replication.

## 3 · Colab agent deliverable

Create and **execute** one new notebook named `notebooks/06_Qwen4_M4_Synthesis_CPU.ipynb`. It is a **CPU-only learning and verification notebook**, not an M4 GPU benchmark. Do not modify or re-execute notebooks 00–05, the bonus explorer, or any files under `results/<run-id>/`. The attached executed notebook is the only artifact Russell needs to pass to Codex under the existing workflow.

Use markdown narrative and small, clearly labeled tables/figures to make the outcome understandable without the model weights or a GPU.

### Required notebook sections

1. **Identity and scope.** Title, objective, Russell's approved M4 plan, merged plan SHA (read from the checked-out `main`), actual operator and UTC execution date; Python/environment versions. Print or assert that the workflow is offline/CPU. No GPU runtime or model download.
2. **Read existing evidence.** Resolve the repository root, list the required reports/archived files and identify which inputs are original, derived, and review-authored. Use only repository-local files.
3. **Verify archives independently.** Run the M1 SHA-256 check from the M1 folder and the three standard-library verifiers. Preserve each command's exact stdout/stderr, exit code and result. **Do not substitute a fabricated pass if any tool is unavailable.**
4. **Reconstruct the claims.** From archived manifests/transcripts/telemetry/summary data—not from hardcoded result tables alone—reproduce the selected M1–M3 and bonus comparisons with units, source paths and consistent denominators. Separate measured values from calculations/estimates. Any unreproducible figure is visibly marked as reported-but-not-recomputed.
5. **Synthesis with visuals.** Provide a short comparison table for *prediction → observation → confidence/limit* across M0–M3. Add at most three legible static plots or reusable figures, with labeled axes/units and accessible captions. Existing SVGs are illustrations, not measured traces, unless explicitly labeled measured.
6. **Engineering considerations.** Explain (a) local VM disk for model weights versus Drive for smaller durable outputs; (b) pinning revisions, checksums, loopback API and cleanup; (c) quantization, mapped/lazy weights, OS page cache, process RSS, device VRAM and runtime KV/recurrent allocations; and (d) differences among warmup, prefill and decode.
7. **Limits and unanswered questions.** Document M2's unknown final tensor placement, M3's 61-token protocol miss and request-boundary sampling, and bonus's four-slot policy, short actual prompts, cached repeats and tiny model-quality sample.
8. **Conclusion and handoff.** Explain what we now understand, what we would test only with a new approved plan, and what the portfolio reader should inspect next. End with links to the results index and educational walkthrough. Credit the human/AI contributions transparently.

### Exact offline verification commands

Run from a *full repository checkout*, not by fetching individual files into arbitrary working directories:

```bash
(cd results/m1_20261222T062337Z && sha256sum -c SHA256SUMS)
python3 results/m2_20261222T194723Z_731d00/verify.py
python3 results/m3_20261223T024704Z_cf433b/verify.py
python3 results/bonus_a100_80gb_20261223T031653Z/verify.py
```

M1's six digests include the original A100 notebook via a relative path. M2, M3 and bonus validate **12**, **37**, and **64** original-file digests respectively (plus consistency checks). If the checkout, `sha256sum`, optional plotting dependencies, or compute environment are unavailable, record the exact limitation and continue with checks that can be completed. A fresh CPU environment is **not** a fresh GPU reproducibility claim.

## 4 · Measurement and writing rules

- **Source before headline.** Every reported number should link a local source file and provide units; distinguish original log versus reviewer calculation.
- **Two decode denominators.** M2's notebook uses generated output tokens divided by generation time; the server uses one fewer timed decode step. M3 likewise generated 128 outputs but timed 127 steps. Do not quietly mix tokens/s and steps/s.
- **Memory scope.** Call device readings `highest sampled GPU memory`, not true peak, and keep `RSS`, OS page cache and `MemAvailable` distinct. Avoid additive memory accounting of overlapping resident pages.
- **Causality.** M2's exact tensor layout was not observed. M3 changed the prompt content as well as input length for B/C; long prompt was 4,739 rather than 4,800–5,500. Bonus repeated 68/72 prompt tokens and had four auto-selected slots.
- **Voice.** Use *we* for collaborative project work, neutral prose for model facts, and Russell's *I* only for reflections he explicitly supplies or adopts. Do not invent an emotional learning account or credit Codex with a GPU rerun.

## 5 · Review, release and acceptance criteria

| Gate | Owner and evidence | Status in this plan |
| --- | --- | --- |
| **Plan** | Russell reviews/merges this M4 plan PR before Colab starts. Record merged `main` SHA. | Pending Russell merge |
| **Execution** | Russell and the Colab agent execute notebook 06 in **CPU-only mode** and return the one executed `.ipynb`. | Not started |
| **Independent review** | Codex reviews notebook against plan/recorded SHA, checks numerical reproduction and source links, preserves outputs, and opens a **separate results PR**. | Not started |
| **Publication** | Russell reviews the results PR. Then update the final synthesis document, status tables, learning log, handoff, and consider a release tag **only if review passes**. | Not complete |

**Pass for M4** requires a readable CPU-only notebook; verifiable evidence provenance (or explicit failed checks); an accurate synthesis with correct units, controls, caveats and attribution; documented independent review; and Russell's acceptance. **Do not mark M4 completed or tag a release just because this plan merged.**

## 6 · Future research parking lot (not M4 tasks)

- Per-tensor buffer/device tracing to resolve M2 expert placement.
- True near-context-limit tests, correctness checks and stronger time/memory sampling.
- Representative quality evaluations to compare quantization.
- Optional MTP speculative decoding only under a separately reviewed proposal.

These are learning opportunities, not blockers for an honest M4 synthesis and not authorizations to spend.
