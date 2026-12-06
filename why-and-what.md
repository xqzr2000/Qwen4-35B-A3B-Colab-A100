# Self-hosting Qwen4-35B-A3B on a Colab L4: why, and what it teaches

*Drafted Dec 6, 2026, from plan v2 (`qwen4_35b_a3b_on_colab_l4_deployment_github_plan_v2.md`). Repo: `qwen4-35b-colab-l4`. Follows [workflow/project-template.md](../workflow/project-template.md).*

## One-line pitch
I fit a ~56B-parameter multimodal MoE model, 36 GB on disk, onto a 24 GB GPU. I measured where each part of it has to live and what each placement costs in speed, and logged every failure along the way.

## Where it fits in the lineup

| Stage of an LLM's life | Project | What it taught |
|---|---|---|
| Pretraining | CS336 (23M, 124M) | Compute: tokens, FLOPs, loss curves |
| Fine-tuning | CS336 SST-5 | Adapting a model to a task, then evaluating it |
| Multimodal adaptation | SmolOCR | Turning an LLM into a VLM |
| Harness / agents | 11-768 A1 | Tools, loops, trajectories |
| Evaluation | 11-768 A2 | Measuring agents |
| RL post-training | 11-768 A3 | GRPO-style training on H100s |
| **Serving / inference** | **this repo** | **Running someone else's model as a service on hardware with tight limits** |

Every other project either **makes weights** or **calls a model through an API**. None of them answers this question: *you've been given a model and a GPU, so can you get it running, and how fast?* That is the step between training a model and building an agent on top of it.

## What this teaches that the other projects don't

1. **Memory is the constraint, not compute.** In training the budget is FLOPs (6ND). In serving, it's whether the bytes fit and how fast they move. Plan v2's five-part memory accounting (file size, RSS, VRAM, PLE page cache, KV cache) is new territory.
2. **Where each tensor lives.** Every tensor sits in VRAM, host RAM or on SSD, and placement decides speed. MoE is what makes offloading possible: each token touches only 8 routed experts plus 1 shared, out of 256, so experts kept on the CPU cost bandwidth but not correctness. The `--n-cpu-moe` sweep turns that into a measured curve.
3. **Quantization as a deployment trade-off.** All my training ran in bf16. Here, Q4_K_M with mixed precision is a decision with a size, speed and quality cost.
4. **Serving metrics, not training metrics.** TTFT, prefill vs. decode tok/s, a readiness gate (`/health` plus a real generation), streaming, an OpenAI-compatible API. These are what someone building an agent on top of the model actually cares about.
5. **Reading a 2026 architecture by serving it.** CS336 was a dense Llama. Qwen4 has hybrid attention (3 Gated DeltaNet linear-attention layers per sparse-attention layer, so only 10 of its 40 layers have a KV cache that grows with context), a 20B n-gram lookup table (called PLE by ggml-org and "engram" by Unsloth) that is read lazily from SSD, and a built-in MTP head for speculative decoding. Each one shows up as a number in the memory and speed results.
6. **Cost, self-host vs. API.** Compute units per hour → tokens per hour → cost per million tokens, compared against a hosted API price. Build-vs-buy is the kind of reasoning a data-science hire is expected to bring.

## The story for employers: treat the server like a lab instrument
This is the angle no other candidate has. Plan v2 already follows instrument method validation; it just doesn't say so:

| Analytical lab (GC-MS) | This repo |
|---|---|
| System suitability check | Stage 1 pre-flight: PASS / WARN / FAIL |
| Method development, one variable at a time | `--n-cpu-moe` sweep A–F at a fixed 4K context |
| Method validation | Verification gate: `/health` returns 200 **and** a live generation succeeds |
| Deviation report | `results/failures/<timestamp>.json` |
| Replicates after a conditioning run | 1 warmup + 3 repeats per prompt |

It is also **experiment design**, which is the center of the target role: *design experiments to diagnose a system, then give an actionable recommendation*. Here the system is a GPU, and the recommendation is the winning config.

## What it does NOT teach (keep it honest)
- **It is not production deployment.** It serves on `127.0.0.1` on a VM that disappears when the session ends, with no users, no uptime and no monitoring. Roadmap stage 3 (deploy, monitor, A/B test) is still needed. Call it "inference engineering" or "self-hosting", not "production".
- **It doesn't close the data gap.** No database, warehouse or business question. The roadmap's biggest gap is unchanged.

→ So it stays **small and time-boxed**, and it should ideally feed the flagship (see below).

## Fact check of plan v2 (Dec 6, 2026)
Confirmed: Qwen4-35B-A3B was released Dec 4, 2026, with llama.cpp support at launch. ggml-org Q4_K_M is 36.0 GB on disk and ~21.9 GB resident in lazy mode; total size is ~56B including the 20.5B PLE table. `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`, `--moe-cache-mib`, `--spec-type draft-mtp` and `--mmproj` all exist. Sources: Unsloth's Qwen4 guide and the HF launch coverage.

Changes to make:
- **Run A is right at the edge, not an obvious OOM.** About 21.9 GB of non-PLE weights against ~22.5 GB of usable VRAM, before KV cache and CUDA overhead. This makes a good **Predict** cell.
- **MTP depth: test 1, 2 and 3.** Unsloth found depth 2 best (about 1.3× faster); 3 and 4 were slower for them. HF reported +22% with 3 drafts on an M5 Mac. With CPU-offloaded experts the result may differ, which is exactly the finding worth reporting.
- **`--moe-cache-mib` deserves its own sweep.** Unsloth reports roughly 2× tok/s on 24 GB with it. Run it as sweep 2 on the winning `--n-cpu-moe` setting, so each sweep still changes only one variable.
- **Reasoning controls: check the API parameter on day one.** Qwen's levels are `xhigh` / `high` (default) / `low` / `off`, and llama.cpp has `--reasoning off`. The exact request field (`chat_template_kwargs` → `reasoning_effort` / `enable_thinking`) isn't confirmed yet.
- **The model is two days old.** Support landed on recent llama.cpp master. Pin a commit or tag from after that point, and check whether a prebuilt CUDA Linux binary exists for it. If none does, the source build is the main path, not the fallback. Expect flags to change over the coming weeks; that's why the pin matters.
- **Repo setup vs. template:** Colab needs pip, so `requirements.txt` is fine for the GPU notebook. Keep `pyproject.toml` + `uv` for the Codespace side, as in the template.

## Scope and time box
- **Must (P0/P1):** pre-flight, sweep A–F at 4K, top 2 at 8K, verification gate, failure logs, benchmark tier 1, quality tier 2 on the winning config only.
- **Optional (P2):** MTP (cheap: one flag, and interesting under offloading). Vision only if time is left.
- **Spending cap:** set N compute units before the first run, and record units per hour from Colab's own readout. That number feeds the cost comparison.
- **Stop rule (from the template):** if the build or serving still fails after one session, switch to the most recent pinned build Unsloth documents and move on.

## Two notebooks, not one
The template requires a companion notebook that runs **with no paid GPU**. So:
1. `notebooks/01_l4_deployment.ipynb`: needs an L4, does the real work (as in plan v2).
2. `notebooks/00_companion.ipynb`: loads `results/l4_sweep.json`, plots the trade-off, and holds the cells I fill in myself:
   - **Predict:** "Does Run A OOM? Where does decode tok/s start to drop as `--n-cpu-moe` increases?"
   - **Work it by hand:** weight memory ≈ params × bits-per-weight ÷ 8 (35B × ~4.85 bits ≈ 21 GB; compare with 21.9 GB measured). KV cache at 4K vs. 8K, from `config.json`, counting only the 10 sparse-attention layers.
   - **In my words:** why a 3B-active model can run with most of its experts in host RAM, and what it costs.

## Hook into the flagship
Use the winning config as the **open-model backend** for the data agent. Run a small Spider 2.0-Lite SQLite slice in the same Colab session against `localhost:8000` and compare it with an API model on accuracy, latency and cost. That turns this repo from a stand-alone demo into an input to the main project, and gives the flagship an open-vs-API comparison.

## Open decisions
- [ ] Order: before or after SmolOCR? Both are new, and CS336 plus the 11-768 notebooks are still unfinished.
- [ ] Time box (suggestion: 2 weeks) and compute-unit cap.
- [ ] Whether to add the flagship hook now or leave it for the flagship itself.
