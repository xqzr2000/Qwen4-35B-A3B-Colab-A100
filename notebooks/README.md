# Colab Notebooks — Qwen4-35B-A3B on A100

**Working demos, reproducible notebooks, and hands-on progress toward our Qwen4 architecture study.**

**M1 passed.** [Read the original A100 results](../results/m1_20261222T062337Z/README.md) or use [notebook 03 (CPU)](03_Qwen4_Inference_CPU.ipynb) for a CPU-only check of the setup. Notebook 02 explains the architecture. The first two notebooks cover Russell’s earlier Ollama chat demo.

[Who We Are](../agent-handoff/README.md#who-we-are)

## Notebook guide

| Notebook | Role | Validation status |
| --- | --- | --- |
| [00 · Original Ollama + Gradio run](00_Qwen4_Ollama_Gradio_Original.ipynb) | Preserved first seven-cell Colab notebook: hardware check, Ollama setup, model load, OpenAI-compatible chat interface and Gradio launch. Includes original execution outputs. | **Executed**; successful interactive chats reported by Russell, with transcripts reproduced below. |
| [01 · Cleaned reproducible edition](01_Qwen4_Ollama_Gradio_Reproducible.ipynb) | Better documentation, hardware/disk diagnostics, version checks, local inference smoke test, and public-link sharing **off by default**. | **Not yet rerun on A100**. Treat as an improved implementation to verify, not additional experimental evidence. |
| [02 · Architecture walkthrough](02_Qwen4_Architecture_Walkthrough_CPU.ipynb) | CPU-only top-2 router, expert and cache worksheets, hybrid attention and four residual streams. | Russell ran the original with the Colab agent. Codex reran the corrected edition on CPU. All five code cells passed. |
| [03 · Qwen4 inference (CPU)](03_Qwen4_Inference_CPU.ipynb) | Run CPU checks by default or prepare an A100 repeat. | Codex ran the CPU checks and tested simulated server responses. The revised GPU path is untested on hardware. |
| [03 · Qwen4 inference (A100)](03_Qwen4_Inference_A100.ipynb) | **View saved outputs only.** | Russell ran M1 with the Colab agent on an A100-40GB. See the [run report](../results/m1_20261222T062337Z/README.md) for the full evidence. |

## Inspect M1 or prepare a repeat

**Do not select Run all in the `_A100.ipynb` export.** It enables GPU work and reuses the original Drive folder. Its opening and closing notes still describe a pending GPU run, but the saved outputs show the completed test.

Use the [CPU-default edition](03_Qwen4_Inference_CPU.ipynb) for new runs. **Run all** starts with offline configuration checks. For an approved GPU repeat, inspect the A100 preflight before confirming the build and 32.90 GB download. Keep the API on loopback. Save the notebook with its outputs and release the paid runtime after saving the evidence.

## Run the architecture walkthrough

Open [notebook 02](02_Qwen4_Architecture_Walkthrough_CPU.ipynb) in Colab, choose **Runtime → Change runtime type → None** for the hardware accelerator, then **Runtime → Run all**. The notebook uses PyTorch, NumPy, pandas and Matplotlib. It needs no credentials, model files or GPU.

With the saved seed, `The` selects E1 and E6, while `cat` selects E5 and E7. Across all five inputs, the selection counts add up to ten. The router uses random vectors. The [architecture notes](../docs/ARCHITECTURE_STUDY.md) explain how its behavior relates to Qwen4.

## First working demo — December 20, 2026

This was a **self-hosted inference demonstration**, not a training run or a measurement of the model's MoE architecture.

```text
Colab A100-40GB
  ↓
Ollama + Qwen4-35B-A3B (qwen4:35b-a3b)
  ↓
Local OpenAI-compatible API (127.0.0.1:11434/v1)
  ↓
Gradio streaming ChatInterface
  ↓
Russell's interactive conversation
```

- **Hardware recorded in original notebook:** NVIDIA A100-SXM4-40GB; approximately 83 GiB total system RAM and 199 GB available disk at the preflight check.
- **What we observed:** the notebook captures environment/setup output and a successful Gradio launch, followed by tunnel shutdown; Russell confirmed he successfully chatted with the model.
- **Responsiveness:** Russell described it as **“great, fast and smooth.”** We did **not** log measured latency or tokens/second.
- **How the conversations were preserved:** Gradio messages were **not automatically embedded in the notebook**. The two examples below are transcribed from what Russell separately shared after the session. They are not reconstructed benchmark outputs.
- **Scope:** the application does not register tools or request live weather data. This does not establish whether the underlying Qwen4 model can perform tool calling in a suitable harness.
- **Sharing:** the original experiment used a temporary Gradio sharing URL, which was shut down. The revised notebook disables public sharing by default.

## Work progress demo: two real conversations

These are **the actual example prompts and responses Russell supplied**. We keep the pre-answer text separately from the final response because both were visible in his pasted conversation. We have not established whether the pre-answer passages came from a distinct reasoning API field, from response formatting, or from another UI path. We preserve the wording to document what the first interface displayed, not to claim validated internal model reasoning.

## Conversation 1 — Weather in London

**Russell's prompt:** `what's the weather like in London?`

**Pre-answer text shown in Russell's shared transcript:**

> The user is asking about the weather in London. I don't have access to real-time data, so I can't tell them the current weather. I should be clear about this and suggest where they could check. I should be concise per my instructions.
>
> I could also offer some general context about London weather, but I don't know the current date/season with confidence. Actually, I could ask or just note that London weather is famously variable.
>
> Keep it short and helpful.

**Final model answer, as supplied by Russell:**

> I don't have access to real-time data, so I can't tell you the current conditions. For up-to-date London weather, try:
>
> - **metoffice.gov.uk** — the UK's official forecast
> - **BBC Weather**
> - Your phone's weather app or a quick search
>
> Worth noting generally: London weather is famously changeable, so carrying an umbrella or light layer is rarely a mistake. Anything else I can help with?

**Interpretation:** This was an appropriate limitation statement, not a failed live-weather tool call. Our hosting notebook supplies **no external weather tool or tool-calling loop**, so it cannot fetch the actual forecast. We **have not tested whether Qwen4 itself can format or use tool calls** in a compatible harness.

## Conversation 2 — Charles Dickens

**Russell's prompt:** `who is Charles Dickens, what are his works?`

**Pre-answer text shown in Russell's shared transcript:**

> The user asks about Charles Dickens and his works. Provide a concise but informative answer.

**Final model answer, as supplied by Russell:**

> **Charles Dickens (1812–1870)** was an English novelist, arguably the most famous of the Victorian era. Born in Portsmouth, he had a harsh childhood — his father was imprisoned for debt, and at 12 he was forced to work in a blacking factory after his family's financial collapse. That experience of poverty and social injustice shaped his writing for life.
>
> He became enormously popular in his own lifetime, publishing many works as serialised monthly or weekly installments — a format that built huge anticipation for each new instalment. He also travelled widely, performed readings, and wrote journalism.
>
> **Major novels:**
>
> - *The Pickwick Papers* (1836) — his first novel, comic and breakout success
> - *Oliver Twist* (1837–39) — orphan boy in a workhouse and criminal underworld
> - *Nicholas Nickleby* (1838–39)
> - *The Old Curiosity Shop* (1840–41)
> - *A Christmas Carol* (1843) — the novella that revived the seasonal tradition of Scrooge's redemption
> - *Bleak House* (1852–53) — satire of the Court of Chancery
> - *Hard Times* (1854) — industrial Coketown, utilitarianism
> - *Little Dorrit* (1855–57)
> - *A Tale of Two Cities* (1859) — the French Revolution
> - *Great Expectations* (1860–61) — Pip's coming of age; often considered his finest achievement
> - *Our Mutual Friend* (1864–65) — his last completed novel
>
> **Other notable works:** *The Posthumous Papers of the Pickwick Club*, the autobiographical *David Copperfield* (1850), historical novels *Barnaby Rudge* and *A Child's History of England*, and the unfinished *Edwin Drood*. He also edited journals such as *Household Words*.
>
> **Themes:** social reform, debt and poverty, child suffering, hypocrisy in institutions, and vivid comic characterisation — he created hundreds of memorable figures, from Fagin and Uriah Heep to Wilkins Micawber.
>
> Happy to go deeper on any particular novel or on his social context.

**Interpretation:** This demonstrates useful general-knowledge generation through the deployed interface. We have not independently fact-checked every item in the model response; the transcript is evidence of interactive inference, **not a model-quality evaluation**.

## What this milestone does—and does not—demonstrate

**Completed:** A100 hosting setup, Ollama model inference, streaming chat via the OpenAI-compatible API and Gradio, and successful natural-language answers to two questions.

**Not established:** Measured throughput, peak GPU VRAM or CPU offloading, long-context scaling, quality benchmarks, native tool-calling capability, public production reliability, or an architectural ablation of Qwen4 MoE/hybrid attention. The Dickens example is recorded as model output; we did not independently verify every literary detail.

The [M1 smoke test](../results/m1_20261222T062337Z/README.md) used a separate engine and GGUF. Notebook 01 still needs a separate A100 retest.

For environment evidence, full limitations and provenance, see our [first A100 hosting milestone report](../docs/FIRST_HOSTING_MILESTONE.md). For the larger learning narrative, return to the [repository README](../README.md).
