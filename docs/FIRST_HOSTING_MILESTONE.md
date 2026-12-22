# First A100 hosting milestone — Ollama + Gradio

**Date:** December 20, 2026  
**Status:** First successful interactive inference session, confirmed by Russell's firsthand report and the two transcripts he supplied. This is a qualitative hosting milestone, **not** an architecture benchmark or a separately reproduced run.

## Who We Are

We are Russell and the AI agents he works with. **Russell directs the learning and makes project decisions**: he sets the goals, asks and evaluates questions, chooses the experiments, and reviews the results. **AI agents assist with research, technical explanations, planning, coding, troubleshooting, and much of the writing.**

Our work develops through discussion and revision. We use **“we”** for shared planning, investigation, and project work, without implying that every contributor performed every action. When the distinction matters, we identify who ran an experiment, verified a result, made a decision, or drafted a particular artifact. We name individual AI agents when their contribution is relevant.

Personal experiences and reflections belong to Russell: we use **“I”** only for words he has provided or reviewed and adopted as his own. AI-drafted documentation and experimental claims should be transparent and supported by actual work, not presented as firsthand AI experience.

## Purpose and relationship to our plan

Our main project remains a source-guided investigation of Qwen4 sparse MoE routing, hybrid attention, PLE, residual streams and inference-memory behavior. Before those controlled studies, Russell ran a straightforward **Ollama + Gradio** hosting prototype on Colab A100. It demonstrated that we could interact with this larger model through a local OpenAI-compatible API and a browser UI. It does not replace the planned **llama.cpp GGUF offload/context experiments**.

## What we actually ran

The [original seven-cell notebook](../notebooks/00_Qwen4_Ollama_Gradio_Original.ipynb) includes a successful hardware inspection and Ollama installation output, code to start or reuse an Ollama server, a model-pull command, and a Gradio launch log with a temporary public URL followed by a keyboard interrupt and tunnel shutdown.

| Item | Evidence / recorded value |
| --- | --- |
| Colab GPU | **NVIDIA A100-SXM4-40GB**, 40,960 MiB reported total |
| Free GPU memory at hardware check | 17,374 MiB — **not peak runtime usage** |
| Host memory | 83 GiB total, approximately 79 GiB available at check |
| Available disk | 199 GB on the notebook's overlay filesystem at check |
| Serving stack | Ollama, model tag `qwen4:35b-a3b`; OpenAI Python SDK to `127.0.0.1:11434/v1` |
| Chat interface | Gradio ChatInterface with streamed responses and system prompt/temperature/output-token controls |
| Public link | A temporary `gradio.live` tunnel appeared in the notebook output, then closed; **not a permanent endpoint** |
| Live chat success | **Russell confirms two successful interactive prompts**, captured below from his follow-up account |
| Subjective speed | Russell described responses as **“great, fast and smooth”**; no measured tokens/sec or latency |
| Reproduction | Original code executed; **cleaned companion notebook has not yet been rerun** |

The notebook's model-pull cell output is truncated terminal control/progress text rather than a complete model-digest record; the chat's success comes from Russell's report and shared transcript, **not** from a saved completion output in the original notebook.

## Conversation 1 — Weather in London

**Russell's prompt:** `what's the weather like in London?`

**Visible pre-answer text from the shared transcript:**

> The user is asking about the weather in London. I don't have access to real-time data, so I can't tell them the current weather. I should be clear about this and suggest where they could check. I should be concise per my instructions.
>
> I could also offer some general context about London weather, but I don't know the current date/season with confidence. Actually, I could ask or just note that London weather is famously variable.
>
> Keep it short and helpful.

**Model's final answer, as supplied by Russell:**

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

**Visible pre-answer text from the shared transcript:**

> The user asks about Charles Dickens and his works. Provide a concise but informative answer.

**Model's final answer, as supplied by Russell:**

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

## What the transcripts and notebook do *not* prove

- No recorded token throughput, model load time, time to first token, peak VRAM, GPU-vs-CPU placement, or prompt processing figures.
- No controlled A100 vs. L4 or Ollama vs. llama.cpp comparison.
- No architecture-level evidence isolating MoE routing, Gated DeltaNet, sparse attention, PLE cache behavior or residual streams.
- No live-weather tool integration, autonomous tool calling, or production/public-serving reliability.
- The pre-answer passages in the shared transcript resemble reasoning/preface text; their appearance alone does **not** establish which API field or UI formatting path produced them. The cleaned notebook attempts to display answer content only.

## Artifacts and next steps

- [Original run notebook](../notebooks/00_Qwen4_Ollama_Gradio_Original.ipynb): preserved with outputs, including the **now-closed** temporary Gradio link.
- [Reproducible edition](../notebooks/01_Qwen4_Ollama_Gradio_Reproducible.ipynb): safer localhost defaults, resource/versions capture, completion smoke test and explicit sharing opt-in. **Not independently executed yet.**
- [Experiment protocol](EXPERIMENTS.md): planned separate Q4_K_M `llama.cpp` placement and context experiments.
- [Learning progress](LEARNING_PROGRESS.md): our dated milestone record.

**Follow-up on December 22, 2026.** The [M0 CPU walkthrough](../notebooks/02_Qwen4_Architecture_Walkthrough_CPU.ipynb) is complete. The controlled A100 work begins with a separate pinned `llama.cpp` setup.
