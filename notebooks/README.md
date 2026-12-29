# How Qwen4 works, and what we measured

**This is the place to learn the project in detail.** It explains the ideas behind a modern sparse language model, compares them with a model we trained ourselves, and tests them against real logs. You can read all of it without a GPU.

In [CS336 Track 3](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation) we trained a 1.38B-parameter Transformer from random weights. After that, I wanted to understand what changes in a much larger model, where each token picks its own experts and different layers remember the past in different ways. I chose [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).

At first I hoped readers could run a Colab notebook alongside me, as they could with Track 3. But the weights are a 33 GB download, and even a paid session may not offer an A100. So this page is the walkthrough instead.

## The short version

**What we did.** We read the architecture from its published configuration and source code, predicted how it should use memory, ran the model on Colab A100s, and checked the predictions against saved logs.

| Question | What we found |
| --- | --- |
| Why is the download 33 GB, and why does it need only about 20 GB of GPU memory? | 55% of the file is experts and 35% is one phrase-lookup table. That table stays off the GPU. [Part 6](#6--where-do-the-33-gb-go) |
| Can some experts live on the CPU? | Asking for eight layers of them on the CPU saved **3,354 MiB** of GPU memory and cost **32%** of generation speed. [Part 7](#7--what-happens-when-experts-move-to-the-cpu) |
| Does a bigger context window slow a short prompt? | Going from 4K to 8K reserved **100 MiB** more and changed prompt time by **less than 1 ms**. [Part 8](#8--does-a-bigger-window-cost-anything-if-you-dont-fill-it) |

**What it took.** Reading a reference implementation, estimating memory from tensor shapes, serving a quantized model with a pinned `llama.cpp` build, changing one setting at a time, and auditing the results afterwards. I set the questions and approved the experiments. AI agents did much of the technical work, and [we credit them by name](#who-did-what).

**Pick a path**

| You have | Read |
| --- | --- |
| 5 minutes | The table above, then [Part 6](#6--where-do-the-33-gb-go) |
| 15 minutes, and want the ideas | [Parts 1–5](#1--what-does-a-transformer-block-do) |
| 15 minutes, and want the evidence | [Parts 6–10](#6--where-do-the-33-gb-go) |
| A laptop, and want to try it | [Notebook 02](02_Qwen4_Architecture_Walkthrough_CPU.ipynb) for routing, [notebook 06](06_Qwen4_M4_Synthesis_CPU.ipynb) for the measurements |

---

# The ideas

## 1 · What does a Transformer block do?

A language model reads tokens, which are words or pieces of words, and predicts the next one. Inside, each token is a list of numbers. The model passes that list through a stack of blocks, and every block does two jobs:

1. **Look back.** Attention lets the current token collect information from earlier tokens.
2. **Process.** A feed-forward network then works on that token alone.

After each job the result is added to the token's running list of numbers. That running list is called the **residual stream**.

![Track 3 sends one stream through attention and one dense network. Qwen4 mixes four streams, uses one of two ways to look back, then runs eight routed experts plus one shared expert.](assets/block-comparison.svg)

Qwen4 keeps this rhythm. It changes how each job is done:

| | Standard Llama-style model | Track 3, the 1.38B model we trained | Qwen4-35B-A3B |
| --- | --- | --- | --- |
| **Look back** | Full attention in every layer | Three layers see the last 512 tokens, then one sees everything | Three layers keep a fixed-size memory, then one picks which tokens to read |
| **Process** | One dense network for all tokens | One dense network for all tokens | Each token uses 8 of 256 experts, plus one shared expert |
| **Residual stream** | One | One, with a learned link back to the input | Four, mixed by learned gates |
| **Lookup tables** | Token embeddings | Token embeddings, plus value embeddings in 12 of 24 layers | Token embeddings, plus a 20.5B-parameter phrase table |
| **Layers × width** | Varies | 24 × 1,536 | 40 × 2,048 |
| **Longest context** | Varies | 2,048 tokens | 1,048,576 tokens |

Track 3 is already a step away from the standard design. It follows [nanochat](https://github.com/karpathy/nanochat), so it has sliding windows and extra embeddings. That is why it gets its own column.

## 2 · What is a mixture of experts?

### Start with the dense version

I first met the word *dense* in TensorFlow 2, so "dense model" confused me. The word answers two different questions:

- **How are features connected?** A Keras `Dense` layer connects every input number to every output number.
- **Which network does a token go through?** In a dense *model*, every token goes through the same feed-forward network.

Track 3 is dense in the second sense. Each layer has one network with 18.9 million weights, and every token uses all of them. To give such a model more capacity, you make the network bigger, and then every token costs more.

### Then split it into experts

A mixture of experts (MoE) stores many smaller networks and uses only a few for each token. In Qwen4, each layer does this:

1. A small **router** scores all 256 experts for the current token.
2. The **top 8** are kept, and their scores are rescaled to add up to 1.
3. Those eight experts run, and their outputs are added in proportion to their scores.
4. One **shared expert** runs for every token. A separate gate decides how much of it to add.

![A toy router sends The to experts E1 and E6, then cat to E5 and E7. All eight experts stay stored.](assets/moe-routing.svg)

*This picture is the toy from [notebook 02](02_Qwen4_Architecture_Walkthrough_CPU.ipynb), with two of eight experts per token and random weights. It is not a recording of Qwen4.*

In the toy run, "The" used `0.58 × E1 + 0.42 × E6`. The next token, "cat", used E5 and E7.

**Try it.** If we had kept only the two experts that "The" needed, could we have processed "cat"?

<details>
<summary>Answer</summary>

No. The router chooses again for every token, and in every layer. An expert that is idle now may be needed one token later, so all of them must stay within reach. That is the main trade in MoE: it saves *computation*, not *storage*.

</details>

### How big is the trade?

| Per layer | Weights stored | Weights used by one token |
| --- | ---: | ---: |
| Track 3 feed-forward network | 18.9M | 18.9M |
| Qwen4 experts | 808.5M | 28.3M |

Qwen4 stores about **43 times** as many feed-forward weights per layer as Track 3, while each token uses only about **1.5 times** as many. Across all 40 layers, a token uses 1.13B of the 32.34B expert weights, or 3.5%.

This is also how to read the name: about **35B** parameters in the core model, and **A3B** for roughly 3B active per token. The [arithmetic is here](../docs/ARCHITECTURE_STUDY.md#why-keep-every-expert).

## 3 · What is hybrid attention?

Experts decide how a token is *processed*. Attention decides what it can *remember*. "Hybrid" means the model uses more than one way of remembering.

![Full attention reads every token. A sliding window reads recent tokens. Gated DeltaNet reads one fixed-size memory. Sparse attention picks groups of four tokens.](assets/attention-history.svg)

### Full attention, and why it gets expensive

In full attention, the newest token compares itself with every earlier token and reads the most relevant ones. To avoid recomputing the past, the model saves two lists of numbers for each token, called a **key** and a **value**. This is the **KV cache**, and it grows with every token.

Track 3 limits the reading by using a **sliding window** in three of every four layers. Those layers see only the last 512 tokens, and the fourth sees everything.

### Gated DeltaNet: keep a summary

In 30 of its 40 layers, Qwen4 doesn't keep a list of past tokens. It keeps a small table and updates it as each token arrives:

```text
memory = memory × decay                      # let old information fade
error  = new value − what memory returns     # what does it get wrong?
memory = memory + strength × error           # correct only that part
output = read memory with the current query
```

The second line gives the method its name: the *delta* is the difference between what the table says and what it should say. *Gated* means the model learns how much to forget, how much to correct, and how much of the result to let through.

The table never grows. Each layer holds 32 tables of 128 × 128 numbers, so all 30 layers together need **60 MiB**, whether you have read ten tokens or a million. The cost is that a summary can lose detail.

### Qwen Sparse Attention: look up the details

Every fourth layer can go back to the original tokens, but it doesn't read them all:

1. Earlier tokens are bundled into **groups of four**.
2. A small **indexer** scores every group against the current token.
3. Attention reads the best **512 groups**, which is 2,048 tokens, plus up to three tokens in the last unfinished group.

It must still *store* the keys and values for every token, because a later token may pick a different group. You saw the same idea with experts: reading less does not mean storing less.

Below about 2,048 tokens the budget covers the whole history, so nothing is skipped. The selection only starts to matter with longer prompts.

### What each design pays to remember one more token

| | Growth per token | Why |
| --- | ---: | --- |
| Track 3 | 144 KiB | All 24 layers reserve a cache, with 12 key-value heads each |
| Qwen4 | 20 KiB | Only 10 of 40 layers keep one, with 2 key-value heads each |

*Main KV cache only, at two bytes per number. [Part 8](#8--does-a-bigger-window-cost-anything-if-you-dont-fill-it) checks the Qwen4 figure against a real server.*

## 4 · What is the giant phrase table?

A normal model looks up each token in an embedding table and gets one list of numbers. Qwen4 adds a second, far larger table, which is keyed by short *phrases*. Its name is **PLE**, for per-layer n-gram embeddings, and in this model it feeds only the second layer.

Suppose the text is "New York City" and each word is one token. At "City", the model looks up the last two tokens ("York City") and the last three ("New York City"). Each phrase is looked up in eight sections of the table, so one token reads **16 rows** of 128 numbers.

That is 2,048 numbers out of about 20.5 billion. The table is huge, but each token touches almost none of it. This is why it can stay on the CPU side while the rest of the model runs on the GPU.

Track 3 has a small version of this idea. Its token and value embeddings are also lookup tables, and they hold **47%** of its 1.38B parameters. A table adds stored knowledge while adding very little computation.

## 5 · Why four residual streams?

In Track 3, each token carries one running list of numbers through the network, and every block adds to it. Qwen4 carries **four**.

![Learned gates mix four streams into one input. The block runs once. Its output goes back to each stream through a separate gate.](assets/residual-streams.svg)

Before each block, learned gates mix the four streams into one input. The block runs **once**, and its output is added back to each stream by a different amount. Different streams can then hold on to different information. The experts do not run four times.

We checked the tensor shapes for this in [notebook 02](02_Qwen4_Architecture_Walkthrough_CPU.ipynb). We did not test how much it improves the model.

---

# The evidence

The first five parts are what the design *says*. The rest is what we *saw* when the model ran.

Two terms you will need:

- **Prefill** is reading your prompt. **Decode** is writing the answer, one token at a time.
- **Q4_K_M** and **Q8_0** are quantized versions of the model. They store most weights in roughly 4 or 8 bits instead of 16, so the file is smaller and the numbers are less exact.

Memory readings are the highest *sampled* values. A short spike between samples could be missed.

## 6 · Where do the 33 GB go?

**The puzzle.** The Q4_K_M file is 30.6 GiB. Yet the running server used only about 20.2 GiB of GPU memory. Where was the rest?

It's tempting to say that idle experts stay off the GPU. The log says otherwise.

![Routed experts take 55 percent of the file and sat on the GPU. The PLE table takes 35 percent and was mapped from the file on the CPU side.](assets/file-breakdown.svg)

| Part of the file | Size | Share | Where the server put it |
| --- | ---: | ---: | --- |
| All routed experts | 17,280 MiB | 55% | GPU |
| PLE phrase table | 10,987 MiB | 35% | Mapped from the file, CPU side |
| Everything else | 3,097 MiB | 10% | GPU, except 515 MiB of token embeddings |

**Every expert was on the GPU, including the idle ones.** The saving came from the phrase table, which is read a few rows at a time.

The buffer sizes come from the [M3 server log](../results/m3_20261223T024704Z_cf433b/logs/server_A.log). The expert size is calculated from the published matrix shapes at 4.5 bits per weight.

**How do we know that calculation is right?** The Q8_0 version gives a second test. If only the experts change from 4.5 to 8.5 bits, the GPU weights should grow by 15,360 MiB. The two logs differ by exactly **15,360 MiB**. That also explains why Q8 is not twice as big as Q4: the phrase table is stored the same way in both.

*This breakdown was added after the v1.0.0 release. [Method, limits and a script that rebuilds it](../results/memory_breakdown/README.md).*

## 7 · What happens when experts move to the CPU?

**The question (M2).** `llama.cpp` can keep the experts of some layers in ordinary memory. We ran the same server twice on one A100-40GB and changed one flag: `--n-cpu-moe 0`, then `--n-cpu-moe 8`. The second asks for the experts of the first eight layers to stay on the CPU. It does not mean eight experts per token.

**The prediction.** Less GPU memory, and slower answers.

| Median of three requests | All on GPU | 8 layers on CPU | Change |
| --- | ---: | ---: | --- |
| Highest sampled GPU memory | 20,726 MiB | 17,372 MiB | **3,354 MiB less** |
| Writing speed (decode) | 106.74 tokens/s | 72.27 tokens/s | **32% slower** |
| Reading speed (prefill) | 474.83 tokens/s | 129.15 tokens/s | **73% slower** |
| Server's host memory while answering | 1,996 MiB | 4,429 MiB | 2,433 MiB more |

*The memory rows show the highest sample, not a median.*

**Does the size make sense?** Eight of 40 layers hold 3,456 MiB of experts. GPU memory fell by 3,354 MiB, which is close. Host memory during loading differed by 3,456 MiB, which matches. This is strong evidence that the flag moved the experts we expected, although the logs never listed each tensor's location.

**What we can't say.** This was one run of each setup, in a fixed order. The two setups also wrote answers of different lengths (256 and 223 tokens), so compare the speeds rather than the total times.

[Full M2 report](../results/m2_20261222T194723Z_731d00/README.md)

## 8 · Does a bigger window cost anything if you don't fill it?

**The question (M3).** A context window is the most text a server can hold. Is it the size of the window that costs you, or the text you put in it? We tested each one separately on an A100-80GB.

![Doubling the window grows the caches but not the recurrent state. A longer prompt takes longer to read.](assets/m3-measured.svg)

**The prediction.** [Part 3](#3--what-is-hybrid-attention) says each token of capacity needs 20 KiB, so 4,096 more tokens should need 80 MiB. The DeltaNet memory should not change.

| Buffer in the log | 4K window | 8K window | Predicted? |
| --- | ---: | ---: | --- |
| Main KV cache | 80 MiB | 160 MiB | Yes, exactly |
| DeltaNet and convolution state | 63.09 MiB | 63.09 MiB | Yes, no change |
| Indexer's keys | 20 MiB | 40 MiB | No, we had missed this one |

The third line is the most useful one. The indexer from Part 3 needs its own saved keys, and our estimate had left them out.

**Then the time:**

| Window | Prompt | Median time to read it |
| --- | ---: | ---: |
| 4K | 299 tokens | 218.5 ms |
| 8K | 299 tokens | 219.4 ms |
| 8K | 4,739 tokens | 1,436.8 ms |

**The answer.** Reserving space costs memory. Reading text costs time. An empty window did not slow the short prompt.

**Try it.** The long prompt was read at 3,298 tokens per second, and the short one at 1,363. So why did the long one take longer?

<details>
<summary>Answer</summary>

It had 15.8 times as many tokens, and was read only 2.4 times as fast. Tokens per second is a rate, not a waiting time.

</details>

**What we can't say.** The long prompt was 61 tokens under our planned minimum of 4,800, and we kept that miss on the record. It is also the only prompt in this project longer than the 2,048-token budget from Part 3. So we have barely exercised sparse attention, and we did not test how well it finds things.

[Full M3 report](../results/m3_20261223T024704Z_cf433b/README.md)

## 9 · Three ways to fool yourself

Colab gave me an A100-80GB, which I rarely get, so I used the same day for a [separate exploration](../results/bonus_a100_80gb_20261223T031653Z/README.md) after M3. It was looser than the planned experiments. Its best lessons are about reading results carefully.

**"It works at 128K."** The server accepted a 128K window and answered. But the longest prompt we sent was 1,841 tokens, or 1.4% of it. That shows the setting loads. It says nothing about using 128K of text.

**"The second run was faster, so lazy loading works."** The server also remembered the prompt: 68 of its 72 tokens were reused, and only four were read again. Two kinds of reuse were mixed together, so we can't tell which one helped.

**"Q8 answered as well as Q4."** Both got two questions right. Two questions can't measure quality. What we did measure is cost:

| | Q4_K_M | Q8_0 | Ratio |
| --- | ---: | ---: | ---: |
| File size | 32.90 GB | 49.00 GB | 1.49× |
| Highest sampled GPU memory | 20,920 MiB | 36,264 MiB | 1.73× |

GPU memory grows faster than the file because the phrase table is part of the file but not of the GPU weights.

## 10 · Checking our own work

The last milestone, M4, used no GPU. It rebuilt the results from saved files, matched 119 file fingerprints, and still found mistakes.

**Try it.** One analysis reported that a request had processed **−64** new tokens. The saved response says `prompt_tokens: 72`, `cache_n: 68` and `prompt_n: 4`. What went wrong?

<details>
<summary>Answer</summary>

`prompt_n` is already the number of *new* tokens. The analysis subtracted the reused ones a second time: 4 − 68 = −64. The right check is 68 + 4 = 72. Every file fingerprint was correct, and the conclusion was still wrong.

</details>

[Review record](../results/m4_review/README.md) · [M4 synthesis](../docs/M4_SYNTHESIS.md)

---

# The project

## What we still don't know

- **Where each tensor was in M2.** The sizes match, but no log lists them one by one.
- **How well the model uses a long context.** That needs prompts of many thousands of tokens and answers we can score.
- **Whether Q8 answers better than Q4.** That needs many scored questions.
- **How much each design choice helps.** We never compared Qwen4 with a version that lacked one.

Each would need its own plan.

## How the project unfolded

| Date (UTC) | Step | Outcome |
| --- | --- | --- |
| Dec 6 | First plan: fit Qwen4 on a 24 GB L4 | Not run. [Archived](../docs/archive/) |
| Dec 20 | Changed the goal from fitting the model to understanding it | [Why it changed](../why-and-what.md) |
| Dec 20 | First chat, with Ollama and Gradio | It worked, and felt fast and smooth to me. [Both conversations](../docs/FIRST_HOSTING_MILESTONE.md) |
| Dec 22 | **M0** · Architecture on CPU | [Notebook 02](02_Qwen4_Architecture_Walkthrough_CPU.ipynb) |
| Dec 22 | **M1** · First pinned `llama.cpp` run on an A100-40GB | [One clean answer in 1.32 s](../results/m1_20261222T062337Z/README.md) |
| Dec 22 | **M2** · Experts on the CPU | [Part 7](#7--what-happens-when-experts-move-to-the-cpu) |
| Dec 23 | **M3** · Window size and prompt length | [Part 8](#8--does-a-bigger-window-cost-anything-if-you-dont-fill-it) |
| Dec 23 | Bonus exploration, same day as M3 | [Part 9](#9--three-ways-to-fool-yourself) |
| Dec 23 | **M4** · Offline review, then [v1.0.0](../docs/releases/v1.0.0.md) | [Part 10](#10--checking-our-own-work) |
| After v1.0.0 | Memory breakdown, and this rewrite | [Part 6](#6--where-do-the-33-gb-go) |

The choices behind the setup, such as local storage, `llama.cpp` over Ollama, and the port mix-up in M1, are in the [engineering notes](../docs/ENGINEERING_NOTES.md).

## Who did what

I chose the questions, approved each experiment and its GPU budget, and decided which results to accept. **ChatGPT** helped plan the studies. The **Colab agent, powered by Gemini**, worked with me on the Colab runs. **Codex** checked the evidence and corrected the analysis. After the release, **Claude** reviewed the earlier walkthrough, rewrote it as this page, drew the new diagrams, and did the memory breakdown in Part 6. Claude did not plan, run or review the M0–M4 experiments, and its later work was not part of Codex's evidence review. [Who worked on each part](../agent-handoff/README.md#who-worked-on-each-part)

## Notebook guide

**Safe to run on a CPU**

| Notebook | What it does |
| --- | --- |
| [02 · Architecture walkthrough](02_Qwen4_Architecture_Walkthrough_CPU.ipynb) | Toy router, expert sizes, cache estimates, four-stream shapes. **Start here.** |
| [06 · M4 synthesis](06_Qwen4_M4_Synthesis_CPU.ipynb) | Rebuilds the tables and charts. Needs a [full checkout](../results/m4_review/README.md#repeat-the-review). |
| [03](03_Qwen4_Inference_CPU.ipynb), [04](04_Qwen4_M2_Expert_Placement_CPU.ipynb) and [05](05_Qwen4_M3_Context_CPU.ipynb) · CPU editions | Setup checks for M1, M2 and M3. They don't load Qwen4 by default. |

**Read the saved outputs, but don't press Run all.** These can start a large download and use paid GPU time.

| Notebook | What it records |
| --- | --- |
| [00 · First chat](00_Qwen4_Ollama_Gradio_Original.ipynb) | The original Ollama and Gradio session. It opens a public link. |
| [01 · Cleaned-up version of 00](01_Qwen4_Ollama_Gradio_Reproducible.ipynb) | Safer defaults. **Not yet rerun on an A100.** |
| [03](03_Qwen4_Inference_A100.ipynb), [04](04_Qwen4_M2_Expert_Placement_A100.ipynb) and [05](05_Qwen4_M3_Context_A100.ipynb) · A100 editions | The M1, M2 and M3 runs. |
| [05 + bonus](05_Qwen4_M3_Context_A100_bonus.ipynb) and [bonus source](bonus_a100_80gb_explorer.ipynb) | The A100-80GB exploration. |
| [06 · Original Colab version](06_Qwen4_M4_Colab_Original.ipynb) | Kept with its [known mistakes](../results/m4_review/README.md). It can change your checkout. |

To repeat a GPU run, start with the [engineering notes](../docs/ENGINEERING_NOTES.md#before-repeating-a-gpu-run).

## Sources

- **Qwen4:** [configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json), [model card](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [Hugging Face's explanation](https://huggingface.co/blog/qwen4).
- **Code we checked the explanations against:** the [router and experts](https://github.com/huggingface/transformers/blob/0012fdd57534259b2415c32ae0b7430bdf6bc4ea/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L660-L741), [DeltaNet update](https://github.com/huggingface/transformers/blob/0012fdd57534259b2415c32ae0b7430bdf6bc4ea/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L380-L442), [group selection](https://github.com/huggingface/transformers/blob/0012fdd57534259b2415c32ae0b7430bdf6bc4ea/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1111-L1201) and [residual streams](https://github.com/huggingface/transformers/blob/0012fdd57534259b2415c32ae0b7430bdf6bc4ea/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1511-L1593) in Transformers.
- **Track 3:** [model code](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/69186a4f95a440869909fa10032595bb7fcada05/track3/model.py) and [its own walkthrough](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/notebooks/Track3_Walkthrough.ipynb), which does run in Colab.
- **The earlier version of this page:** [as released in v1.0.0](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100/blob/v1.0.0/notebooks/README.md).


---

# Phase 2 · What we learned from CPU and GPU placement

**New work beyond v1.0.0 (December 29, 2026).** We kept the first architecture study intact and used a second, more controlled investigation to answer a practical question: **if sparse experts are only selected when needed, why does their location still affect both memory and latency?** You can inspect these outputs without a GPU. [See the complete M5–M7 evidence review](../results/phase2_m5_m7/README.md).

| Notebook | What to inspect | Hardware for original execution |
| --- | --- | --- |
| [07 · M5/M6 CPU analysis](07_Qwen4_M5_M6_CPU_Analysis.ipynb) | Pinned `llama.cpp` source; GGUF header-only tensor geometry; old M2 vs M3 phase calculations | Free Colab CPU |
| [08 · M7 A100](08_Qwen4_M7_A100_Arms1_2.ipynb) | Live server and verbose placement logs; all-GPU versus 8 CPU expert layers | A100-SXM4-40GB |
| [09 · M7 L4](09_Qwen4_M7_L4_Arms3_4_v2.ipynb) | L4 feasibility probe, full four-arm comparison, host RAM and page-cache snapshots | L4 |

These are **original executed notebook archives**, not edited tutorials. The Colab export for 09 refers to an A100 filename with `_v2` in its header; its uploaded A100 sibling is named 08 without that suffix. Do not rerun either GPU notebook without a new spending decision.

## 11 · Count the expert bytes before predicting memory

The first temptation is to multiply the total checkpoint size by the number of active experts. That is wrong: **sparse activation saves computation, not the need to store the other experts somewhere for future tokens**. M5 instead inspected the GGUF tensor headers at a pinned revision, without downloading the ~30.64 GiB weights:

- For each of 40 layers, the GGUF has three routed expert tensors (up, gate, down), **144 MiB each**.
- **40 × 3 × 144 MiB = 17,280 MiB** of routed expert storage.
- One layer contributes **432 MiB**; eight layers contribute **3,456 MiB**.

Reading the pinned `llama.cpp` source reveals an equally important detail: `--n-cpu-moe 8` targets **the first eight layers (0 through 7)**, not eight arbitrary experts or eight randomly selected layers. In M2, the requested setting gave a roughly matching VRAM reduction but not a verified tensor map. In M7, verbose logs recorded the **24 distinct tensor overrides**, explicitly naming their host destination. That is how a source-derived prediction became a log-level verification.

## 12 · Prefill and decode are different workloads

**Prefill** processes an input sequence, often using larger batches. **Decode** generates one new token at a time, with repeated access to layers and the stored past. Their speed should be compared **within the same GPU, prompt and run**, not by mixing M2's 74-token A100-40GB case with M3's 299-token A100-80GB case.

For M7 A100, prefill fell **474.974 → 128.878 tok/s**, a **3.69× slowdown**, but decode fell **108.844 → 74.463 tok/s**, only **1.46×**. For L4, the respective slowdowns were **2.92×** and **1.26×**. That answers the direction of the effect on this workload: **offloaded routed experts hurt prefill much more than decode**.

Why? CPU-side matmul throughput, host/GPU coordination and data transfer are plausible contributors, but we **did not collect hardware counters**. Any implied bus-traffic estimate in M6 is a **[HYPOTHESIS]**, not a PCIe bandwidth reading. Observed rate changes do not independently identify the mechanism.

## 13 · A smaller GPU can still serve the all-GPU configuration

L4 has less VRAM than A100-40GB; the Q4_K_M checkpoint looked close to its limit. We planned to try one Arm 3 probe and stop if it OOMed. Instead it completed every request with **20,458 MiB** highest sampled VRAM (~19.98 GiB). With eight expert layers moved to the host, it fell to **17,106 MiB**.

We did not need the three-arm fallback. But a prediction scorecard must stay honest: the pre-registered “tight fit >20.5 GiB” threshold was **not reached**. We learned that this Colab L4 configuration *worked*, not that it generalizes to every 24 GB card, different context lengths or lower host-memory environments.

## 14 · Why GPU VRAM, loader buffers, host RSS and page cache disagree

At `N=0`, the pinned server reported **19,861.46 MiB** `CUDA0` model buffers; at `N=8` it reported **16,405.46 MiB`**. The difference is **exactly 3,456 MiB**, matching the 24 quantified tensors. But the highest sampled **whole-device VRAM** difference was about **3,354 MiB** on A100 and **3,352 MiB** on L4. Runtime state, allocators, caches and sampling times mean a tensor-buffer sum is not the same metric as device utilization.

The L4's OS page cache grew from about **2.559 GiB before shard download to 47.475 GiB after**, with over 52 GiB of available host RAM total. A warm file cache can make mapped weights faster to access and load than on a cold, memory-constrained machine. Loader peak process RSS also differs sharply from request-time RSS. Do not assume every byte called “memory” refers to the same storage pool or sampling window.

The pinned server warned about `--load-mode mmap` with CPU tensor overrides and suggested trying `--load-mode none`. **We have not tested that alternative.** This is a useful next design question, not an already established optimization.

## 15 · A reproducible result is more than a passing notebook

The two GPU notebooks preserved the same protocol hash, model revision, server build, shared request settings, warmup policy, and exact tensor logs. The separate GPU sessions prevented runtime switching and redundant downloads within a session. We also archived shutdown status and estimated Colab compute-unit consumption.

The three uploaded evidence archives passed **25/25 independent SHA-256 member checks**. We recomputed the medians from measured repeats and kept both predictions and their deviations visible. Crucially, the uploaded Phase 2 **draft plan was not merged into main before the runs**; the repository therefore records the steps retrospectively instead of claiming the intended plan→review→GPU approval gate happened as designed.

The original artifacts and executed notebook outputs are preserved. A CPU-only archive checker is in [`results/phase2_m5_m7/verify_archives.py`](../results/phase2_m5_m7/verify_archives.py). M7b Q8_0 on L4 remains deferred. This is an inference-engineering learning exercise, not a general serving benchmark.

[Who We Are](../agent-handoff/README.md#who-we-are): Russell set and operated the research sessions with Gemini as Colab agent; ChatGPT independently reviewed the uploaded archive checksums and numerical claims for this PR. A later Codex review can audit the methodology without spending new CUs.
