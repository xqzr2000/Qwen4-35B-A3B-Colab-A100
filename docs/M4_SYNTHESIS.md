# What does one token cost?

**From our CS336 Transformer to Qwen4 on a Colab A100** · December 23, 2026 · M4 accepted; architecture-focused study complete

[Illustrated walkthrough](../notebooks/README.md) · [Executed CPU analysis](../notebooks/06_Qwen4_M4_Synthesis_CPU.ipynb) · [Evidence and corrections](../results/m4_review/README.md) · [Contributors](../agent-handoff/README.md#who-we-are)

The [CS336 Track 3 model](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/tree/69186a4f95a440869909fa10032595bb7fcada05) had 1.38 billion parameters. We trained it from scratch, fine-tuned it and ran a chat on a T4. After that project, I wanted to follow a token through Qwen4's different architecture. Which weights does it use? Which earlier tokens can influence it? Where does all that information live? Together, we turned those questions into architecture exercises and A100 experiments.

Three measurements made those questions concrete. Requesting eight layers of CPU experts saved **3,354 MiB** of sampled GPU memory and cost **32.3%** of median decode throughput. Doubling context capacity added **100 MiB** at readiness and changed short-prompt prefill by **less than a millisecond**. In a separate exploration, moving from Q4_K_M to Q8_0 increased disk space by **49%** and the highest sampled GPU memory by **73%**. Each comparison has its own controls.

## 1 · Which network processes the token?

I first encountered the word *dense* through TensorFlow 2. When we later called Track 3 a dense Transformer, I wondered whether it meant the same thing. It turns out the word describes two different choices.

| Question | Meaning | Example |
| --- | --- | --- |
| How does a layer connect features? | A [Keras Dense layer](https://www.tensorflow.org/api_docs/python/tf/keras/layers/Dense) multiplies a feature vector by a weight matrix, with optional bias and activation. Each output can depend on every input feature. | A projection from 3 inputs to 2 outputs has 6 matrix weights. |
| Which feed-forward network runs? | In a dense Transformer block, every token goes through the same feed-forward network for that block. | [Track 3](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/69186a4f95a440869909fa10032595bb7fcada05/track3/model.py) expands the vector to four times its width, applies squared ReLU and projects back down. |
| What changes in a sparse mixture of experts? | A router uses each token’s current representation to select a subset of networks. Each expert can itself contain densely connected projections. | [Qwen4](ARCHITECTURE_STUDY.md) selects 8 of 256 routed experts per token and also runs one shared expert. |

In our [CPU exercise](../notebooks/02_Qwen4_Architecture_Walkthrough_CPU.ipynb), the toy router sent “The” to E1 and E6, then “cat” to E5 and E7. Over five inputs it used six of eight experts. Try deleting the experts unused by the first token. The second token already needs two of them.

For the [Qwen4 expert matrices](ARCHITECTURE_STUDY.md#why-keep-every-expert), the corresponding fraction is `(8 + 1) / (256 + 1) ≈ 3.50%`. This fraction describes expert weights used by a token. It excludes attention, routing, embeddings and the output head. A runtime needs access to the other experts for future tokens. It can keep them in different places.

## 2 · What happens when we ask for CPU experts?

[M1](../results/m1_20261222T062337Z/README.md) established that the three Q4_K_M shards could serve a local request. The answer itself claimed the full parameter set had to be loaded. That gave us a useful hypothesis to challenge. A memory-mapped file, for example, can make weights accessible while only some pages are resident in RAM.

[M2](../results/m2_20261222T194723Z_731d00/README.md) compared two launches on one A100-40GB, with one warmup and three measured calls per launch. We changed the requested CPU expert-layer count from zero to eight.

![M2. Both server RSS traces crest during loading. B has higher RSS during measured requests. Median output rate drops from 106.74 to 72.27 tokens per second.](../notebooks/assets/m4-placement.png)

The answer to “did host memory go up?” depends on **when** we look. During loading, maximum sampled server RSS fell from 20,806 to 17,350 MiB. During measured requests it rose from 1,996 to 4,429 MiB. Adding process RSS to the OS page cache would count some file-backed pages twice.

The [request records](../results/m2_20261222T194723Z_731d00/transcripts/m2_transcripts.jsonl) show another subtlety. A produced 256 tokens and B produced 223. The notebook divides all generated tokens by generation time. The server times one fewer step because the prompt pass supplies the first token. Counting those steps gives 106.33 and 71.95 steps/s. Neither comparison identifies final tensor placement or isolates what caused the slowdown.

## 3 · Which history does the token use?

Expert routing chooses **which feed-forward weights** to use. Attention and recurrence determine **how earlier tokens influence the current one**. Track 3 already mixed three sliding-window layers with a full causal layer. It still used the same feed-forward network for every token within each block.

[Qwen4’s hybrid design](ARCHITECTURE_STUDY.md#how-does-the-cache-grow) repeats three Gated DeltaNet layers followed by one Qwen Sparse Attention layer. The first three update a recurrent state as tokens arrive. The fourth uses an indexer to select groups of earlier positions to attend to. Reading a subset can still require keeping a longer history available.

**Predict first.** In the [M0 worksheet](../notebooks/02_Qwen4_Architecture_Walkthrough_CPU.ipynb), ten attention layers × two KV heads × 256 values × two bytes × two arrays (keys and values) gives **20 KiB per retained position**. Another 4,096 positions should add 80 MiB of main KV. What else did the server allocate?

![M3. Main KV rises from 80 to 160 MiB and the key-only buffer from 20 to 40 MiB. Prefill takes 218.5, 219.4 and 1436.8 milliseconds for A, B and C.](../notebooks/assets/m4-context.png)

[M3 on an A100-80GB](../results/m3_20261223T024704Z_cf433b/README.md) matched that prediction for main KV. A separate key-only buffer added 20 MiB. Recurrent state stayed at 63.09 MiB. Total sampled device use at readiness rose from 20,696 to 20,796 MiB. Sampling and allocator behavior limit how precisely individual buffers can explain that total.

- **A → B held the prompt fixed.** The same 299 tokens took 218.498 and 219.445 ms median prefill. Three calls each give little basis for a general speed claim.
- **B → C held the 8K server fixed.** Processing 4,739 tokens took 1,436.805 ms. More tokens per second still meant a longer wait. The prompt changed content, ran later and missed the planned floor by 61 tokens. Request samples captured boundaries only. Time to first token was never measured.

## 4 · Why didn’t Q8 double the footprint?

The following observations come from the **separate [bonus A100-80GB exploration](../results/bonus_a100_80gb_20261223T031653Z/README.md)**. Its server chose four slots and a unified KV cache. At 4K the logs show **80 MiB main KV plus 20 MiB key-only across the server**, alongside 252.38 MiB of recurrent state. Multiplying the KV allocation by four would count the shared capacity four times.

![Q4_K_M and Q8_0. The three files total 32.90 and 49.00 GB. Highest sampled GPU memory at 4K was 20,920 and 36,264 MiB.](../notebooks/assets/m4-quantization.png)

BF16 is a 16-bit floating-point format commonly used in [mixed-precision training](https://docs.pytorch.org/docs/stable/amp.html). Training can use several precisions. These GGUF files tell us how the inference weights were packaged. They cannot establish Qwen4’s original training precision.

Quantization approximates groups of weights with fewer bits, typically storing scales alongside the codes. Coarser rounding can introduce error. The Q4 and Q8 labels describe recipes. Read the [Q4_K_M loader log](../results/bonus_a100_80gb_20261223T031653Z/logs/b3_q4_k_m_ctx4096.server.log) and [Q8_0 loader log](../results/bonus_a100_80gb_20261223T031653Z/logs/b3_q8_0_ctx4096.server.log) side by side.

| Loader observation | Q4_K_M | Q8_0 |
| --- | ---: | ---: |
| Q4_K / Q8_0 tensor counts | 120 / 304 | 0 / 424 |
| FP32 / BF16 / IQ4_NL tensor counts | 324 / 133 / 1 | 324 / 133 / 1 |
| Reported average bits per weight | 4.74 | 7.06 |
| CUDA model buffer, MiB | 19,861.46 | 35,221.46 |

Tensors have different sizes. Counting tensors alone cannot predict bytes. The [Q4 manifest](../results/m1_20261222T062337Z/run_manifest.json) and [Q8 check in the final cell](../notebooks/05_Qwen4_M3_Context_A100_bonus.ipynb) give a **1.49×** file ratio. The [device samples](../results/bonus_a100_80gb_20261223T031653Z/telemetry/telemetry.csv) give **1.73×**. GPU use also depends on placement, cache capacity and working buffers. Both variants answered [two questions](../results/bonus_a100_80gb_20261223T031653Z/transcripts/b3_q8_vs_q4_comparison.md) correctly. A quality comparison needs many more scored examples.

### Two useful checks on a headline

- **“128K worked.”** The server accepted the configuration. The largest input was 1,841 tokens, about 1.4% of 131,072. Retrieval near the limit remains open.
- **“Lazy reads made repeats faster.”** Auto and on logged lazy reads for a 10,986 MiB embedding tensor. The [repeat](../results/bonus_a100_80gb_20261223T031653Z/raw_responses/b2_q4km_lazy_auto_warm.json) also reused 68 of 72 input tokens. Only four needed fresh evaluation. Fixed order and unknown OS page-cache warmth leave the timing cause unresolved.

## 5 · A walkthrough readers can actually follow

Track 3 had a Colab T4 notebook readers could try themselves. I hoped to offer something similar for Qwen4, but a 33 GB download and uncertain A100 availability made that impractical. Instead, we turned the [notebooks README](../notebooks/README.md) into a walkthrough with diagrams, predictions, and links from claims to saved measurements.

Try it in three steps. Pick the 299-token prompt, predict which memory reading should change at 8K, then check the [two launch logs](../results/m3_20261223T024704Z_cf433b/logs/) before opening the [CPU reconstruction](../notebooks/06_Qwen4_M4_Synthesis_CPU.ipynb). That sequence lets a reader test the explanation without buying GPU time.

I chose the learning questions and made the study decisions. ChatGPT helped me plan M4, the **Colab agent, powered by Gemini**, worked with me on Colab and produced the original CPU synthesis, and Codex independently checked the archives, corrected the notebook, reran the revised edition on CPU, and prepared this report. We made those contributions and corrections visible in the evidence. [Review status and scope](../agent-handoff/HANDOFF.md)
