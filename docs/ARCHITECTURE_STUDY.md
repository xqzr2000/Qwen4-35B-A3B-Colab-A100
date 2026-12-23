# Architecture Study: From CS336 Dense Llama to Qwen4 MoE

**M0 complete · December 22, 2026.** [Run the walkthrough](../notebooks/02_Qwen4_Architecture_Walkthrough_CPU.ipynb) on CPU or read the [execution record](LEARNING_PROGRESS.md).

[Who We Are](../agent-handoff/README.md#who-we-are)

## The comparison baseline

We compared the Track 3 implementation with the published Qwen4 configuration and Transformers code. The models differ in training and scale, so this comparison cannot establish which design produces better answers.

| Dimension | CS336 Track 3 | Qwen4-35B-A3B |
| --- | --- | --- |
| Training ownership | Our weights, pretrained then SFT/DPO | Third-party released weights; inference only |
| Feed-forward computation | Dense FFN for each layer/token | Mixture-of-Experts with top-8 routed plus 1 shared expert |
| Attention | Three 512-token sliding windows followed by full causal attention, repeated six times with RoPE | 3 Gated DeltaNet layers alternating with 1 Qwen Sparse Attention layer |
| Residual path | One stream with a learned contribution from the initial embedding | Four gated residual streams |
| N-gram lookup | No comparable giant PLE table | ~20.5B parameter per-layer n-gram table in the second decoder layer |
| Inference artifact | Own PyTorch model state, locally loaded | [Q4_K_M GGUF served in M1](../results/m1_20261222T062337Z/README.md) |

## Why keep every expert?

In the CPU exercise, the router assigned each random input to two of eight experts. For the row labelled `The`, the result was approximately `0.5815 × E1(x) + 0.4185 × E6(x)`. The next row used E5 and E7. The five inputs reached six experts altogether. A later input could select either unused expert.

Track 3 applies the same two projections to every token in a layer. Qwen4 selects eight of 256 routed experts and also runs a shared expert with a separate gate. Each expert has three projection matrices of 2,048 × 512 weights or their transpose.

| Expert matrices across 40 layers | Calculation | Parameters |
| --- | --- | --- |
| Stored | `40 × 257 × 3 × 2,048 × 512` | 32,338,083,840 |
| Used per token | `40 × 9 × 3 × 2,048 × 512` | 1,132,462,080 |

This 3.50% fraction applies only to expert matrices. The model card reports about 3B active parameters and the Hugging Face article reports about 3.8B. The sources do not fully reconcile their counting conventions. The worksheet separates expert weights from the token embeddings, output head, attention and other components.

## How does the cache grow?

Track 3 uses a 2,048-token context. Its cache reserves space across all 24 layers even where attention uses a sliding window. The notebook extrapolates that layout to longer sequences for comparison.

For Qwen4, assume one sequence, FP32 recurrent matrices and BF16 keys and values. Thirty Gated DeltaNet layers hold **60 MiB** of recurrent matrices. Ten Qwen Sparse Attention layers add **20 KiB per token** if all historical keys and values are retained. An indexer selects groups of tokens to read at each step. The number read can be smaller than the number stored.

At 4,096 tokens the worksheet gives `60 + 80 = 140 MiB`. At 8,192 it gives `60 + 160 = 220 MiB`. The hypothetical 40-layer GQA reference adds 80 KiB per token. Neither formula includes weights, convolution state, indexer buffers, scratch space or server allocation policy. [M3](../results/m3_20261223T024704Z_cf433b/README.md) measured 80 and 160 MiB in the main f16 KV buffer, plus 20 and 40 MiB in a separate key-only buffer. Recurrent state totaled 63.09 MiB at both capacities.

## Where do the embeddings and residuals go?

The second decoder layer uses a roughly 20.5B-parameter n-gram table. Each token looks up eight bigram and eight trigram rows. Memory mapping can let the OS page in rows on demand. A resident file mapping may count toward both process RSS and the OS page cache. Process-level reads alone cannot identify PLE traffic.

For each attention or MoE block, learned gates mix four streams into one input. Each stream gets its own gated share of the output. The toy exercise checks the shape change `(2, 5, 4, 2048) → (2, 5, 2048) → (2, 5, 4, 2048)` with placeholder gates. It runs the block once.

## Connecting the M0 model to the measured experiments

M0 is an architectural *prediction aid*, not a direct trace of loaded Qwen4 tensors. We used its distinctions to design the later studies:

| M0 idea | Relevant observation | Boundary |
| --- | --- | --- |
| Sparse active expert computation does not eliminate stored experts | [M2](../results/m2_20261222T194723Z_731d00/README.md) found a memory–decode trade-off when requesting eight CPU expert layers. | Requested placement is not final per-tensor residency or proof of where expert arithmetic ran. |
| Main KV state scales with configured retained positions | [M3](../results/m3_20261223T024704Z_cf433b/README.md) found +80 MiB main KV and +20 MiB additional key-only memory from 4K to 8K, plus fixed recurrent state. | M0's 20 KiB/token estimate covers the main KV component, not all server buffers. |
| Lazy PLE weight accesses can interact with host page caching | [Bonus exploration](../results/bonus_a100_80gb_20261223T031653Z/README.md) logged lazy PLE reads for auto/on. | OS page residency and a clean lazy-mode speed effect were not isolated; repeated requests also reused prompt tokens. |

The [planned M4 synthesis](M4_SYNTHESIS_PLAN.md) will revisit these distinctions with a CPU-only evidence audit and explicit caveats. M4 is **not** a new hardware experiment.

## Sources checked for M0

- Qwen4 [configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json) and [model card](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/README.md), plus the [Hugging Face article](https://huggingface.co/blog/qwen4).
- Transformers [expert weights and router](https://github.com/huggingface/transformers/blob/0012fdd57534259b2415c32ae0b7430bdf6bc4ea/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L660-L741) and [one-based PLE placement](https://github.com/huggingface/transformers/blob/0012fdd57534259b2415c32ae0b7430bdf6bc4ea/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1548-L1553).
- Track 3 [model](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/69186a4f95a440869909fa10032595bb7fcada05/track3/model.py), [attention cache](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/69186a4f95a440869909fa10032595bb7fcada05/track3/attention.py#L115-L139) and [training configuration](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/69186a4f95a440869909fa10032595bb7fcada05/track3/config.py).
