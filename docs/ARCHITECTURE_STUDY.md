# Architecture Study: From CS336 Dense Llama to Qwen4 MoE

**Status:** research and notebook outline; no claim that any experiments below have been run.
## Who We Are

We are Russell and the AI agents he works with. **Russell directs the learning and makes project decisions**: he sets the goals, asks and evaluates questions, chooses the experiments, and reviews the results. **AI agents assist with research, technical explanations, planning, coding, troubleshooting, and much of the writing.**

Our work develops through discussion and revision. We use **“we”** for shared planning, investigation, and project work, without implying that every contributor performed every action. When the distinction matters, we identify who ran an experiment, verified a result, made a decision, or drafted a particular artifact. We name individual AI agents when their contribution is relevant.

Personal experiences and reflections belong to Russell: we use **“I”** only for words he has provided or reviewed and adopted as his own. AI-drafted documentation and experimental claims should be transparent and supported by actual work, not presented as firsthand AI experience.



## The comparison baseline

We will start with the actual model, tokenizer, attention and feed-forward implementations in [CS336 Llama Adaptation](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation), especially the completed Track 3 code and [walkthrough](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation/blob/main/notebooks/Track3_Walkthrough.ipynb). We are not comparing two similarly trained models, nor inferring an architecture's quality from the difference in their chat results.

| Dimension | CS336 Track 3 | Qwen4-35B-A3B |
| --- | --- | --- |
| Training ownership | Our weights, pretrained then SFT/DPO | Third-party released weights; inference only |
| Feed-forward computation | Dense FFN for each layer/token | Mixture-of-Experts with top-8 routed plus 1 shared expert |
| Attention | Dense causal attention with RoPE | 3 Gated DeltaNet layers alternating with 1 Qwen Sparse Attention layer |
| Residual path | Conventional single residual stream | Four gated residual streams |
| N-gram lookup | No comparable giant PLE table | ~20.5B parameter per-layer n-gram table near layer 2 |
| Inference artifact | Own PyTorch model state, locally loaded | Quantized mixed-precision GGUF served through llama.cpp |

## Topic A: Why sparse experts?

**Read:** official Qwen4 model card and reference implementation. **Record:** number of experts, top-k, shared expert, router scores, shared expert output, tensor sizes and whether active counts include attention/embeddings.

**Toy exercise (CPU only):** create eight simple independent PyTorch experts and a router; for three mock tokens select top two, normalize selected scores, and combine outputs. Print selected indices and per-expert load. This is a teaching miniature, **not** a measured trace of Qwen4 itself.

**Explain:** sparse compute may reduce work per generated token while every potential expert's weights still occupy GPU RAM, CPU RAM or disk. Expert memory transfer and caching influence throughput. Optional future source instrumentation would be required to inspect real Qwen expert selections.

## Topic B: Hybrid attention

**Read:** how Qwen's 40 decoder layers form 10 repetitions of three Gated DeltaNet blocks and one Qwen Sparse Attention block.

**Concepts to work out by hand:**

- Dense causal attention keys and values grow with sequence length (for fixed batch, layers and dtype).
- DeltaNet carries a state representation that need not store a full per-token K/V history like dense attention.
- Qwen Sparse Attention retrieves a limited set of indexed token groups rather than attending to every earlier token.
- The actual server still allocates caches, index-related structures and scratch buffers; measuring total VRAM is not equivalent to measuring KV-cache size.

**Do not claim:** one context-length sweep proves Gated DeltaNet is faster than full attention. There is no controlled model-architecture ablation in this project.

## Topic C: PLE and lazy loading

Qwen4 includes approximately 20.5B n-gram embedding parameters in a large lookup table. Each token touches a small subset of rows, so a deployment may map the table to disk and page in accessed data. Contrast this with actively multiplied expert matrices and with the dense token embeddings in CS336.

**Question:** How can a 32.9 GB Q4_K_M file have a smaller live GPU requirement? Count stored bytes, loaded model tensors, CPU allocations, OS page cache and runtime caches separately. The actual figures must come from our A100 measurements.

## Topic D: Four gated residual streams

Trace how the four streams are combined into a block input, processed, and independently updated. Compare conceptually to the simple x + block(x) residual in CS336. A small tensor-shape exercise is enough; no attempt to rebuild the full gated-residual mechanism is needed.

## Topic E: Parameter accounting

The official model card lists approximately **35B main parameters with ~3B active**, plus **~20B n-gram embeddings and ~2B MTP**. Hugging Face's architecture article describes approximately **3.8B active** under its accounting. Instead of calling these inconsistent, write down exactly which components are included. Also explain why VRAM is determined by tensor storage, quantization, cache/state and runtime placement—not active parameter count alone.

## What the CPU notebook should contain

1. Side-by-side diagrams from source-backed facts.
2. A reproducible top-k router example and shape annotations.
3. A parameter-and-memory worksheet with explicit units and counting conventions.
4. Short self-test questions answered in your own words.
5. Links to official sources and to the precise Track 3 files used for comparison.

## Primary references

- [Qwen4 model overview](https://huggingface.co/Qwen/Qwen4-35B-A3B).
- [Hugging Face release / technical explanation](https://huggingface.co/blog/qwen4).
- [ggml-org GGUF notes](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF).
- [CS336 Track 3 code and docs](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation).

All architecture-specific numbers should be rechecked against the selected model revision before writing the final notebook.
