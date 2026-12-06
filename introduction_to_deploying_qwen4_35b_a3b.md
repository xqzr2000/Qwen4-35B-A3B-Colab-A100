# Introduction to Deploying Qwen4-35B-A3B: Downloads, Cloud vs. Local, and Core Concepts

This introductory guide covers where to download **Qwen4-35B-A3B** and its supporting files, how cloud deployment (Google Colab) differs from running on local hardware, and the core concepts you should know before launching your first inference server.

---

## 1. Where to Download the Model and Related Files

Open-weight models are hosted primarily on **Hugging Face**. Because Qwen4-35B-A3B is distributed in multiple formats depending on your hardware and inference engine, you will pull from specific repositories:

### A. Model Weight Repositories

| Repository | Format | Best For | Notes |
| :--- | :--- | :--- | :--- |
| **`Qwen/Qwen4-35B-A3B`** | BF16 Safetensors (~114 GB across 33 shards) | Multi-GPU servers (vLLM, SGLang, TokenSpeed) | Official full-precision weights under Apache 2.0. Too large for a single L4. |
| **`Qwen/Qwen4-35B-A3B-FP8`** | FP8 Safetensors | High-VRAM data-center GPUs (Hopper/Blackwell) | Official 8-bit floating-point release. |
| **`ggml-org/Qwen4-35B-A3B-GGUF`** | Quantized GGUF (`Q4_K_M`, `Q6_K`, etc.) | **Colab L4 & local `llama.cpp` / Ollama** | Primary source for your Colab L4 project; closest quality to unquantized among GGUF builds. |

### B. Related Files You Need to Know About

When deploying Qwen4-35B-A3B, you are not just downloading one monolithic file. The full model includes several specialized components:

* **Main Quantized GGUF:** Contains the 35B Mixture-of-Experts (MoE) weights and the embedded chat template.
* **N-gram / PLE Embedding Table (~20B parameters):** A massive lookup table (10,000,000 bigrams/trigrams at layer 2). In `llama.cpp`, this table stays in system memory (or lazy-loads from disk) so it does not consume GPU VRAM.
* **MTP (Multi-Token Prediction) Layer (~2B parameters):** A lightweight speculative decoding head (e.g., ~0.49 GB at `Q4_K`) that is only loaded when you enable speculative decoding for a speed boost.
* **Vision Encoder (`mmproj`):** Qwen4-35B-A3B natively includes a vision encoder for image-text-to-text tasks. In `llama.cpp`, multimodal support requires the matching projector file alongside the main GGUF.
* **Inference Engine (`llama.cpp`):** Available from `github.com/ggml-org/llama.cpp` or via the one-line Linux/macOS installer (`curl -LsSf https://llama.app/install.sh | sh`). Once installed, `llama serve -hf ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M` can pull the GGUF directly from Hugging Face.

---

## 2. Cloud (Google Colab) vs. Local Hardware Deployment

Running a 35B model on a cloud notebook like Google Colab feels very different from hosting it on your own PC or Mac.

| Dimension | Cloud Deployment (Google Colab L4) | Local Hardware (PC GPU / Mac Unified Memory) |
| :--- | :--- | :--- |
| **Storage Persistence** | **Ephemeral.** Files in `/content` disappear when the runtime disconnects. You must re-download or back up to Google Drive. | **Persistent.** Download the 36 GB GGUF once and keep it on your local NVMe SSD indefinitely. |
| **Download Speed** | **Very fast** (datacenter bandwidth pulls 36 GB in a few minutes). | **Limited by home ISP** (can take 15–60+ minutes depending on your connection). |
| **Memory Architecture** | **Split:** 24 GB discrete GPU VRAM (~22.5 GB usable) + ~53 GB system RAM. Exceeding VRAM forces slower PCIe offloading. | **Split (PC GPU)** or **Unified (Apple Silicon).** Unified memory lets GPU and CPU share one large pool without PCIe bottlenecks. |
| **Session & Cost** | **Metered & temporary.** Uses Compute Units per hour and disconnects on idle timeouts. Great for learning and demos. | **Always-on.** Zero recurring compute cost after upfront hardware purchase; ideal for 24/7 private APIs. |
| **Network Access** | **Isolated.** `localhost:8000` is only reachable inside the Colab VM unless you add a tunnel. | **Direct.** Accessible across your home network (LAN/SSH) for other apps and devices. |
| **Reproducibility** | **High.** Anyone can click "Open in Colab" and run the exact same Linux + CUDA environment. | **Variable.** Depends on each user's OS, GPU drivers, CUDA/Metal versions, and RAM. |

---

## 3. Other Basics You Should Know

### Total vs. Active Parameters (Mixture-of-Experts)
Qwen4-35B-A3B has **35B MoE parameters** (plus 20B n-gram embeddings and 2B MTP), but it only activates **3B parameters per token** (8 routed experts + 1 shared expert out of 256 total experts).

* **Memory** scales with **total parameters** (you must hold the full model in VRAM/RAM/disk).
* **Speed** scales with **active parameters** (it generates tokens as fast as a much smaller 3B–4B dense model once loaded).

### Quantization Trade-offs
Quantization compresses 16-bit weights (`BF16`) into smaller formats like 4-bit (`Q4_K_M`) so the model fits on consumer or single-cloud GPUs. Every quantized build has a small quality gap compared to the unquantized original, so `Q4_K_M` is the standard sweet spot for balancing VRAM limits and reasoning accuracy.

### Inference Engines: `llama.cpp` vs. `vLLM` / `SGLang`
* **`llama.cpp` (and wrappers like Ollama / LM Studio):** Best for single-GPU setups, Colab L4, and local machines. It supports hybrid GPU/CPU offloading and disk/RAM lookup tables out of the box.
* **`vLLM` / `SGLang` / `TokenSpeed`:** Built for high-throughput production servers handling many concurrent users on multi-GPU or high-VRAM datacenter hardware.

### Hybrid Attention & Context Length
Qwen4-35B-A3B supports up to **1,048,576 tokens (1M context)** natively because 3 out of every 4 layers use linear attention (**Gated DeltaNet**) and only 1 in 4 uses **Qwen Sparse Attention**, which dramatically reduces KV cache growth. Even so, on a 24 GB Colab L4, you should start with a conservative context window (4K–8K) so you do not run out of VRAM.

### Thinking Mode & Sampling Defaults
Qwen4 ships with built-in reasoning control via `reasoning_effort` (`xhigh`, `high`, `low`, `off`) and defaults to **`high`**. Official recommended sampling settings differ by mode:

* **Thinking Mode:** `temperature=1.0`, `top_p=0.95`, `top_k=20`, `presence_penalty=0.0`
* **Non-Thinking Mode (`off`):** `temperature=0.7`, `top_p=0.80`, `top_k=20`, `presence_penalty=1.5`