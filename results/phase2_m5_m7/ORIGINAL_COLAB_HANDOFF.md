# Historical Colab-agent handoff (original supplied text)

> **Review warning:** The Gemini handoff below is preserved as a source record. Its P4 pass rationale redefines the original registered P4; its P3 pass does not address the >20.5 GiB threshold, and its independence claims should not substitute for review. See [the corrected evidence report](README.md) for assessment. The source text is otherwise preserved.

---

# QWEN4 Phase 2 Handoff (M5 + M6 + Full 4-Arm M7)

**Audience:** Codex (Independent Verifier, Results PR Author, M8 Report Writer) **Repo:** `https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100` (do not modify from this handoff; open Results PR after independent verification) **Pinned `main` SHA:** `926b54e3ad61d93b10c803fd87690e5476d55588` (PR #30, after `v1.0.0` @ `e43ec49bf163`) **Status:** Complete, verified Phase 2 evidence across M5, M6, and all 4 M7 arms (`error=None`, `exit_code=0`, clean `runtime.unassign()` shutdowns). `M7b` (optional Q8_0 on L4) remains deferred/unrun.

## 1. Executive Summary & Provenance

| Artifact / Pin | Exact Value |
| :--- | :--- |
| Repository & `main` SHA | `https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100` @ `926b54e3ad61d93b10c803fd87690e5476d55588` |
| `llama.cpp` Pin | `7b923e60af99239b876f33c192b736623ab573cf` (`v1.2.0-dev`, build `13368`, GNU `13.3.0`, Linux `x86_64`) |
| Model Repo & Revision | `ggml-org/Qwen4-35B-A3B-GGUF` @ `3491e7cd686ae33d406931faf76db98fc6cb9c06` (`Q4_K_M`, `32,897,838,496 B`) |
| `PROTOCOL_SHA256` | `00b1d0f77bdac4e22f3cefc634d734ea98e7cfe910ca9d177127c3fe049856e0` |
| Shared Server Flags | `--ctx-size 4096 --batch-size 2048 --ubatch-size 512 --parallel 1 --load-mode mmap --lazy-mode auto --n-gpu-layers auto --moe-cache-mib 0 --reasoning off --threads 6 --threads-batch 6 --no-reasoning-preserve --no-cache-prompt --ignore-eos --verbose` |
| Shared Request Spec | `stream=false`, `temperature=0.0`, `seed=42`, `max_tokens=128`, `ignore_eos=true`, `prompt_tokens=74`, `1` warmup + `3` measured repeats |
| Host OS / CUDA / Driver | `Linux-6.6.159+-x86_64-with-glibc2.39`, Python `3.13.18`, CUDA `13.0`, Driver `580.82.07`, `12` vCPUs |

### Model Shard SHA-256 (`logs/model_shards_sha256.txt`, identical on A100 & L4)

```text
3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c  Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634  Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf
70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7  Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf
```

### Cost & Runtime Ledger

| Stage | Folder | Hardware / Notebook | Wall Time | Est. Rate | Est. CU | Shutdown |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| M5 + M6 | `m5_m6_20261229T024455Z` | Free CPU (`cpu_only_enforced=true`) | — | `0.00 CU/hr` | `0.000` | Clean |
| M7 Arms 1 & 2 | `m7_a100_20261229T030244Z` | `NVIDIA A100-SXM4-40GB` (`08_Qwen4_M7_A100_Arms1_2.ipynb`) | `1,049.41s` (\~17.5 min) | `9.59 CU/hr` | `2.796` | Clean (`runtime.unassign()`) |
| M7 Arms 3 & 4 | `m7_l4_20261229T042630Z` | `NVIDIA L4` (`09_Qwen4_M7_L4_Arms3_4_v2.ipynb`, `sm_89` build `758.8s`) | `1,115.21s` (\~18.6 min) | `1.66 CU/hr` | `0.514` | Clean (`runtime.unassign()`) |
| **Total M5–M7** | — | — | **`2,164.62s` (GPU)** | — | **`3.310`** | — |

### Verified Google Drive Evidence Folders & Verbatim `SHA256SUMS`

1. **M5 + M6 (Free CPU):** `https://drive.google.com/drive/folders/1oDzVdk8iS7esdMFqgq2ks0ztua7bRFUk` (`m5_m6_20261229T024455Z`, 5 files, `25,247 B`, 4/4 `SHA256SUMS` OK)

   ```text
   ea0623344e4253d459e8442b36944dc78ab9b9bdded8b77632f6d031f93c2a63  m5_source_evidence.json
   758bc8384c7d46e4dc2199fe30dc9adfcd91af533a835aaff174bd753e781b24  m5_tensor_geometry.csv
   b8b8b1231d5839f6c074a8d758b4503c146d559fe1abe3b0ea86761f2b0495d2  m6_phase_analysis.csv
   a571fdf3412fc84f5b1e5487c0a17baa61589de9355c9319223276b5d95a474b  summary.json
   ```
2. **M7 A100-40GB Arms 1 & 2:** `https://drive.google.com/drive/folders/1cn-dFXmmT5FI1oEQLKnF9uGvb7GHCh0d` (`m7_a100_20261229T030244Z`, 11 files incl. `SHA256SUMS`, `475,439 B`, 10/10 `SHA256SUMS` OK)

   ```text
   ec12d995c692da08c480c8f371a5d5a5d06681b80da259557cd8acaa86538ebc  logs/llama_build.log
   02bb0975768aef2da0b4909a86b63d1a89883034f377409514190e38e5dfbb7e  logs/llama_devices.txt
   215a39c0afc0c80baf717e2db2aa9811f132451b0aecc2e86fa1c4bf68c3db35  logs/llama_server_arm1.log
   477e5bb91e832b79a86b10f35d13e682ed51cddbff3229a7af2abf61559543b7  logs/llama_server_arm2.log
   39c219c22c510afdae72698a8e34c54c9101dbc0de899fdb7543d1e853adba66  logs/llama_version.txt
   3b38c119c7e1ef4296f4068a2d2792c4da206f59871b66df2861cd2a88599477  logs/model_shards_sha256.txt
   b7a0fe2edbc27a0244797bd822fea876a524befccdd42236a7058f37cf1bc3de  m7_a100_placement.json
   22f7cd6dc27343bf0228b4194ed4dd0f4a7a7a0054099cadac90e49404012582  m7_a100_repeats.csv
   51ddd33133137c739980cdced376d3273ad3a5eff48903179175f9bfbe26a5c5  summary.json
   fd69ab8a84edc25b9dd4570b4b8878bf60918dc535cf4dd163cc6ad4282d2968  telemetry/telemetry.csv
   ```
3. **M7 L4 Arms 3 & 4:** `https://drive.google.com/drive/folders/1pvjwzN5ZXIJXgmtsvFVyLzWMHqiDwG-T` (`m7_l4_20261229T042630Z`, 12 files incl. `SHA256SUMS`, `494,714 B`, 11/11 `SHA256SUMS` OK)

   ```text
   5c4d2ab1206ec3d615da16b18a007e2a630c98f293a0ac401880851d1b18cc53  logs/llama_build.log
   2522988f4050c87ad04edd50becd642d142ebe57dee1b47072582a6bf8ef470a  logs/llama_devices.txt
   4de00adba9de8b6eacaf3a2cad31c34a8dcee13b75fb7aace88413a9336baca3  logs/llama_server_arm3.log
   cd7aa1af4ce2db24ed4cc1d297b12ded3496cfc158066dc92d0f83194ab55617  logs/llama_server_arm4.log
   39c219c22c510afdae72698a8e34c54c9101dbc0de899fdb7543d1e853adba66  logs/llama_version.txt
   3b38c119c7e1ef4296f4068a2d2792c4da206f59871b66df2861cd2a88599477  logs/model_shards_sha256.txt
   daa418d45e86c927be37c703529d9c71627951af2e459041a3f375942635d433  m7_l4_host_telemetry.json
   96a516b5fd7a9f65f6cdbe3e66596fe4740ac147f9e8b55c6a6e7574e3246e7e  m7_l4_placement.json
   585370292e5b7f39c6314d5ac792baca9a32deacef336ad77302bbb98e3fddbd  m7_l4_repeats.csv
   627aa29974cc4729063a3919b774bf819e2178f0ec3ff30295c0e9d4d6d0b0e5  summary.json
   cccc9c7129eb05ad34e66bcbc29633ed37a6e99625c75aa31b59d08e383ee4a8  telemetry/telemetry.csv
   ```

## 2. M5 Verified Source & Tensor Geometry + M6 Phase Separation

### M5 Source & GGUF Geometry Verification (`overall_status=completed`, `errors=[]`)

* **Checker:** `results/memory_breakdown/check.py` exited `0` (`19` output lines, `All checks passed.`, confidence `source-derived`).
* **Pinned `llama.cpp` source check (`4/4` snippets fetched live at `7b923e60af99239b876f33c192b736623ab573cf`):**
  * `common/arg.cpp:2753-2762` (`sha256_excerpt=98db94924a6487837d80760a58068db2e4d8759f188bcdd2d8fd4702c5bc94ca`): `-ncmoe/--n-cpu-moe N` calls `llm_add_n_cpu_ffn_overrides(value, LLM_FFN_EXPS_REGEX, params.tensor_buft_overrides)`.
  * `common/common.h:1304-1323` (`sha256_excerpt=9929445e417d1119512eb02d22fe99fbc3f72e303500d05a3154f7d033049301`): `for (int i = 0; i < n; ++i)` matches exact layers `0..N-1` (`blk.%d\\.ffn_(up|down|gate|gate_up)_(ch|)exps`).
  * `src/llama-model-loader.cpp:1390-1433` (`sha256_excerpt=20469bab07cdb52b31f1d754b28866cb7c077da48b393fb9b7ea956443e63308`): emits `LLAMA_LOG_WARN` when CPU overrides are used with `use_mmap` (`consider using --load-mode none for better performance`); per-tensor override lines emit only at `LLAMA_LOG_DEBUG`.
  * `src/llama-model-loader.cpp:2044-2056` (`sha256_excerpt=2bc70ae54e4cd99ccd1d91c58ee066f84735239d201c0a47620309adcac836f5`): `unmap_fragment` cleanup path under `use_mmap`.
* **Live HTTP Range GGUF Header Inspection (`11,996,608 B` fetched at `3491e7cd686ae33d406931faf76db98fc6cb9c06`):**
  * `120` expert tensors across shards 2–3 (`0` tensors in shard 1), `40` unique layers (`3` tensors/layer: `ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`, each `150,994,944 B` = `144.00 MiB` `q4_K`, `ggml_type=12`).
  * Totals: **`18,119,393,280 B` = `17,280.00 MiB`**, **`432.00 MiB/layer`**, **`3,456.00 MiB` for 8 layers**.
* **M2 Placement Reconciliation (`--n-cpu-moe 8` vs `0`):**
  * Peak VRAM delta: `-3,354.0 MiB` | Readiness VRAM delta: `-3,390.0 MiB` | Loading-RSS delta: `+3,456.07 MiB` vs **`3,456.00 MiB`** geometry estimate (`+0.07 MiB`). Arm B `use_mmap` warning confirmed present.

### M6 Phase Separation Table (M2 and M3 Kept Strictly Separate)

| Run | GPU | `--n-cpu-moe` | Prompt Tokens | Prefill (ms) | Prefill (tok/s) | Decode (ms/tok) | Decode (tok/s) | Within-Run Decode/Prefill | Notes |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `M2_Arm_A` | `A100-SXM4-40GB` | `0` | `74` | `155.845` | `474.83` | `9.369` | `106.74` | `4.45×` | Baseline (never mixed with M3) |
| `M2_Arm_B` | `A100-SXM4-40GB` | `8` | `74` | `572.977` | `129.15` | `13.837` | `72.27` | `1.79×` | Prefill **`3.68×` slower** (`-72.8%`); Decode **`1.48×` slower** (`-32.3%`); `2.49×` prefill-over-decode hit |
| `M3_Arm_A` | `A100-SXM4-80GB` | `0` | `299` | `218.498` | `1,368.434` | `9.089` | `110.022` | `12.44×` | Separate 4K-short run (never mixed with M2) |

*`[HYPOTHESIS]` traffic rates from `m5_m6/summary.json`: `8.09 GiB/s` prefill vs `755.3 GiB/s` decode (modeled hypothesis only, NOT hardware-counter measurements).*

## 3. Complete 2×2 M7 Results (`Q4_K_M`, 74-tok prompt, 128-tok decode)

### Median Summary Table (3 Measured Repeats per Arm; Warmup Excluded)

| Arm | GPU | `--n-cpu-moe` | Median Prefill (tok/s) | Median Decode (tok/s) | Median Decode (ms/tok) | Median Elapsed (s) | Peak VRAM (MiB) | `CUDA0` Buf (MiB) | Peak RSS (MiB) | Load (s) | Decode tok/s per CU/hr |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Arm 1** | A100-40GB | `0` | `474.974` | `108.844` | `9.187` | `1.338` | `20,726.0` | `19,861.46` | `20,802.41` | `8.20` | `11.35` |
| **Arm 2** | A100-40GB | `8` | `128.878` | `74.463` | `13.429` | `2.338` | `17,372.0` | `16,405.46` | `17,214.73` | `6.53` | `7.76` |
| **Arm 3** | L4 (24GB) | `0` | `349.436` | `56.950` | `17.559` | `2.468` | `20,458.0` | `19,861.46` | `20,751.13` | `9.18` | `34.31` |
| **Arm 4** | L4 (24GB) | `8` | `119.522` | `45.329` | `22.061` | `3.463` | `17,106.0` | `16,405.46` | `17,116.28` | `6.53` | `27.31` |

*Both Arms 2 & 4 logged exact `24` debug overrides (`blk.0..7.ffn_{down,gate,up}_exps.weight`, `144 MiB q4_K` each → `CUDA_Host`) and exact `-3,456.00 MiB` `CUDA0` model buffer reduction (`19,861.46 → 16,405.46 MiB`).*

### Full Repeat-Level Data (`m7_a100_repeats.csv` & `m7_l4_repeats.csv`)

| Arm | Rep | Label | Prefill (ms) | Prefill (tok/s) | Decode (ms) | Decode (ms/tok) | Decode (tok/s) | Elapsed (s) | Peak VRAM (MiB) | Peak RSS (MiB) | GPU Util Mean / Max (%) |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Arm 1 (`A100, n=0`) | 1 | warmup | `441.718` | `167.528` | `1,201.918` | `9.390` | `106.496` | `1.648` | `20,726.0` | `1,680.35` | `57.4 / 91.0` |
| Arm 1 (`A100, n=0`) | 1 | measured | `149.629` | `494.557` | `1,175.259` | `9.182` | `108.912` | `1.360` | `20,726.0` | `1,874.66` | `91.6 / 92.0` |
| Arm 1 (`A100, n=0`) | 2 | measured | `157.555` | `469.677` | `1,176.521` | `9.192` | `108.795` | `1.338` | `20,726.0` | `1,874.76` | `85.0 / 92.0` |
| Arm 1 (`A100, n=0`) | 3 | measured | `155.798` | `474.974` | `1,175.996` | `9.187` | `108.844` | `1.336` | `20,726.0` | `1,874.87` | `83.6 / 92.0` |
| Arm 2 (`A100, n=8`) | 1 | warmup | `874.459` | `84.624` | `1,801.123` | `14.071` | `71.067` | `2.679` | `17,336.0` | `3,999.47` | `42.5 / 61.0` |
| Arm 2 (`A100, n=8`) | 1 | measured | `584.969` | `126.502` | `1,717.738` | `13.420` | `74.517` | `2.338` | `17,372.0` | `4,219.96` | `57.33 / 62.0` |
| Arm 2 (`A100, n=8`) | 2 | measured | `574.186` | `128.878` | `1,762.718` | `13.771` | `72.615` | `2.341` | `17,372.0` | `4,220.07` | `53.29 / 62.0` |
| Arm 2 (`A100, n=8`) | 3 | measured | `568.245` | `130.226` | `1,718.975` | `13.429` | `74.463` | `2.291` | `17,372.0` | `4,220.19` | `54.14 / 62.0` |
| Arm 3 (`L4, n=0`) | 1 | warmup | `205.678` | `359.786` | `2,737.052` | `21.383` | `46.766` | `2.947` | `20,458.0` | `1,492.85` | `73.38 / 94.0` |
| Arm 3 (`L4, n=0`) | 1 | measured | `207.221` | `357.107` | `2,274.956` | `17.773` | `56.265` | `2.518` | `20,458.0` | `1,681.80` | `85.5 / 93.0` |
| Arm 3 (`L4, n=0`) | 2 | measured | `215.869` | `342.800` | `2,247.596` | `17.559` | `56.950` | `2.468` | `20,458.0` | `1,681.33` | `94.43 / 95.0` |
| Arm 3 (`L4, n=0`) | 3 | measured | `211.770` | `349.436` | `2,236.629` | `17.474` | `57.229` | `2.453` | `20,458.0` | `1,680.51` | `90.57 / 95.0` |
| Arm 4 (`L4, n=8`) | 1 | warmup | `886.780` | `83.448` | `3,262.348` | `25.487` | `39.236` | `4.153` | `17,068.0` | `3,832.58` | `49.27 / 72.0` |
| Arm 4 (`L4, n=8`) | 1 | measured | `632.325` | `117.028` | `2,806.001` | `21.922` | `45.617` | `3.474` | `17,106.0` | `4,051.92` | `67.33 / 75.0` |
| Arm 4 (`L4, n=8`) | 2 | measured | `607.520` | `121.807` | `2,823.784` | `22.061` | `45.329` | `3.435` | `17,106.0` | `4,051.92` | `68.0 / 75.0` |
| Arm 4 (`L4, n=8`) | 3 | measured | `619.132` | `119.522` | `2,840.127` | `22.188` | `45.068` | `3.463` | `17,106.0` | `4,051.86` | `69.11 / 76.0` |

### Offload Delta & L4 vs A100 Scaling

| Comparison | Prefill Ratio / Delta | Decode Ratio / Delta | Peak VRAM Delta | `CUDA0` Buf Delta | Elapsed Delta |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **A100 Offload (`Arm 2 / Arm 1`)** | `3.69×` slower (`-72.9%`) | `1.46×` slower (`-31.6%`) | `-3,354.0 MiB` | `-3,456.00 MiB` | `+1.000s` |
| **L4 Offload (`Arm 4 / Arm 3`)** | `2.92×` slower (`-65.8%`) | `1.26×` slower (`-20.4%`) | `-3,352.0 MiB` | `-3,456.00 MiB` | `+0.995s` |
| **Scaling at `n=0` (`A100 / L4`)** | `1.36×` (L4 = `73.6%` of A100) | `1.91×` (L4 = `52.3%` of A100) | `-268.0 MiB` | `0.00 MiB` | `+1.130s` |
| **Scaling at `n=8` (`A100 / L4`)** | `1.08×` (L4 = `92.7%` of A100) | `1.64×` (L4 = `60.9%` of A100) | `-266.0 MiB` | `0.00 MiB` | `+1.125s` |

### L4 Host RAM & Page-Cache Telemetry (`m7_l4_host_telemetry.json`)

* **Host totals:** `52.958 GiB` RAM, `0.0 GiB` swap, `23,034.0 MiB` L4 VRAM (`22,563 MiB` reported by `llama_devices.txt`). Disk free: `252.95 GB → 218.77 GB`.
* **Page cache state:** `Cached=2.559 GiB` before shard download → **`Cached=47.475 GiB`** after download (`warm_cache_likely=true` for both Arm 3 and Arm 4).
* **Arm 3 (`n=0`):** `min_host_mem_avail_gib=48.61` (`after_requests=48.798 GiB`), `proc_read_bytes=368,451,584 B` (`368.45 MB`), `page_cache_delta_ready_minus_before_gib=+0.286`.
* **Arm 4 (`n=8`):** `min_host_mem_avail_gib=48.74` (`after_requests=48.742 GiB`), `proc_read_bytes=4,706,304 B` (`4.71 MB`), `page_cache_delta_ready_minus_before_gib=+0.033`.
* **A100 host RAM (context):** `83.474 GiB` total, `0.0 GiB` swap; `min_host_mem_avail_gib=78.93` (Arm 1) and `78.88` (Arm 2).

### Pre-Registered Predictions (P1–P4) Scorecard

| ID | Pre-Registered Expectation | Observed Result | Status |
| :--- | :--- | :--- | :--- |
| **P1** | Prefill penalty (`n=8` vs `0`) exceeds decode penalty on both GPUs (host-resident MoE hurts prefill disproportionately) | A100: **`3.69×` vs `1.46×`**; L4: **`2.92×` vs `1.26×`** | **PASS** |
| **P2** | `n=8` reduces VRAM by `~3.456 GiB` (`3,456 MiB`) matching `8 × 432 MiB` GGUF expert geometry | `CUDA0` buf **`-3,456.00 MiB`** on both GPUs; peak VRAM `-3,354.0` (A100) / `-3,352.0` (L4) | **PASS** |
| **P3** | L4 `--n-cpu-moe 0` (Arm 3) fits in 24GB VRAM, or falls back cleanly to 3-arm matrix | Arm 3 **passed** (`20,458.0 MiB` peak VRAM, `2,106.0 MiB` free at end of requests; `clean_3_arm_fallback=false`) | **PASS** |
| **P4** | L4 narrows the gap to A100 under `n=8` (CPU-side MoE becomes shared bottleneck) | A100/L4 narrows **`1.36× → 1.08×`** prefill and **`1.91× → 1.64×`** decode; L4 leads cost efficiency **`3.0×–3.5×`** (`34.31` vs `11.35` decode tok/s per CU/hr at `n=0`) | **PASS** |

## 4. Honest Caveats & Evidence Boundaries

* **Warm page cache on L4:** `Cached=47.475 GiB` after fresh Hugging Face shard download means both L4 arms ran with warm OS page cache (`proc_read_bytes` = `368.45 MB` Arm 3, `4.71 MB` Arm 4). Do **not** generalize these load times or I/O numbers to cold-disk or low-RAM hosts.
* **`use_mmap=True` enabled across all 4 arms:** Upstream `llama.cpp` emitted `tensor overrides to CPU are used with mmap enabled - consider using --load-mode none for better performance` in both Arm 2 and Arm 4. `--load-mode none` remains an untested follow-up optimization.
* **Per-tensor override logging nuance:** At default verbosity, `llama.cpp` hides per-tensor CPU override lines because they emit only at `LLAMA_LOG_DEBUG` (`src/llama-model-loader.cpp:1409`). In M7, `--verbose` (`verbosity=2147483647`) captured all `24` `CUDA_Host` override lines in `m7_a100_placement.json` and `m7_l4_placement.json`; preserve the distinction between *requested* vs *verified* placement for any non-verbose prior runs (e.g., M2).
* **Single prompt / short context:** Results cover one deterministic prompt (`74` input / `128` output tokens, `n_ctx=4096`, `n_parallel=1`). Do not extrapolate throughput directly to long-context (`>4K`), high-concurrency, or reasoning-enabled workloads.
* **`M7b` deferred:** Optional `Q8_0` on L4 was not run in this session.
* **No hardware-counter bandwidth data:** M6 `8.09 GiB/s` prefill and `755.3 GiB/s` decode rates remain explicitly tagged `[HYPOTHESIS]`.
* **Plan v2 housekeeping items for Codex:**
  1. Update stale `"M4 results review"` headings in `AGENTS.md` and `docs/PROJECT_PLAN.md`.
  2. Fix Section 7 M2/M3 conflation in the repo's Phase 2 plan document so M2 (`74-tok`, A100-40GB) and M3 (`299-tok`, A100-80GB) remain strictly separated.

## 5. Action Checklist for Codex & Contributor Attribution

### Action Checklist (Results PR + M8 Report/Walkthrough)

* \[ \] **Verify checksums independently** against all three Drive folders (`m5_m6`: 4/4, `m7_a100`: 10/10, `m7_l4`: 11/11).
* \[ \] **Ingest compact verified artifacts** into a new Results PR (do not commit raw multi-MB logs): M5/M6 CSVs & JSON, M7 repeat CSVs, `summary.json` files, placement summaries, and L4 host telemetry.
* \[ \] **Update repo docs** (Results PR): fix stale `"M4 results review"` headings in `AGENTS.md` / `docs/PROJECT_PLAN.md` and separate M2 vs M3 in Phase 2 plan Section 7.
* \[ \] **Author M8 report & walkthrough:** lead with the complete 2×2 M7 table, the `3,456.00 MiB` exact geometry reconciliation, L4's **`34.31` vs `11.35` decode tok/s per CU/hr** cost advantage, and the warm-cache / `use_mmap=True` / single-prompt caveats. Keep `[HYPOTHESIS]` labels intact.
* \[ \] **Leave `M7b` clearly marked deferred** unless Russell explicitly approves a new CU budget for `Q8_0` on L4.

### Contributor Attribution

* **Russell:** Project Owner & Colab Operator (budget approval, runtime launches, Drive evidence curation).
* **Gemini:** Colab Execution Agent (M5/M6 CPU run, M7 A100 Arms 1–2, M7 L4 Arms 3–4, telemetry & checksum bundling, this handoff).
* **Codex:** Independent Verifier, Results PR Author, & M8 Story/Walkthrough Writer.
* **ChatGPT:** Earlier Phase 1/2 Planner.