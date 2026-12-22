# M2 Transcripts · `m2_20261222T194723Z_731d00`

Plan SHA: `4d05225e8c628d112ddec77fa021152d40917208`

## Profile A · warmup #1
- `n_cpu_moe`: `0` | `port`: `8081` | `ok`: `True` | `finish_reason`: `length`
- `prompt_n`: `74` | `predicted_n`: `256` | `cached_tokens`: `0`
- `prefill_tps`: `140.23` | `decode_tps`: `104.78` | `wall_seconds`: `2.975`

1. Sparse mixture-of-experts routing is the gating mechanism that selects which subset of experts processes each token, producing a dynamic, token-dependent dispatch decision.
2. Expert weights are the actual parameter matrices—the learned feed-forward networks—that reside in GPU memory or on disk, constituting the bulk of a MoE model's storage footprint.
3. The two concepts differ because routing is a runtime control-flow choice, while expert weights are static data that must be loaded somewhere before they can be used.
4. A future token can activate a different expert because the router evaluates each token's hidden state independently, so contextual content determines which expert's weights are selected.
5. This means two tokens in the same sequence may be processed by entirely different sub-networks, unlike a dense model where every token traverses the same parameters.
6. CPU expert offloading moves inactive or infrequently accessed expert weight matrices from VRAM into system RAM, which directly reduces the GPU memory footprint.
7. However, when the router later selects an offloaded expert, those weights must be transferred back over the bus, introducing latency that can slow generation speed.
8. The trade-off is therefore between fitting a larger total parameter count in limited VRAM and paying a potential speed

## Profile A · measured #1
- `n_cpu_moe`: `0` | `port`: `8081` | `ok`: `True` | `finish_reason`: `length`
- `prompt_n`: `74` | `predicted_n`: `256` | `cached_tokens`: `0`
- `prefill_tps`: `494.45` | `decode_tps`: `106.75` | `wall_seconds`: `2.584`

1. Sparse mixture-of-experts routing is the gating mechanism that selects which subset of experts processes each token, producing a dynamic, token-dependent dispatch decision.
2. Expert weights are the actual parameter matrices—the learned feed-forward networks—that reside in GPU memory or on disk, constituting the bulk of a MoE model's storage footprint.
3. The two concepts differ because routing is a runtime control-flow choice, while expert weights are static data that must be loaded somewhere before they can be used.
4. A future token can activate a different expert because the router evaluates each token's hidden state independently, so contextual content determines which expert's weights are selected.
5. This means two tokens in the same sequence may be processed by entirely different sub-networks, unlike a dense model where every token traverses the same parameters.
6. CPU expert offloading moves inactive or infrequently accessed expert weight matrices from VRAM into system RAM, which directly reduces the GPU memory footprint.
7. However, when the router later selects an offloaded expert, those weights must be transferred back over the bus, introducing latency that can slow generation speed.
8. The trade-off is therefore between fitting a larger total parameter count in limited VRAM and paying a potential speed

## Profile A · measured #2
- `n_cpu_moe`: `0` | `port`: `8081` | `ok`: `True` | `finish_reason`: `length`
- `prompt_n`: `74` | `predicted_n`: `256` | `cached_tokens`: `0`
- `prefill_tps`: `471.15` | `decode_tps`: `106.39` | `wall_seconds`: `2.567`

1. Sparse mixture-of-experts routing is the gating mechanism that selects which subset of experts processes each token, producing a dynamic, token-dependent dispatch decision.
2. Expert weights are the actual parameter matrices—the learned feed-forward networks—that reside in GPU memory or on disk, constituting the bulk of a MoE model's storage footprint.
3. The two concepts differ because routing is a runtime control-flow choice, while expert weights are static data that must be loaded somewhere before they can be used.
4. A future token can activate a different expert because the router evaluates each token's hidden state independently, so contextual content determines which expert's weights are selected.
5. This means two tokens in the same sequence may be processed by entirely different sub-networks, unlike a dense model where every token traverses the same parameters.
6. CPU expert offloading moves inactive or infrequently accessed expert weight matrices from VRAM into system RAM, which directly reduces the GPU memory footprint.
7. However, when the router later selects an offloaded expert, those weights must be transferred back over the bus, introducing latency that can slow generation speed.
8. The trade-off is therefore between fitting a larger total parameter count in limited VRAM and paying a potential speed

## Profile A · measured #3
- `n_cpu_moe`: `0` | `port`: `8081` | `ok`: `True` | `finish_reason`: `length`
- `prompt_n`: `74` | `predicted_n`: `256` | `cached_tokens`: `0`
- `prefill_tps`: `474.83` | `decode_tps`: `106.74` | `wall_seconds`: `2.558`

1. Sparse mixture-of-experts routing is the gating mechanism that selects which subset of experts processes each token, producing a dynamic, token-dependent dispatch decision.
2. Expert weights are the actual parameter matrices—the learned feed-forward networks—that reside in GPU memory or on disk, constituting the bulk of a MoE model's storage footprint.
3. The two concepts differ because routing is a runtime control-flow choice, while expert weights are static data that must be loaded somewhere before they can be used.
4. A future token can activate a different expert because the router evaluates each token's hidden state independently, so contextual content determines which expert's weights are selected.
5. This means two tokens in the same sequence may be processed by entirely different sub-networks, unlike a dense model where every token traverses the same parameters.
6. CPU expert offloading moves inactive or infrequently accessed expert weight matrices from VRAM into system RAM, which directly reduces the GPU memory footprint.
7. However, when the router later selects an offloaded expert, those weights must be transferred back over the bus, introducing latency that can slow generation speed.
8. The trade-off is therefore between fitting a larger total parameter count in limited VRAM and paying a potential speed

## Profile B · warmup #1
- `n_cpu_moe`: `8` | `port`: `8081` | `ok`: `True` | `finish_reason`: `stop`
- `prompt_n`: `74` | `predicted_n`: `223` | `cached_tokens`: `0`
- `prefill_tps`: `84.45` | `decode_tps`: `66.74` | `wall_seconds`: `4.221`

1. Sparse mixture-of-experts routing is the gating mechanism that selects which subset of experts processes each token, rather than activating all of them.
2. Expert weights are the actual learned parameter matrices stored in memory, representing each expert's knowledge and transformations.
3. Routing is a dynamic, per-token decision, while weight storage is a static allocation that persists regardless of which experts are active.
4. Because routing depends on the specific input, a future token with different contextual features can activate an entirely different combination of experts.
5. This means the model's computational path varies token by token, unlike dense models where every token traverses the same parameters.
6. CPU expert offloading moves some expert weight matrices from GPU VRAM into system RAM, freeing GPU memory for other uses.
7. However, when a token routes to an offloaded expert, the weights must be transferred over the bus before computation can proceed.
8. That transfer latency can reduce generation speed, since the GPU may stall waiting for data that would have been immediately available had the weights remained in VRAM.

## Profile B · measured #1
- `n_cpu_moe`: `8` | `port`: `8081` | `ok`: `True` | `finish_reason`: `stop`
- `prompt_n`: `74` | `predicted_n`: `223` | `cached_tokens`: `0`
- `prefill_tps`: `125.34` | `decode_tps`: `72.7` | `wall_seconds`: `3.694`

1. Sparse mixture-of-experts routing is the gating mechanism that selects which subset of experts processes each token, rather than activating all of them.
2. Expert weights are the actual learned parameter matrices stored in memory, representing each expert's knowledge and transformations.
3. Routing is a dynamic, per-token decision, while weight storage is a static allocation that persists regardless of which experts are active.
4. Because routing depends on the specific input, a future token with different contextual features can activate an entirely different combination of experts.
5. This means the model's computational path varies token by token, unlike dense models where every token traverses the same parameters.
6. CPU expert offloading moves some expert weight matrices from GPU VRAM into system RAM, freeing GPU memory for other uses.
7. However, when a token routes to an offloaded expert, the weights must be transferred over the bus before computation can proceed.
8. That transfer latency can reduce generation speed, since the GPU may stall waiting for data that would have been immediately available had the weights remained in VRAM.

## Profile B · measured #2
- `n_cpu_moe`: `8` | `port`: `8081` | `ok`: `True` | `finish_reason`: `stop`
- `prompt_n`: `74` | `predicted_n`: `223` | `cached_tokens`: `0`
- `prefill_tps`: `129.15` | `decode_tps`: `72.27` | `wall_seconds`: `3.663`

1. Sparse mixture-of-experts routing is the gating mechanism that selects which subset of experts processes each token, rather than activating all of them.
2. Expert weights are the actual learned parameter matrices stored in memory, representing each expert's knowledge and transformations.
3. Routing is a dynamic, per-token decision, while weight storage is a static allocation that persists regardless of which experts are active.
4. Because routing depends on the specific input, a future token with different contextual features can activate an entirely different combination of experts.
5. This means the model's computational path varies token by token, unlike dense models where every token traverses the same parameters.
6. CPU expert offloading moves some expert weight matrices from GPU VRAM into system RAM, freeing GPU memory for other uses.
7. However, when a token routes to an offloaded expert, the weights must be transferred over the bus before computation can proceed.
8. That transfer latency can reduce generation speed, since the GPU may stall waiting for data that would have been immediately available had the weights remained in VRAM.

## Profile B · measured #3
- `n_cpu_moe`: `8` | `port`: `8081` | `ok`: `True` | `finish_reason`: `stop`
- `prompt_n`: `74` | `predicted_n`: `223` | `cached_tokens`: `0`
- `prefill_tps`: `131.27` | `decode_tps`: `70.89` | `wall_seconds`: `3.713`

1. Sparse mixture-of-experts routing is the gating mechanism that selects which subset of experts processes each token, rather than activating all of them.
2. Expert weights are the actual learned parameter matrices stored in memory, representing each expert's knowledge and transformations.
3. Routing is a dynamic, per-token decision, while weight storage is a static allocation that persists regardless of which experts are active.
4. Because routing depends on the specific input, a future token with different contextual features can activate an entirely different combination of experts.
5. This means the model's computational path varies token by token, unlike dense models where every token traverses the same parameters.
6. CPU expert offloading moves some expert weight matrices from GPU VRAM into system RAM, freeing GPU memory for other uses.
7. However, when a token routes to an offloaded expert, the weights must be transferred over the bus before computation can proceed.
8. That transfer latency can reduce generation speed, since the GPU may stall waiting for data that would have been immediately available had the weights remained in VRAM.
