| mechanism | pairs_per_head | scored_pairs_per_head | positions_per_query_max | kv_cache_bytes_fp32 | mask_bytes_bool | kv_buffer_bytes_fp32 | total_pairs | reachable_offsets_dilated | state_floats_per_head | state_bytes_per_layer_fp32 | note | attended_pairs_per_head |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | 32896 | 32896 | 256 | 262144 | nan | nan | nan | nan | nan | nan | nan | nan |
| window | 14368 | nan | 64 | nan | 65536 | 65536 | nan | nan | nan | nan | nan | nan |
| dilated | [14368, 14368, 8320, 8320] | nan | 64 | nan | 262144 | nan | 45376 | 0..252 step 4 | nan | nan | nan | nan |
| linear | 32896 | nan | nan | nan | nan | nan | nan | nan | 1056 | 16896 | state replaces the KV cache; chunked training materialises per-chunk prefix states (T/chunk x d x d per head) | nan |
| topk | nan | 32896 | 64 | nan | nan | nan | nan | nan | nan | nan | all causal scores are computed before selection; cost stays quadratic | 14368 |
