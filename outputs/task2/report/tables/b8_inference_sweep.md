| kind | T | B | H | d | dtype | unit | peak_allocated_incremental | materialized | status | median_ms |
|---|---|---|---|---|---|---|---|---|---|---|
| dense | 256 | 4 | 4 | 32 | float32 | ms | 525312 | fused SDPA causal | ok | 0.1922 |
| window_mask | 256 | 4 | 4 | 32 | float32 | ms | 852992 | dense bool mask 256x256 | ok | 0.4098 |
| dilated_mask | 256 | 4 | 4 | 32 | float32 | ms | 1836032 | dense bool mask 4x256x256 | ok | 0.5383 |
| linear_chunked | 256 | 4 | 4 | 32 | float32 | ms | 4227072 | chunk prefix states 4x32x32 per head | ok | 1.106 |
| topk | 256 | 4 | 4 | 32 | float32 | ms | 10551296 | full score matrix 256x256 per head before selection | ok | 1.46 |
| dense | 1024 | 4 | 4 | 32 | float32 | ms | 2098176 | fused SDPA causal | ok | 1.546 |
| window_mask | 1024 | 4 | 4 | 32 | float32 | ms | 10502144 | dense bool mask 1024x1024 | ok | 3.036 |
| dilated_mask | 1024 | 4 | 4 | 32 | float32 | ms | 23069696 | dense bool mask 4x1024x1024 | ok | 3.551 |
| linear_chunked | 1024 | 4 | 4 | 32 | float32 | ms | 16859136 | chunk prefix states 16x32x32 per head | ok | 0.8595 |
| topk | 1024 | 4 | 4 | 32 | float32 | ms | 156237824 | full score matrix 1024x1024 per head before selection | ok | 13.39 |
| dense | 4096 | 4 | 4 | 32 | float32 | ms | 8389632 | fused SDPA causal | ok | 9.692 |
| window_mask | 4096 | 4 | 4 | 32 | float32 | ms | 167837696 | dense bool mask 4096x4096 | ok | 22.41 |
| dilated_mask | 4096 | 4 | 4 | 32 | float32 | ms | 343933952 | dense bool mask 4x4096x4096 | ok | 28 |
| linear_chunked | 4096 | 4 | 4 | 32 | float32 | ms | 67387392 | chunk prefix states 64x32x32 per head | ok | 1.5 |
| topk | 4096 | 4 | 4 | 32 | float32 | ms | 2449473536 | full score matrix 4096x4096 per head before selection | ok | 122.1 |
| dense | 8192 | 4 | 4 | 32 | float32 | ms | 16778240 | fused SDPA causal | ok | 36.8 |
| window_mask | 8192 | 4 | 4 | 32 | float32 | ms | 671219712 | dense bool mask 8192x8192 | ok | 91.38 |
| dilated_mask | 8192 | 4 | 4 | 32 | float32 | ms | 1358955520 | dense bool mask 4x8192x8192 | ok | 113.4 |
| linear_chunked | 8192 | 4 | 4 | 32 | float32 | ms | 134758400 | chunk prefix states 128x32x32 per head | ok | 3.437 |
| topk | 8192 | 4 | 4 | 32 | float32 | ms | 9764339712 | full score matrix 8192x8192 per head before selection | ok | 469.2 |
