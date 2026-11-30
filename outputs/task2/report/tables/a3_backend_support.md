| method | dtype | forward | forward_backward |
|---|---|---|---|
| dense | float16 | ok | ok,oom |
| dense | float32 | ok | ok,oom |
| sdpa_cudnn_attention | float16 | unsupported | unsupported |
| sdpa_cudnn_attention | float32 | unsupported | unsupported |
| sdpa_default | float16 | ok | ok |
| sdpa_default | float32 | ok | ok |
| sdpa_efficient_attention | float16 | ok | ok |
| sdpa_efficient_attention | float32 | ok | ok |
| sdpa_flash_attention | float16 | unsupported | unsupported |
| sdpa_flash_attention | float32 | unsupported | unsupported |
| sdpa_math | float16 | ok | ok |
| sdpa_math | float32 | ok | ok |
| tiled_128 | float16 | ok | ok |
| tiled_128 | float32 | ok | ok |
