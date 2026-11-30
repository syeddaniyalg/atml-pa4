| comparison | diff_pp | lo_pp | hi_pp | p | n_prompts |
|---|---|---|---|---|---|
| qa_evict - sink_recent | 65 | 57.78 | 71.67 | 0 | 180 |
| int4_channel_k - int4_token | 100 | 100 | 100 | 0 | 180 |
| hybrid - qa_evict | 1.111 | 0 | 2.778 | 0.263 | 180 |
| hybrid - int4_channel_k | -0.5556 | -1.667 | 0 | 0.736 | 180 |
| int4_channel_k - sink_recent | 66.67 | 59.44 | 73.33 | 0 | 180 |
| sink_recent - fp16 | -66.67 | -73.33 | -59.44 | 0 | 180 |
| qa_evict - fp16 | -1.667 | -3.889 | 0 | 0.104 | 180 |
| int4_token - fp16 | -100 | -100 | -100 | 0 | 180 |
| int4_channel_k - fp16 | 0 | 0 | 0 | 1 | 180 |
| hybrid - fp16 | -0.5556 | -1.667 | 0 | 0.736 | 180 |
