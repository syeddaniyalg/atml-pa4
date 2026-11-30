| dtype | L | method | status | out_max_abs | out_rel | out_rel_fp64 | grad_q_rel | grad_k_rel | grad_v_rel | causality |
|---|---|---|---|---|---|---|---|---|---|---|
| float16 | 256 | dense | ok | 0.001721 | 0.0004163 | 0.0004163 | 0.0004813 | 0.0004848 | 0.0004197 | 0 |
| float16 | 256 | tiled_128 | ok | 0.0008836 | 0.0001968 | 0.0001968 | 0.0002288 | 0.0002275 | 0.0002062 | 0 |
| float16 | 256 | sdpa_default | ok | 0.0008836 | 0.0002407 | 0.0002407 | 0.0003758 | 0.0003708 | 0.0002817 | 0 |
| float16 | 256 | sdpa_flash_attention | unsupported |  |  |  |  |  |  |  |
| float16 | 256 | sdpa_efficient_attention | ok | 0.0008836 | 0.0002407 | 0.0002407 | 0.0003758 | 0.0003708 | 0.0002817 | 0 |
| float16 | 256 | sdpa_math | ok | 0.0008836 | 0.0001968 | 0.0001968 | 0.0002074 | 0.0002075 | 0.0002062 | 0 |
| float16 | 256 | sdpa_cudnn_attention | unsupported |  |  |  |  |  |  |  |
| float32 | 256 | dense | ok | 0 | 0 | 2.489e-07 | 0 | 0 | 0 | 0 |
| float32 | 256 | tiled_128 | ok | 4.768e-07 | 1.874e-07 | 2.412e-07 | 2.82e-07 | 3.916e-07 | 3.497e-07 | 0 |
| float32 | 256 | sdpa_default | ok | 5.662e-07 | 2.116e-07 | 2.555e-07 | 3.313e-07 | 4.261e-07 | 3.944e-07 | 0 |
| float32 | 256 | sdpa_flash_attention | unsupported |  |  |  |  |  |  |  |
| float32 | 256 | sdpa_efficient_attention | ok | 5.662e-07 | 2.116e-07 | 2.555e-07 | 3.313e-07 | 4.261e-07 | 3.944e-07 | 0 |
| float32 | 256 | sdpa_math | ok | 5.364e-07 | 1.693e-07 | 2.569e-07 | 3.056e-07 | 5.21e-07 | 2.065e-07 | 0 |
| float32 | 256 | sdpa_cudnn_attention | unsupported |  |  |  |  |  |  |  |
| float16 | 512 | dense | ok | 0.001355 | 0.0004265 | 0.0004265 | 0.0004914 | 0.0004919 | 0.0004304 | 0 |
| float16 | 512 | tiled_128 | ok | 0.000922 | 0.0002012 | 0.0002012 | 0.0002362 | 0.0002345 | 0.0002064 | 0 |
| float16 | 512 | sdpa_default | ok | 0.000922 | 0.0002486 | 0.0002486 | 0.000381 | 0.0003773 | 0.0002909 | 0 |
| float16 | 512 | sdpa_flash_attention | unsupported |  |  |  |  |  |  |  |
| float16 | 512 | sdpa_efficient_attention | ok | 0.000922 | 0.0002486 | 0.0002486 | 0.000381 | 0.0003773 | 0.0002909 | 0 |
| float16 | 512 | sdpa_math | ok | 0.000922 | 0.0002012 | 0.0002012 | 0.0002056 | 0.0002089 | 0.0002064 | 0 |
| float16 | 512 | sdpa_cudnn_attention | unsupported |  |  |  |  |  |  |  |
| float32 | 512 | dense | ok | 0 | 0 | 2.827e-07 | 0 | 0 | 0 | 0 |
| float32 | 512 | tiled_128 | ok | 5.364e-07 | 2.288e-07 | 2.599e-07 | 3.231e-07 | 5.541e-07 | 5.246e-07 | 0 |
| float32 | 512 | sdpa_default | ok | 5.96e-07 | 2.682e-07 | 2.903e-07 | 3.788e-07 | 5.783e-07 | 5.445e-07 | 0 |
| float32 | 512 | sdpa_flash_attention | unsupported |  |  |  |  |  |  |  |
| float32 | 512 | sdpa_efficient_attention | ok | 5.96e-07 | 2.682e-07 | 2.903e-07 | 3.787e-07 | 5.783e-07 | 5.445e-07 | 0 |
| float32 | 512 | sdpa_math | ok | 4.768e-07 | 1.835e-07 | 2.851e-07 | 3.601e-07 | 7.375e-07 | 2.305e-07 | 0 |
| float32 | 512 | sdpa_cudnn_attention | unsupported |  |  |  |  |  |  |  |
| float16 | 1024 | dense | ok | 0.001378 | 0.0004512 | 0.0004512 | 0.0005038 | 0.0005047 | 0.0004538 | 0 |
| float16 | 1024 | tiled_128 | ok | 0.0008559 | 0.0002005 | 0.0002005 | 0.0002383 | 0.0002347 | 0.0002062 | 0 |
| float16 | 1024 | sdpa_default | ok | 0.0008559 | 0.0002513 | 0.0002513 | 0.0003819 | 0.0003776 | 0.0002865 | 0 |
| float16 | 1024 | sdpa_flash_attention | unsupported |  |  |  |  |  |  |  |
| float16 | 1024 | sdpa_efficient_attention | ok | 0.0008559 | 0.0002513 | 0.0002513 | 0.0003819 | 0.0003776 | 0.0002865 | 0 |
| float16 | 1024 | sdpa_math | ok | 0.0008559 | 0.0002005 | 0.0002005 | 0.0002069 | 0.0002082 | 0.0002062 | 0 |
| float16 | 1024 | sdpa_cudnn_attention | unsupported |  |  |  |  |  |  |  |
| float32 | 1024 | dense | ok | 0 | 0 | 3.348e-07 | 0 | 0 | 0 | 0 |
| float32 | 1024 | tiled_128 | ok | 4.768e-07 | 2.87e-07 | 2.78e-07 | 3.847e-07 | 7.493e-07 | 7.593e-07 | 0 |
| float32 | 1024 | sdpa_default | ok | 9.537e-07 | 3.548e-07 | 3.423e-07 | 4.693e-07 | 7.628e-07 | 7.774e-07 | 0 |
| float32 | 1024 | sdpa_flash_attention | unsupported |  |  |  |  |  |  |  |
| float32 | 1024 | sdpa_efficient_attention | ok | 9.537e-07 | 3.548e-07 | 3.423e-07 | 4.695e-07 | 7.628e-07 | 7.774e-07 | 0 |
| float32 | 1024 | sdpa_math | ok | 3.576e-07 | 2.038e-07 | 3.391e-07 | 4.502e-07 | 1.015e-06 | 2.652e-07 | 0 |
| float32 | 1024 | sdpa_cudnn_attention | unsupported |  |  |  |  |  |  |  |
| float16 | 2048 | dense | ok | 0.001571 | 0.0004625 |  | 0.00052 | 0.0005228 | 0.0004631 | 0 |
| float16 | 2048 | tiled_128 | ok | 0.0009735 | 0.0002016 |  | 0.0002248 | 0.0002238 | 0.0002073 | 0 |
| float16 | 2048 | sdpa_default | ok | 0.0009797 | 0.0002518 |  | 0.000379 | 0.0003734 | 0.0002885 | 0 |
| float16 | 2048 | sdpa_flash_attention | unsupported |  |  |  |  |  |  |  |
| float16 | 2048 | sdpa_efficient_attention | ok | 0.0009797 | 0.0002518 |  | 0.000379 | 0.0003734 | 0.0002885 | 0 |
| float16 | 2048 | sdpa_math | ok | 0.0009735 | 0.0002016 |  | 0.0002066 | 0.0002078 | 0.0002073 | 0 |
| float16 | 2048 | sdpa_cudnn_attention | unsupported |  |  |  |  |  |  |  |
| float32 | 2048 | dense | ok | 0 | 0 |  | 0 | 0 | 0 | 0 |
| float32 | 2048 | tiled_128 | ok | 5.96e-07 | 3.608e-07 |  | 4.784e-07 | 1.07e-06 | 1.066e-06 | 0 |
| float32 | 2048 | sdpa_default | ok | 6.855e-07 | 4.665e-07 |  | 5.939e-07 | 1.08e-06 | 1.08e-06 | 0 |
| float32 | 2048 | sdpa_flash_attention | unsupported |  |  |  |  |  |  |  |
| float32 | 2048 | sdpa_efficient_attention | ok | 6.855e-07 | 4.665e-07 |  | 5.936e-07 | 1.08e-06 | 1.08e-06 | 0 |
| float32 | 2048 | sdpa_math | ok | 5.364e-07 | 2.234e-07 |  | 5.745e-07 | 1.471e-06 | 2.951e-07 | 0 |
| float32 | 2048 | sdpa_cudnn_attention | unsupported |  |  |  |  |  |  |  |
| float16 | 4096 | dense | ok | 0.00183 | 0.0004705 |  | 0.0005287 | 0.0005328 | 0.0004675 | 0 |
| float16 | 4096 | tiled_128 | ok | 0.0009053 | 0.0002015 |  | 0.0002182 | 0.0002184 | 0.0002047 | 0 |
| float16 | 4096 | sdpa_default | ok | 0.0009053 | 0.0002549 |  | 0.0003688 | 0.0003632 | 0.000284 | 0 |
| float16 | 4096 | sdpa_flash_attention | unsupported |  |  |  |  |  |  |  |
| float16 | 4096 | sdpa_efficient_attention | ok | 0.0009053 | 0.0002549 |  | 0.0003688 | 0.0003632 | 0.000284 | 0 |
| float16 | 4096 | sdpa_math | ok | 0.0009053 | 0.0002015 |  | 0.0002063 | 0.0002072 | 0.0002047 | 0 |
| float16 | 4096 | sdpa_cudnn_attention | unsupported |  |  |  |  |  |  |  |
| float32 | 4096 | dense | ok | 0 | 0 |  | 0 | 0 | 0 | 0 |
| float32 | 4096 | tiled_128 | ok | 5.96e-07 | 4.638e-07 |  | 5.911e-07 | 1.513e-06 | 1.503e-06 | 0 |
| float32 | 4096 | sdpa_default | ok | 6.557e-07 | 6.191e-07 |  | 7.402e-07 | 1.525e-06 | 1.513e-06 | 0 |
| float32 | 4096 | sdpa_flash_attention | unsupported |  |  |  |  |  |  |  |
| float32 | 4096 | sdpa_efficient_attention | ok | 6.557e-07 | 6.191e-07 |  | 7.407e-07 | 1.525e-06 | 1.513e-06 | 0 |
| float32 | 4096 | sdpa_math | ok | 4.768e-07 | 2.485e-07 |  | 7.325e-07 | 2.101e-06 | 3.359e-07 | 0 |
| float32 | 4096 | sdpa_cudnn_attention | unsupported |  |  |  |  |  |  |  |
| float16 | 8192 | dense | reference_oom |  |  |  |  |  |  |  |
| float16 | 8192 | tiled_128 | reference_oom |  |  |  |  |  |  |  |
| float16 | 8192 | sdpa_default | reference_oom |  |  |  |  |  |  |  |
| float16 | 8192 | sdpa_flash_attention | reference_oom |  |  |  |  |  |  |  |
| float16 | 8192 | sdpa_efficient_attention | reference_oom |  |  |  |  |  |  |  |
| float16 | 8192 | sdpa_math | reference_oom |  |  |  |  |  |  |  |
| float16 | 8192 | sdpa_cudnn_attention | reference_oom |  |  |  |  |  |  |  |
| float32 | 8192 | dense | reference_oom |  |  |  |  |  |  |  |
| float32 | 8192 | tiled_128 | reference_oom |  |  |  |  |  |  |  |
| float32 | 8192 | sdpa_default | reference_oom |  |  |  |  |  |  |  |
| float32 | 8192 | sdpa_flash_attention | reference_oom |  |  |  |  |  |  |  |
| float32 | 8192 | sdpa_efficient_attention | reference_oom |  |  |  |  |  |  |  |
| float32 | 8192 | sdpa_math | reference_oom |  |  |  |  |  |  |  |
| float32 | 8192 | sdpa_cudnn_attention | reference_oom |  |  |  |  |  |  |  |
