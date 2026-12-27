# Qwen3.8-27B (`GPTQ-Q6_K`, `6.67 bpw` + MTP) on MI50 32 GB

High-precision dense hybrid (Gated DeltaNet + GQA) recipe tuned for a single 32 GB AMD Radeon Instinct MI50 (`gfx906`): pure **`Q6_K` + `Q8_0`** (zero `Q5_K`/`Q4_K`/`IQ4` downgrades) with 64-layer FP32 Hessian GPTQ and `blk.64` MTP preserved — achieving **Q8_0-parity quality** (`0.00172` wiki KLD, `98.09%` top-1 agreement) while fitting up to **192k–235k context** in 32 GB HBM2 with lossless `q8_0` KV cache.

- **Weights (Hugging Face):** [`tanman24/Qwen3.8-27B-GPTQ-Q6_K-GGUF`](https://huggingface.co/tanman24/Qwen3.8-27B-GPTQ-Q6_K-GGUF)
- **File:** `Qwen3.8-27B-gptq-q6_k.gguf` (`22,800,494,816` bytes / `21.23 GiB`)
- **Base model:** `Qwen/Qwen3.8-27B` (Apache-2.0)
- **Format:** Pure `Q6_K` across all 320 dense linear projections (layers 0–63: `attn_q`, `attn_output`, fused `attn_qkv_gate`, `ssm_out`, `ffn_gate`, `ffn_up`, `ffn_down`) quantized via FP32 Cholesky GPTQ into exact GGML `block_q6_K` blocks (`16`-weight sub-blocks, `int8` sub-block scales + `fp16` superblock scale) + `Q8_0` for `output.weight`, `attn_k`, `attn_v`, `ssm_beta_alpha`, and `blk.64.nextn.eh_proj` + `blk.64` MTP head included.

---

## Quality (`llama-perplexity --kl-divergence` vs `Q8_0` Reference)

Calibrated with `128 × 2048` mixed Wiki/C4/code windows using layer-by-layer FP32 Cholesky GPTQ (`act-order`, `1%` damping, MSE scale grid search over the exact `Q6_K` lattice; `linear_attn.out_proj` columns pre-permuted to match GGUF V-head ordering before forming 256-weight superblocks):

| Quant (`Qwen3.8-27B`) | Wiki PPL | Wiki Mean KLD | Wiki 99.9% KLD | Wiki Same Top-1 | Non-Wiki PPL | Non-Wiki Mean KLD | Non-Wiki Same Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Q8_0` reference | `6.551` | — | — | — | `3.398` | — | — |
| `W3P2-g64` (`3.25 bpw`, `14.95 GiB`) | `7.056` | `0.0749` | — | `88.78%` | `3.639` | `0.1655` | `86.02%` |
| Plain pure `Q6_K` (RTN, `21.23 GiB`) | `6.519` | `0.002627` | `0.1246` | `97.78%` | `3.408` | `0.004931` | `97.17%` |
| **`GPTQ-Q6_K` (`6.67 bpw`, `21.23 GiB`)** | **`6.554`** | **`0.001723`** (**`-34%`**) | **`0.0698`** (**`-44%`**) | **`98.09%`** | **`3.407`** | **`0.002930`** (**`-41%`**) | **`97.83%`** |

Because every tensor is standard `GGML_TYPE_Q6_K` / `GGML_TYPE_Q8_0`, this GGUF runs unmodified on stock `llama.cpp` (CUDA, ROCm, Vulkan, Metal, CPU) and hits `t24-llama`'s custom `gfx906` `q8_repack` `Q6_K` / `Q8_0` kernels automatically.

---

## Measured Speed (MI50 32 GB, `200 W / -50 mV`, FlashAttention On)

Measured with `t24-llama` (`-ngl 99 -fa 1 -lm none`), comparing `q8_0` KV vs `q4_0` KV:

| Benchmark | `t24-llama` (`q8_0` KV) | `t24-llama` (`q4_0` KV) |
|---|---:|---:|
| `pp512 @ d0` | **`270.97 ± 0.53 t/s`** | `269.53 ± 0.95 t/s` |
| `pp512 @ d8192` | **`247.31 ± 0.25 t/s`** | `246.76 ± 0.31 t/s` |
| `pp512 @ d32768` | **`197.92 ± 0.17 t/s`** | `197.34 ± 0.14 t/s` |
| `tg128 @ d0` (raw) | **`26.30 ± 0.01 t/s`** | `26.24 ± 0.02 t/s` |
| `tg128 @ d8192` (raw) | **`25.49 ± 0.02 t/s`** | `25.56 ± 0.01 t/s` |
| `tg128 @ d32768` (raw) | **`24.47 ± 0.04 t/s`** | `24.58 ± 0.03 t/s` |
| **`llama-server` w/ MTP d3** | **`~50.5–51.5 t/s`** *(94.9% acc)* | — |

- **`q8_0` KV is essentially free:** decode and prefill speeds match `q4_0` KV within noise, and at `21.23 GiB` weights a 32 GB MI50 still fits **`196,608` (192k) context** (`30.2 / 32.8 GiB`, `2.5 GiB` free; max `--fit` `235k`).
- **Choosing between `qwen3.8-27b` (`W3P2-g64`) and `qwen3.8-27b-q6` (`GPTQ-Q6_K`):** use `GPTQ-Q6_K` for maximum coding/reasoning accuracy (near-lossless vs `Q8_0`); use `W3P2-g64` when you want ~35–55% faster decode or full `262k` context with extra headroom.

---

## Run

```bash
huggingface-cli download tanman24/Qwen3.8-27B-GPTQ-Q6_K-GGUF \
  Qwen3.8-27B-gptq-q6_k.gguf --local-dir ./models

MODEL=./models/Qwen3.8-27B-gptq-q6_k.gguf ./qwen3.8-27b-q6/serve.sh
```

Environment overrides for `serve.sh`:
- `CTX=65536` (fits cleanly up to `196608` on a dedicated 32 GB MI50 with `q8_0` KV)
- `MTP=1` (`--spec-type draft-mtp --spec-draft-n-max 3`; set `MTP=0` for raw single-token decode)
- `LOAD_MODE=none` (passes `--load-mode none`, recommended on 16–32 GB host RAM systems)
- `HOST=0.0.0.0`, `PORT=8080`, `T24_LLAMA_DIR=$HOME/t24-llama`, `THEROCK_VENV=$HOME/therock-venv`

## Reproduce Benchmarks

```bash
MODEL=./models/Qwen3.8-27B-gptq-q6_k.gguf ./qwen3.8-27b-q6/bench.sh
```
