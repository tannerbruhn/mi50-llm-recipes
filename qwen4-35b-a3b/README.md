# Qwen4-35B-A3B (`GPTQ-Q4_0` + MTP) on MI50 32 GB

Flagship fast MoE recipe for a single AMD Radeon Instinct MI50 32 GB (`gfx906`): **`100.9 t/s` raw** and **`130.9 t/s` with MTP depth-3** on a `31.95 GB` FP32 GPTQ `Q4_0` quant.

- **Weights (Hugging Face):** [`tanman24/Qwen4-35B-A3B-GPTQ-Q4_0-GGUF`](https://huggingface.co/tanman24/Qwen4-35B-A3B-GPTQ-Q4_0-GGUF)
- **File:** `Qwen4-35B-A3B-gptq-q4_0.gguf` (`31,954,874,432` bytes / `29.76 GiB`)
- **Base model:** `Qwen/Qwen4-35B-A3B` (Apache-2.0)
- **MTP layer:** `blk.40` included in-file (`Q4_0` experts/attention + `Q6_K` shared LM head)

---

## Why This Quant?

Standard round-to-nearest (RTN) `Q4_0` loses substantial quality on `Qwen4-35B-A3B`'s 256 routed experts. We quantized all 340 linear and MoE expert projections (including per-expert Hessians) with second-order FP32 Cholesky GPTQ (`64 × 2048` mixed calibration, `act-order`, `1%` damping, MSE clip search) directly into standard `GGML_TYPE_Q4_0` blocks:

| Quant (`Qwen4-35B-A3B`) | WikiText-2 PPL | Non-Wiki PPL | Torch Mean KLD vs BF16 | Top-1 Agreement vs BF16 |
|---|---:|---:|---:|---:|
| Stock RTN `Q4_0` | `7.780` | — | `0.1348` | — |
| **`Qwen4-35B-A3B-gptq-q4_0.gguf`** | **`7.399`** (`-0.381`) | **`4.388`** | **`0.0881`** (**`-35%`**) | **`87.82%`** |

Because it is 100% standard `Q4_0` GGUF, it runs on stock `llama.cpp`, CPU, Vulkan, and CUDA too — and hits peak HBM2 bandwidth on `t24-llama`.

---

## Measured Speed (MI50 32 GB, `200 W / -50 mV`, `q4_0` KV, FlashAttention On)

All three engines below run the **exact same GGUF file** (`Qwen4-35B-A3B-gptq-q4_0.gguf`):

| Benchmark | Stock `llama.cpp` | `sixvolts/furnace` | **`t24-llama`** | Gain vs Stock | Gain vs `furnace` |
|---|---:|---:|---:|---:|---:|
| `tg128 @ d0` | `59.52 t/s` | `34.89 t/s`* | **`100.87 ± 1.33 t/s`** | **`+69.5%`** | — |
| `tg128 @ d8192` | `58.92 t/s` | `67.77 t/s` | **`92.32 ± 0.29 t/s`** | **`+56.7%`** | **`+36.2%`** |
| `tg128 @ d32768` | — | — | **`86.34 ± 0.12 t/s`** | — | — |
| `pp512 @ d0` | `637.3 t/s` | `521.5 t/s` | **`775–879 t/s`** | **`+22–38%`** | **`+49–69%`** |
| `pp512 @ d8192` | `759.7 t/s` | `804.1 t/s` | **`778.7 t/s`** | `+2.5%` | `-3.2%` |
| `pp512 @ d32768` | — | — | **`703.8 t/s`** | — | — |
| `pp32 -ub 4` (MTP verify) | — | — | **`216.47 ± 7.01 t/s`** | — | — |
| `llama-server -c 16384` prose (raw, 256 tok) | — | — | **`105.37 t/s`** | — | — |
| `llama-server -c 16384` code (raw, 1024 tok) | — | — | **`104.76 t/s`** | — | — |
| **`llama-server -c 16384` code (MTP d3, 1024 tok)** | — | — | **`130.88 t/s`** *(72.3% acc)* | — | — |

*\*`furnace` hit a cold-cache / launch anomaly at `d0`; `d8192` (`67.77 t/s`) is the fair steady-state comparison.*

---

## Run

```bash
huggingface-cli download tanman24/Qwen4-35B-A3B-GPTQ-Q4_0-GGUF \
  Qwen4-35B-A3B-gptq-q4_0.gguf --local-dir ./models

MODEL=./models/Qwen4-35B-A3B-gptq-q4_0.gguf ./qwen4-35b-a3b/serve.sh
```

Environment overrides for `serve.sh`:
- `CTX=16384` (fits comfortably in 32 GB VRAM with `q4_0` KV; up to `32768` on a dedicated card)
- `MTP=1` (`--spec-type draft-mtp --draft-max 3`; set `MTP=0` for raw single-token decode)
- `NO_MMAP=1` (passes `--no-mmap`, strongly recommended on 16–32 GB host RAM systems)
- `HOST=0.0.0.0`, `PORT=8080`, `T24_LLAMA_DIR=$HOME/t24-llama`, `THEROCK_VENV=$HOME/therock-venv`

## Reproduce Benchmarks

```bash
MODEL=./models/Qwen4-35B-A3B-gptq-q4_0.gguf ./qwen4-35b-a3b/bench.sh
```
