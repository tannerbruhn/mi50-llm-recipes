# Qwen3.8-27B (`W3P2-g64`, `3.25 bpw` + MTP) on MI50 32 GB

Flagship high-intelligence dense hybrid (Gated DeltaNet + GQA) recipe for a single AMD Radeon Instinct MI50 32 GB (`gfx906`): **`41.2 t/s` raw** and **`56.8 t/s` with MTP depth-3** in just **`16.06 GB`** — leaving ~15 GB of HBM2 free for long context.

- **Weights (Hugging Face):** [`tanman24/Qwen3.8-27B-W3P2-GGUF`](https://huggingface.co/tanman24/Qwen3.8-27B-W3P2-GGUF)
- **File:** `Qwen3.8-27B-w3p2-g64.gguf` (`16,056,478,688` bytes / `14.95 GiB`)
- **Base model:** `Qwen/Qwen3.8-27B` (Apache-2.0)
- **Format:** `3.25 bpw` `W3P2-g64` across 344 `IQ4_NL` tensors (full-attention, GDN `in_proj`, and FFN) + preserved `Q5_K` `ssm_out` (48) + `Q4_1` early `ffn_down` (8) + `Q6_K` `output.weight` + `blk.64` MTP (`Q4_0` + `Q8_0` `eh_proj`). See [docs/FORMAT.md](../docs/FORMAT.md).

---

## Quality (`llama-perplexity --kl-divergence` vs FP16 Reference)

Calibrated with 128 × 2048 mixed windows using layer-by-layer FP32 Cholesky GPTQ into the optimal 8-level Gaussian subset of `IQ4_NL` (`idx=[1,3,5,7,9,11,13,15]`) with per-64 shared `fp16` scales:

| Dataset | Base Reference PPL | `W3P2-g64` (`3.25 bpw`) PPL | Mean KLD | Same Top-1 |
|---|---:|---:|---:|---:|
| **WikiText-2** | `6.551` | **`7.056`** | **`0.0749`** | **`88.78%`** |
| **Non-Wiki** | `3.398` | **`3.639`** | **`0.1655`** | **`86.02%`** |

Because every `W3P2-g64` tensor is valid standard `IQ4_NL`, this GGUF runs unmodified on stock `llama.cpp` (CUDA, ROCm, Vulkan, CPU) and automatically activates the 3-bit planar `v_perm_b32` fast path in `t24-llama` with bit-for-bit identical greedy output.

---

## Measured Speed (MI50 32 GB, `200 W / -50 mV`, `q4_0` KV, FlashAttention On)

| Benchmark | Stock `llama.cpp` (`Q4_0`) | `sixvolts/furnace` (`Q4_0`) | `t24-llama` (`Q4_0`) | **`t24-llama` (`W3P2-g64`)** | Gain vs Stock | Gain vs `furnace` |
|---|---:|---:|---:|---:|---:|---:|
| `tg128 @ d0` | `27.3 t/s` | `35.1 t/s` | `37.6 t/s` | **`41.24 ± 0.10 t/s`** | **`+51.1%`** | **`+17.5%`** |
| `tg128 @ d8192` | — | — | `37.0 t/s` | **`40.15 t/s`** | — | — |
| `tg128 @ d32768` | — | — | `35.4 t/s` | **`38.22 t/s`** | — | — |
| `pp512 @ d0` | — | — | `330 t/s` | **`260 t/s`** | — | — |
| `ub=8` verify (`pp64`) | — | — | `155 t/s` | **`148 t/s`** | — | — |
| **`llama-server -c 16384` code (MTP d3)** | — | — | — | **`56.8 t/s`** | — | — |

- Compared to our own `t24-llama` running `Q4_0` (`4.50 bpw`), `W3P2-g64` (`3.25 bpw`) delivers **`+8.5%` faster decode** at every context depth while drawing less power and running `-4 °C` cooler on HBM2 (`80 °C` vs `84 °C` at `225 W`).
- **Power cap note:** On a `150 W` cap, `27B` throttles `SCLK` down to `~1,280 MHz` (`35.5 t/s`). Lifting the cap to `200 W / -50 mV` un-throttles the `v_perm_b32` unpack and unlocks the full `41.2 t/s` raw / `56.8 t/s` MTP speed.

---

## Run

```bash
huggingface-cli download tanman24/Qwen3.8-27B-W3P2-GGUF \
  Qwen3.8-27B-w3p2-g64.gguf --local-dir ./models

MODEL=./models/Qwen3.8-27B-w3p2-g64.gguf ./qwen3.8-27b/serve.sh
```

Environment overrides for `serve.sh`:
- `CTX=16384` (plenty of VRAM headroom to raise to `32768` or `65536` on a 32 GB MI50)
- `MTP=1` (`--spec-type draft-mtp --draft-max 3`; set `MTP=0` for raw single-token decode)
- `NO_MMAP=0` (set `NO_MMAP=1` if your host has `<= 16 GB` RAM)
- `HOST=0.0.0.0`, `PORT=8080`, `T24_LLAMA_DIR=$HOME/t24-llama`, `THEROCK_VENV=$HOME/therock-venv`

## Reproduce Benchmarks

```bash
MODEL=./models/Qwen3.8-27B-w3p2-g64.gguf ./qwen3.8-27b/bench.sh
```
