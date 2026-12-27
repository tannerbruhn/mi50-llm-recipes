# MI50 LLM Recipes (`gfx906`)

Turnkey recipes, hardware/power setup, and custom quantizations for running modern LLMs fast on a **€600 AMD Radeon Instinct MI50 32 GB** (`gfx906`, Vega 20, 1 TB/s HBM2).

Each model folder contains the exact weights, `llama-server` launch flags, benchmark script, and verified speed + quality numbers measured on a single MI50 32 GB.

## The MI50 project

Five repositories cover the stack — start in this repo if you are setting up a card:

| Repo | License | What it is |
|---|---|---|
| [`tannerbruhn/mi50-llm-recipes`](https://github.com/tannerbruhn/mi50-llm-recipes) *(this repo)* | MIT | Hardware, cooling, `200 W / -50 mV` power setup, TheRock ROCm install, engine build script, and per-model serve/bench scripts |
| [`tannerbruhn/t24-llama`](https://github.com/tannerbruhn/t24-llama) (`main`) | MIT | `llama.cpp` fork with `gfx906` weight repacking, `W3P2` 3-bit planar kernels, wave64 FlashAttention, and MoE/GDN decode fusions |
| [`tanman24/Qwen4-35B-A3B-GPTQ-Q4_0-GGUF`](https://huggingface.co/tanman24/Qwen4-35B-A3B-GPTQ-Q4_0-GGUF) | Apache-2.0 | `31.95 GB`, FP32 GPTQ `Q4_0` + MTP (`100.9 t/s` raw / `130.9 t/s` MTP); standard `Q4_0` GGUF, runs on stock `llama.cpp` and fastest on `t24-llama` |
| [`tanman24/Qwen3.8-27B-GPTQ-Q6_K-GGUF`](https://huggingface.co/tanman24/Qwen3.8-27B-GPTQ-Q6_K-GGUF) | Apache-2.0 | `22.80 GB`, pure `Q6_K` + `Q8_0` FP32 GPTQ + MTP (`26.3 t/s` raw / `~51 t/s` MTP, `q8_0` KV up to `192k` ctx); Q8_0-parity quality (`0.00172` wiki KLD, `98.1%` top-1) |
| [`tanman24/Qwen3.8-27B-W3P2-GGUF`](https://huggingface.co/tanman24/Qwen3.8-27B-W3P2-GGUF) | Apache-2.0 | `16.06 GB`, `W3P2-g64` (`3.25 bpw`) + MTP (`41.2 t/s` raw / `56.8 t/s` MTP); valid `IQ4_NL` GGUF, runs on stock `llama.cpp` and auto-accelerates on `t24-llama` |

Updates: [@t24_lab on X](https://x.com/t24_lab)

---

## Flagship Recipes (Single MI50 32 GB, `200 W / -50 mV`, `q4_0` KV)

| Recipe | Model | Quant & Size | Context | Stock `llama.cpp` | `sixvolts/furnace` | **`t24-llama` (raw)** | **`t24-llama` (MTP d3)** | Quality |
|---|---|---|---:|---:|---:|---:|---:|---|
| [qwen4-35b-a3b](qwen4-35b-a3b/) | **Qwen4-35B-A3B** (MoE, 3B active) | `GPTQ-Q4_0`, 31.95 GB ([HF](https://huggingface.co/tanman24/Qwen4-35B-A3B-GPTQ-Q4_0-GGUF)) | `16k` (fits `512k` `q8_0` KV) | `59.5 t/s` (`d0`) / `58.9` (`d8k`) | `67.8 t/s` (`d8k`) | **`100.9 t/s`** (`d0`) / **`92.3`** (`d8k`) / **`86.3`** (`d32k`) | **`130.9 t/s`** *(code, 72.3% acc)* | Wiki PPL `7.399` vs stock RTN `7.780` (**`-35%` KLD**) |
| [qwen3.8-27b-q6](qwen3.8-27b-q6/) | **Qwen3.8-27B** (Dense hybrid GDN) | `GPTQ-Q6_K` (`6.67 bpw`), 22.80 GB ([HF](https://huggingface.co/tanman24/Qwen3.8-27B-GPTQ-Q6_K-GGUF)) | `64k` (fits `192k` `q8_0` KV) | — | — | **`26.3 t/s`** (`d0`) / **`25.5`** (`d8k`) / **`24.5`** (`d32k`) | **`~51 t/s`** *(94.9% acc)* | Wiki PPL `6.554` *(base `6.551`)*, **`0.00172`** KLD (**`-34%`** vs RTN Q6_K), **`98.1%`** top-1 |
| [qwen3.8-27b](qwen3.8-27b/) | **Qwen3.8-27B** (Dense hybrid GDN) | `W3P2-g64` (`3.25 bpw`), 16.06 GB ([HF](https://huggingface.co/tanman24/Qwen3.8-27B-W3P2-GGUF)) | `16k` (fits `256k` `q8_0` KV) | `27.3 t/s` *(Q4_0)* | `35.1 t/s` *(Q4_0)* | **`41.2 t/s`** (`d0`) / **`40.2`** (`d8k`) / **`38.2`** (`d32k`) | **`56.8 t/s`** *(code)* | Wiki PPL `7.056` *(base `6.551`)*, **`88.8%`** top-1 |

- **Qwen4-35B-A3B:** Same GGUF file across all three engines — **`+69.5%`** over stock `llama.cpp` at `d0` and **`+36.2%`** over `sixvolts/furnace` at `d8192` purely from `t24-llama` engine optimizations, paired with FP32 GPTQ `Q4_0` weights that cut KL divergence by 35% over round-to-nearest `Q4_0`.
- **Qwen3.8-27B:** Combines `t24-llama` (`37.6 t/s` on `Q4_0`) with our `3.25 bpw` **`W3P2-g64`** 3-bit planar format (`41.2 t/s`, **`+51.1%`** over stock `llama.cpp` and **`+17.5%`** over `furnace`). Stored inside standard `IQ4_NL` GGUF tensors — zero custom GGUF enums, runs on stock `llama.cpp` too, and auto-accelerates on `t24-llama` (see [docs/FORMAT.md](docs/FORMAT.md)).

### Reference Setup ("Measured On")

- **GPU:** Single AMD Radeon Instinct MI50 32 GB (`gfx906`), 3D-printed shroud + Noctua server fan, RAM-only `-50 mV` AVFS undervolt + `200 W` power cap ([docs/hardware-and-power.md](docs/hardware-and-power.md))
- **OS & ROCm:** Ubuntu / Linux 7.0 (`pci=realloc amdgpu.ppfeaturemask=0xfff7ffff`), AMD TheRock ROCm `10.3.0a20261110` (`rocm-sdk-device-gfx906`)
- **Engine:** `t24-llama` (`main`), `-fa on -ctk q4_0 -ctv q4_0`
- **Host:** Single-socket DDR4 workstation (model runs 100% resident in 32 GB HBM2 VRAM — host RAM speed does not affect decode tok/s; pass `--no-mmap` on 16–32 GB hosts to avoid page-cache thrashing on load).

---

## Quick Start

### 1. Install AMD TheRock ROCm (`gfx906`)

Distro ROCm packages drop `gfx906` `rocBLAS` / device libraries. Install TheRock into an isolated Python venv:

```bash
./setup/install-therock.sh
```

### 2. Build `t24-llama`

```bash
./setup/build-engine.sh
```

### 3. Configure MI50 Power & Cooling (Recommended)

An MI50 is a passive server card — **it requires active airflow through a shroud**. For the sweet spot of sustained clocks and thermals (`200 W` cap + `-50 mV` RAM-only undervolt), follow [docs/hardware-and-power.md](docs/hardware-and-power.md) and install the `setup/gpu-power` systemd unit.

### 4. Download & Serve a Model

**Qwen4-35B-A3B (`100.9 t/s` raw / `130.9 t/s` MTP d3):**

```bash
huggingface-cli download tanman24/Qwen4-35B-A3B-GPTQ-Q4_0-GGUF \
  Qwen4-35B-A3B-gptq-q4_0.gguf --local-dir ./models

MODEL=./models/Qwen4-35B-A3B-gptq-q4_0.gguf ./qwen4-35b-a3b/serve.sh
```

**Qwen3.8-27B `GPTQ-Q6_K` (`26.3 t/s` raw / `~51 t/s` MTP d3, Q8_0-parity quality):**

```bash
huggingface-cli download tanman24/Qwen3.8-27B-GPTQ-Q6_K-GGUF \
  Qwen3.8-27B-gptq-q6_k.gguf --local-dir ./models

MODEL=./models/Qwen3.8-27B-gptq-q6_k.gguf ./qwen3.8-27b-q6/serve.sh
```

**Qwen3.8-27B `W3P2-g64` (`41.2 t/s` raw / `56.8 t/s` MTP d3, fastest 27B):**

```bash
huggingface-cli download tanman24/Qwen3.8-27B-W3P2-GGUF \
  Qwen3.8-27B-w3p2-g64.gguf --local-dir ./models

MODEL=./models/Qwen3.8-27B-w3p2-g64.gguf ./qwen3.8-27b/serve.sh
```

Both launch an OpenAI-compatible `llama-server` on `http://0.0.0.0:8080` with FlashAttention, `q4_0` KV cache, `16384` context, and MTP depth-3 speculative decoding enabled.

---

## Repository Layout

```text
mi50-llm-recipes/
├── docs/
│   ├── FORMAT.md               # W3P2-g64 3-bit planar weight format specification
│   └── hardware-and-power.md   # MI50 BIOS, cooling, kernel flags, 200 W / -50 mV undervolt
├── setup/
│   ├── install-therock.sh      # AMD TheRock ROCm gfx906 venv installer
│   ├── build-engine.sh         # Clone and CMake build t24-llama for gfx906
│   ├── gpu-power               # RAM-only pp_table AVFS undervolt + power1_cap script
│   ├── gpu-power.default       # /etc/default/gpu-power config (200 W / -50 mV)
│   └── gpu-power.service       # systemd unit for boot-time power/undervolt config
├── qwen4-35b-a3b/
│   ├── README.md               # Full benchmarks, GPTQ vs RTN quality, VRAM & flags
│   ├── serve.sh                # Turnkey llama-server launcher (MTP d3)
│   └── bench.sh                # Reproducible llama-bench sweep (d0/d8k/d32k/ub=4)
├── qwen3.8-27b-q6/
│   ├── README.md               # Full benchmarks, GPTQ-Q6_K vs RTN Q6_K KLD, VRAM & flags
│   ├── serve.sh                # Turnkey llama-server launcher (q8_0 KV, MTP d3)
│   └── bench.sh                # Reproducible llama-bench sweep (d0/d8k/d32k)
└── qwen3.8-27b/
    ├── README.md               # Full benchmarks, W3P2-g64 quality, VRAM & flags
    ├── serve.sh                # Turnkey llama-server launcher (MTP d3)
    └── bench.sh                # Reproducible llama-bench sweep (d0/d8k/d32k/ub=8)
```

---

## Licenses & Credits

- **Scripts, configs, and docs in this repository:** [MIT License](LICENSE)
- **Inference engine ([`t24-llama`](https://github.com/tannerbruhn/t24-llama)):** MIT License (fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp); initial `q8_repack` port adapted from `kinchahoy/llama-of-vega.cpp`, MIT)
- **Model weights:** Quantized derivatives of [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) under the **Apache-2.0 License** (base GGUF templates from [Unsloth](https://huggingface.co/unsloth))
- **ROCm toolchain:** [AMD TheRock](https://github.com/ROCm/TheRock) (`gfx906` ROCm SDK)
- **Benchmarked community `gfx906` forks:** `sixvolts/llamacpp-gfx906-furnace` (MIT), `G0ldd1/ruby-gfx906` (MIT)
