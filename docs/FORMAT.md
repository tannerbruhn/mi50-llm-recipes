# `W3P2-g64` — 3-Bit Planar Weight Format for `gfx906`

`W3P2` (*3-bit, 2-plane / 3-bit planar*) is a `3.25 bpw` (`W3P2-g64`) / `3.00 bpw` (`W3P2-row`) weight format designed specifically for AMD Vega 20 (`gfx906`) **without introducing any custom GGUF tensor types or breaking stock `llama.cpp` compatibility**.

---

## Why 3-Bit Non-Linear Inside Standard `IQ4_NL`?

On MI50 32 GB (`1 TB/s` HBM2), single-token decode of a 27B dense model is strictly memory-bandwidth bound at full clocks (`200–225 W`):

- Standard `Q4_0` (`4.50 bpw`) moves ~14.5 GB of weights per token (`37.6 t/s` on `t24-llama`).
- Standard 3-bit K-quants (`Q3_K`, `IQ3_XXS`) suffer from complex super-block bit unpacking that stalls Vega 20 VALU pipelines (`~18–26 t/s`).
- **`W3P2-g64` (`3.25 bpw`)** reduces weight traffic by **-28%** vs `Q4_0` while keeping the inner decode loop to **one `v_perm_b32` instruction** per 4 weights — lifting `Qwen3.8-27B` from `37.6 t/s` (`Q4_0`) to **`41.2 t/s` (`+8.5%`)** at `200 W / -50 mV`, while also cutting HBM2 temperature by `-4 °C` and leaving ~15 GB of free VRAM for long context.

---

## On-Disk Representation (100% Standard `IQ4_NL` GGUF)

Every `W3P2-g64` weight tensor is stored on disk as an ordinary `GGML_TYPE_IQ4_NL` tensor (`18 bytes / 32 weights`):

1. **8-level Gaussian codebook subset:** Only 8 of the 16 standard `IQ4_NL` LUT indices are used:
   - Indices: `[1, 3, 5, 7, 9, 11, 13, 15]`
   - `IQ4_NL` values: `[-104, -65, -35, -10, +13, +38, +69, +113]`
   - Achieves `14.58 dB` Gaussian SQNR (vs `13.92 dB` for uniform 3-bit) while using the exact built-in `IQ4_NL` table.
2. **Per-64 shared scale (`g64`):** Adjacent pairs of 32-element `IQ4_NL` blocks share the same `fp16` scale (`d[2i] == d[2i+1]`), halving scale metadata from `0.50 bpw` to `0.25 bpw` (`3.00 + 0.25 = 3.25 bpw`).
   - A `W3P2-row` variant shares one `fp16` scale per full row (`3.00 bpw`).
3. **Second-order FP32 GPTQ calibration:** Weights are quantized layer-by-layer using exact FP32 Cholesky Hessian GPTQ (`act-order`, `1%` damping, MSE scale clip search) over mixed Wiki + C4 + code calibration windows (`128 × 2048` on `Qwen3.8-27B`).

Because every byte is valid `IQ4_NL`, **any stock `llama.cpp` build (CUDA, ROCm, Vulkan, Metal, CPU) loads and runs `W3P2-g64` GGUFs out of the box** with identical numerical output.

---

## In-VRAM Layout & `gfx906` Kernel Execution (`t24-llama`)

At model load time, `t24-llama` (`ggml/src/ggml-cuda/q8_repack/buffer.cu`) scans each uploaded `IQ4_NL` tensor across 8 CPU threads:

- If a tensor's nibbles fall within `<= 8` unique codebook entries (and scales are uniform per row, per 64, or per 32), `t24-llama` automatically repacks it into **3-bit planar** layout in VRAM:
  - **Weight planes:** `3 × uint4` (`48 bytes`) per `128` weights (`3.00 bpw`), row-local contiguous with HBM2 channel de-aliasing.
  - **Scale plane:** compact `fp16` per-64 (`0.25 bpw`) or per-row (`~0 bpw`) array.
  - **Codebook:** the 8 unique signed byte values packed into two `uint32_t` registers (`lut_lo`, `lut_hi`).
- **1-instruction decode:** On Vega 20 (`gfx906`), `v_perm_b32` (`__builtin_amdgcn_perm`) indexes any 4 bytes out of an 8-byte `(lut_hi, lut_lo)` register pair in a single VALU cycle, feeding directly into `v_dot4_i32_i8` (`__builtin_amdgcn_sdot4`) against quantized `Q8_1` activations.
- **Zero private scratch:** All `W3P2` decode (`rp_mmv_w3p2`), speculative verify (`rp_mmv_w3p2_nc`, `NC=2..8`), and prefill GEMM (`w3p2_gemm_k`) kernels compile with `SCRATCH=0B` on `gfx906`.

To A/B `W3P2` against standard `IQ4_NL` on the exact same GGUF file in `t24-llama`:

```bash
GGML_CUDA_RP_W3P2=0 ./build-gfx906/bin/llama-bench -m Qwen3.8-27B-w3p2-g64.gguf -ngl 99 -fa 1 -ctk q4_0 -ctv q4_0
```

Greedy token output is bit-for-bit identical between `GGML_CUDA_RP_W3P2=1` and `GGML_CUDA_RP_W3P2=0`.
