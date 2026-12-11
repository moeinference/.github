<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/brand/banner_final_dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="../assets/brand/banner_final_light.svg">
    <img alt="MoE Inference Lab" src="../assets/brand/banner_final_light.svg" width="760">
  </picture>
</p>

**MoE Inference Lab** builds standalone Mixture-of-Experts inference infrastructure, custom Apple Metal and CUDA Triton kernels, progressive bit-plane quantization, and MoE-native speculative decoding.

Our goal is simple: push sparse MoE models (from 35B coding agents to 200B+ giants) as close as possible to the physical HBM, PCIe, and NVMe SSD limits of single workstations.

## Flagship project

- **[`zeromoe`](https://github.com/moeinference/zeromoe)** — Standalone MoE inference engine written in Rust (`PyO3`), Apple Metal, and CUDA Triton with zero runtime dependency on `vLLM` or `mlx-lm`. Ships progressive `2+2` bit-plane `.zmoe` slabs, offline Zipf calibration, whole-model `CUDAGraph` decode, zero-copy `F_NOCACHE` NVMe streaming, and `MoESpecEngine`.

<p align="center">
  <img alt="ZeroMoE v0.5.0 Benchmarks" src="../assets/brand/benchmarks_v050.svg" width="100%">
</p>

## Highlights (`v0.5.0`)

- **87% of L4 HBM peak on MoE verification:** `110.5 tok/s` (`Zeta-Edit`) and `84.2 tok/s` (`1-tok`) on `Qwen3.6-35B-A3B` Full-GPU (`2.1x–2.8x` faster than `JustVugg/colibri` C++).
- **71–73% of PCIe peak on RAM-Offload:** `62.7 tok/s` at 32k context and `79.0 tok/s` on `Zeta-Edit` with `6.1 GB` free VRAM (`1.75x` faster than `llama.cpp`).
- **83% of M5 NVMe SSD peak on ~200B:** `14.9–16.5 tok/s` lossless on full 48-layer `Qwen3.8-Flash-Next` in `11.5 GiB` RAM with zero swap (`14x` faster than `colibri`).

## Links

- **Pre-calibrated checkpoints & models:** [huggingface.co/moeinference](https://huggingface.co/moeinference)
- **Upstream contributions:** `vLLM` UVA compressed cold-tail MoE Triton kernels ([`vllm-project/vllm#73107`](https://github.com/vllm-project/vllm/pull/73107))
