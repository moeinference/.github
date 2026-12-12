<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/brand/banner_final_dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="../assets/brand/banner_final_light.svg">
    <img alt="MoE Inference Lab" src="../assets/brand/banner_final_light.svg" width="760">
  </picture>
</p>

MoE Inference Lab builds standalone Mixture-of-Experts inference infrastructure, custom Apple Metal and CUDA Triton kernels, progressive `2+2` bit-plane quantization, and tier-aware speculative decoding.

Our focus is running 35B–200B sparse MoE checkpoints close to the physical HBM, PCIe, and NVMe SSD limits of single 16–24 GB machines.

## Flagship project

- [`zeromoe`](https://github.com/moeinference/zeromoe) (`v1.0.0`) — Standalone MoE runtime written in Rust (`PyO3`), Apple Metal, and CUDA Triton with zero runtime dependency on `vLLM`, `llama.cpp`, `mlx-lm`, or `transformers`. Ships progressive `2+2` bit-plane `.zmoe` slabs (`L / N / M / S`), offline Zipf calibration, whole-model `CUDAGraph` decode, zero-copy `F_NOCACHE` NVMe streaming, `HybridStateCache` prefix reuse, and `MoESpecEngine`.

<p align="center">
  <img alt="ZeroMoE v1.0.0 Benchmarks" src="../assets/brand/benchmarks_v100.svg" width="100%">
</p>

## `ZeroMoE v1.0.0` highlights

- Single 24 GB GPU (`Qwen3.6-35B-A3B` on NVIDIA L4): `131.4 tok/s` on `HumanEval` (`138.0 tok/s` on `Zeta-Edit`, `97.6 tok/s` `1-tok`) in `14.1 GiB` VRAM (`Profile M`), compared against `70.1 tok/s` at `19.6 GiB` on `llama.cpp` CUDA Full-GPU (`128/128` greedy parity).
- Nested `2+2` Exact-4bit (`Profile N`): keeps `100%` of `Hi-2.5b` planes in HBM and streams cold `Lo-2.0b` refinement planes over pinned UVA, holding `131K`-token `WikiText-2` perplexity at `7.5138` vs `7.5119` (`Full 4-bit`) while running at `77.7–84.2 tok/s` in `16.6 GiB` VRAM.
- Long-context RAM-Offload (`13.5 GiB` weight budget on L4): `107.8 tok/s` on `HumanEval` (TTFT p50 `272 ms`), `2.48x` faster than `llama.cpp -ncmoe 16` (`43.5 tok/s`, TTFT `1192 ms`) and `15.7x` faster than `vLLM` `UVAOffloader` (`6.86 tok/s`).
- Cold NVMe SSD streaming (`~200B` `Qwen3.8-Flash-Next` on 24 GB Apple M5): `12.8 tok/s` (`24.9 tok/s` on Turn-2 `SuffixAutomaton` repeat) in `Profile S` (`2.50` bits/weight) at `5.9 GiB` CPU RSS with zero swap (`32/32` greedy parity).

## Pre-calibrated `.zmoe` models & links

- Hugging Face Hub: [`moeinference/Qwen3.6-35B-A3B-zmoe`](https://huggingface.co/moeinference/Qwen3.6-35B-A3B-zmoe) · [`moeinference/OLMoE-1B-7B-zmoe`](https://huggingface.co/moeinference/OLMoE-1B-7B-zmoe)
- Upstream contributions: `vLLM` UVA compressed cold-tail MoE Triton kernels ([`vllm-project/vllm#73107`](https://github.com/vllm-project/vllm/pull/73107))
