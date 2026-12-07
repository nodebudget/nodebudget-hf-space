---
title: LLM VRAM Calculator & GGUF KV-Cache Fit Checker
emoji: 🧮
colorFrom: green
colorTo: blue
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Exact LLM VRAM, GGUF & GQA KV-cache hardware fit checker.
tags:
  - llm-vram-calculator
  - vram
  - gguf
  - kv-cache
  - ollama
  - vllm
  - llama-cpp
  - local-llm
  - gqa
  - quantization
  - hardware
  - mcp-server
---

# LLM VRAM Calculator & GGUF KV-Cache Fit Checker

**Exact LLM VRAM Formula:** `Total VRAM (GB) = (Total Params × Bytes/Param) + Exact KV Cache + Runtime Overhead`. Weights scale from `0.61 B/param` (`Q4_K_M`) to `2.00 B/param` (`FP16`); KV cache scales linearly with layers, KV heads, head dimension, context tokens, and KV precision (`FP16`, `Q8_0`, or `Q4_0`), plus `1.2–4.0 GB` runtime buffers.

Paste **any Hugging Face model ID** (for example `Qwen/Qwen2.5-Coder-32B-Instruct`, `meta-llama/Llama-3.3-70B-Instruct`, `Qwen/Qwen3-30B-A3B`, or `deepseek-ai/DeepSeek-V3`) to fetch its public `config.json`, compute exact GQA/MLA KV-cache VRAM, and evaluate Pass / Tight Fit / Swap / OOM verdicts across 7 developer hardware nodes.

## Popular LLM VRAM Quick-Reference Matrix (8k & 32k Context)

All values below are computed deterministically by the NodeBudget SSOT `vram_engine.py` formula using `Q8_0` KV-cache (`OLLAMA_KV_CACHE_TYPE=q8_0`, `1.0625 B/elem`) plus runtime buffer overhead (`1.2 + min(2.8, params_b × 0.015)` GB). FP16 KV-cache at 32k context adds `0.8–4.7 GB` depending on GQA head count.

| Model (Architecture) | Q4_K_M (8k / 32k) | Q6_K (32k) | Q8_0 (32k) | FP16 (32k) | Min. Clean GPU / Unified RAM (Q4_K_M @ 32k) |
| --- | ---: | ---: | ---: | ---: | --- |
| **Qwen2.5-Coder 7B** (7.6B Dense · 28:4 GQA) | 6.2 / **6.9 GB** | 8.5 GB | 10.3 GB | 17.5 GB | 8–12 GB GPU or 16 GB RAM (Beelink EQ14) |
| **Qwen2.5 14B / DeepSeek-R1-Distill 14B** (14.8B Dense · 40:8 GQA) | 11.2 / **13.6 GB** | 16.7 GB | 20.3 GB | 34.1 GB | 16 GB GPU or 48 GB Mac mini M4 Pro (37 GB usable) |
| **Qwen3-30B-A3B / Qwen3-Coder 30B** (30.5B MoE · 3.0B Active) | 20.7 / **21.9 GB** | 28.3 GB | 35.7 GB | 64.3 GB | 24 GB GPU (RTX 3090/4090) or 48 GB Mac mini M4 Pro |
| **Qwen2.5-Coder 32B / DeepSeek-R1-Distill 32B** (32.8B Dense · 40:8 GQA) | 22.7 / **25.9 GB** | 32.8 GB | 40.8 GB | 71.5 GB | 32 GB RTX 5090 or 48 GB Mac mini M4 Pro (37 GB usable) |
| **Llama 3.3 70B Instruct** (70.6B Dense · 64:8 GQA) | 46.6 / **50.6 GB** | 65.4 GB | 82.5 GB | 148.7 GB | 128 GB Strix Halo / Mac Studio (96 GB usable) or Dual 32 GB GPU |
| **DeepSeek-V3 / R1** (672B MoE · 37.8B Active · MLA 512) | 414.3 / **415.1 GB** | 556.3 GB | 719.3 GB | 1,349.4 GB | 8× H100/H200 Cluster or 512 GB Unified Workstation |

> **Why FP16 KV matters:** Switching from `Q8_0` to `FP16` KV at 32k context raises total VRAM from `25.9 GB` to `29.7 GB` on Qwen2.5-Coder 32B (`+3.8 GB`), and from `50.6 GB` to `55.3 GB` on Llama 3.3 70B (`+4.7 GB`). DeepSeek-V3/R1 Multi-head Latent Attention (MLA) keeps 32k `Q8_0` KV to just `1.14 GB`.

## 7 Developer Hardware & Cloud GPU Reference Nodes

| Hardware / GPU Node | Total Pool | Usable Pool | Bandwidth | Typical Runtime |
| --- | ---: | ---: | ---: | --- |
| Beelink EQ14 (Intel N150) | 16 GB | 12 GB | 38 GB/s | CPU `llama.cpp` (DDR4) |
| Mac mini M4 Pro | 48 GB | 37 GB | 273 GB/s | macOS MLX (~14W idle) |
| Strix Halo 128GB (GMKtec EVO-X2) | 128 GB | 96 GB | 256 GB/s | Linux ROCm / Vulkan |
| Mac Studio M4 Max | 128 GB | 96 GB | 546 GB/s | macOS MLX |
| NVIDIA DGX Spark (GB10) | 128 GB | 118 GB | 273 GB/s | CUDA / TensorRT-LLM |
| Cloud RTX 5090 | 32 GB | 31 GB | 1,792 GB/s | vLLM / SGLang (GDDR7) |
| Cloud NVIDIA L40S | 48 GB | 46 GB | 864 GB/s | vLLM / SGLang (GDDR6) |

## Why Exact `config.json` GQA / MLA Math Matters

1. **Long-context KV cache explosion**: Exact GQA KV memory is `2 × num_hidden_layers × num_key_value_heads × head_dim × context_tokens × bytes_per_kv_element` (handling explicit `head_dim` overrides in Qwen3 as well as DeepSeek MLA `kv_lora_rank + qk_rope_head_dim`).
2. **Unified memory wiring caps**: A 48 GB Mac mini M4 Pro exposes ~37 GB wired GPU memory under macOS—meaning dense 70B `Q4_K_M` (`43.0 GB` weights + KV) spills into swap or OOMs even before context grows.

## Local Gradio + Native MCP Server Support

The GitHub source repository also includes `app.py` with Gradio's native `mcp_server=True` support (`gradio>=5.28.0`), exposing `evaluate_hf_model_vram(repo_id, weight_quant, kv_quant, context_k)` over `/gradio_api/mcp/sse` for Claude Code, Cursor, and MCP clients.

## Open Engineering Resources & SSOT Links

- **Full Local LLM VRAM & Mini-PC Fit Checker**: [https://nodebudget.dev/tools/local-llm-vram-mini-pc-checker/](https://nodebudget.dev/tools/local-llm-vram-mini-pc-checker/)
- **24-Month LLM API vs Cloud GPU vs Local Box Break-Even TCO Calculator**: [https://nodebudget.dev/tools/llm-api-vs-local-vs-gpu/](https://nodebudget.dev/tools/llm-api-vs-local-vs-gpu/)
- **Open VRAM & Benchmark Datasets Hub (Parquet / CSV / JSONL)**: [https://nodebudget.dev/datasets/](https://nodebudget.dev/datasets/)
- **Companion Hugging Face Dataset (`2,940` deterministic VRAM rows)**: [https://huggingface.co/datasets/nodebudget/nodebudget-llm-vram-kv-cache-specs](https://huggingface.co/datasets/nodebudget/nodebudget-llm-vram-kv-cache-specs)
- **CLI GGUF Fit Checker (`gguf-fit`)**: [https://github.com/nodebudget/gguf-fit](https://github.com/nodebudget/gguf-fit)

> Strictly zero-affiliate, zero-ad open engineering tool. Licensed under MIT.
