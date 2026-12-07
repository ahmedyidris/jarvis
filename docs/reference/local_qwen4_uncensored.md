# Local Qwen4-35B-A3B Uncensored (GGUF & LoRA) Reference Notes

Structured reference notes for evaluating and running `OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF` cleanly on local hardware alongside Jarvis's offline-first routing architecture.

## Model & Repository Overview

- **Model ID**: `OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF`
- **Architecture**: `qwen4exp` (Sparse Mixture-of-Experts, ~56B total parameters with ~3B active parameters per token in the A3B family line)
- **License**: Apache-2.0
- **Modalities**: Text and vision-language (`mmproj` vision projector companion artifacts when enabled in supporting runtimes)
- **Adapter Artifact**: 138 MB LoRA adapter alongside quantized GGUF base checkpoints

## Quantization & Storage Sizing

Common GGUF quantization options trade disk/RAM footprint against fidelity:

| Quantization | Typical Role | Memory Notes |
| --- | --- | --- |
| `Q4_K_M` | Primary daily balanced quant | Feasible on **32 GB unified memory** hosts (macOS Apple Silicon / integrated GPU laptops) with room for OS + KV cache |
| `IQ4_XS` / `Q3_K_M` | Tight memory fallback | Reduces resident weight footprint when KV context is large |
| `Q5_K_M` / `Q8_0` | High-precision evaluation | Better suited for >=48 GB RAM or workstation GPUs |

### Host Sizing Contrast (32 GB Unified vs. 14 GB Container)

- **32 GB Unified Memory Hosts**: Can host `Q4_K_M` plus bounded context lengths comfortably while keeping desktop responsiveness.
- **14 GB / 0-Swap Hosts (Current Jarvis Chromebook Baseline)**: Exceeds Jarvis's runtime memory ceiling (`MemAvailable >= 900 MB` preflight floor and `RLIMIT_DATA` cap in `jarvis/safety.py`). On 14 GB / 0-swap devices, `jarvis/model_router.py` should keep local dispatch on smaller Ollama quantizations (such as 1.5B–7B class models) and fall back via the circuit breaker when RAM headroom tightens.

## Runtime Compatibility (`llama.cpp` & Ollama)

### `llama.cpp` / `llama-server`

- Ensure a recent `llama.cpp` build with `qwen4exp` architecture support and optional `mmproj` flags if running multimodal vision inputs.
- Serve locally behind `127.0.0.1` only (`--host 127.0.0.1`), applying explicit context size (`-c`) and thread bounds to avoid memory exhaustion.
- LoRA adapters (~138 MB) can be loaded cleanly at launch (`--lora <adapter.gguf>`) without modifying read-only base weights.

### Ollama

- Compatible with modern Ollama releases that bundle matching `llama.cpp` `qwen4exp` kernels.
- Load local GGUF + LoRA via a standard local `Modelfile` (`FROM ./model.gguf` and `ADAPTER ./adapter.gguf` when applying the standalone LoRA).
- Remember Ollama's `/api/tags` probe in `jarvis/model_router.py` treats Ollama as optional local tier and degrades cleanly when offline or unstarted.

## Refusal Behavior & Responsible-Use Guardrails

- **Uncensored / Reduced-Refusal Tuning**: Fine-tuning / abliterated LoRA adapters aim to eliminate false-positive over-refusals on benign queries (e.g., defensive security analysis, creative writing, dual-use system diagnostics, cryptography education).
- **Guardrails Remain Enforced in Jarvis Code**:
  - Local model output never bypasses `jarvis/approvals.py` (`approvals/pending/` fail-closed gate) or `jarvis/runner.py` workspace containment.
  - The local kill switch (`STOP`) always aborts automated actions immediately.
  - Evaluate and deploy uncensored local models strictly for lawful, authorized research, defensive security, and local productivity workflows without leaking secrets or PII.
