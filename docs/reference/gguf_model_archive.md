# GGUF Model Archive Manifest & Verification Notes

Reference archive notes covering storage constraints, curated keeper checksums, larger uncensored/reasoning model shortlists, and offline verification workflows for multi-GB GGUF weights.

## 1. Storage, Hosting & Transfer Constraints

- **Notion Attachment Limits**: Collaborative note tools such as Notion impose per-file attachment size caps far below typical multi-GB GGUF quantizations, making Notion suitable for manifests/checksums/notes rather than raw model binary hosting.
- **Google Drive 15 GiB Shared Quota**: Free Google Drive accounts share a single **15 GiB** quota across **Google Drive, Gmail, and Google Photos**. Even two or three `Q4_K_M` / `Q6_K` checkpoints consume most of that shared budget, and single large browser uploads are prone to silent interruption.
- **External / SD Storage for >15 GB Models**: Models whose quantized weights exceed 15 GB (or large multi-file MoE + companion archives) should live on dedicated local NVMe/USB SSD or high-endurance SD card storage rather than cloud free tiers. Always verify byte counts and SHA-256 digests at the destination before deleting the source download.
- **Jarvis Runtime Sizing Guard**: Storing large archives offline on external media stays completely decoupled from live Jarvis execution—current 14 GB / 0-swap hosts must respect the `jarvis/safety.py` memory ceilings and let `jarvis/model_router.py` dispatch only models that fit safely in available RAM.

## 2. Verified Keeper Models & SHA-256 Checksums

Preserve byte-exact sizes and digests below for repeatable download/archive audits:

| Model Name | Hugging Face Repo | Quant | Size (GB / Exact Bytes) | Verified SHA-256 |
| --- | --- | --- | --- | --- |
| `Qwen3.5-4B-SOMPOA-heresy-v2` | `mradermacher/Qwen3.5-4B-SOMPOA-heresy-v2-GGUF` | `Q6_K` | `3.46 GB` (`3,464,056,224` bytes) | `d7804d26f81d6a5604a16bbc0acf902f5a1b1c4ac8bf7acf1452a58965746ce4` |
| `Qwen3.5-9B-heretic-v2` | `mradermacher/Qwen3.5-9B-heretic-v2-GGUF` | `Q4_K_M` | `5.63 GB` (`5,629,109,696` bytes) | `92c996eaa58f14d0fa01a2558369c29d0388d2d1ed7f84150148ff5227afe59c` |

## 3. Broader Quantized Model Shortlist (>15 GB & Companion Notes)

Candidate models tracked for larger RAM / GPU workstations, external SD/SSD archives, or multi-file companion evaluation (verify repo-published byte sizes and SHA-256 hashes at download time):

- **`Qwen3.8-27B` variants**: Mid-large dense checkpoints (`Q4_K_M` / `Q5_K_M` exceed typical 14 GB laptops; best stored externally for 32 GB+ workstation hosts).
- **`Dolphin 3.0 Mistral 24B`**: Uncensored/instruction-tuned 24B Mistral-family GGUF (`~14–16 GB+` depending on quant, approaching the 15 GiB Drive quota on its own).
- **`Gemma 4 26B-A4B` uncensored / heretic**: Active-parameter MoE Gemma-4 checkpoint paired with optional vision companion files.
- **`Hermes 4 14B`**: Compact 14B reasoning/function-calling candidate (`~8.5–11 GB` in standard K-quants; tight on 14 GB 0-swap devices, comfortable on 24–32 GB machines).
- **`gemma-4-31B-it-heretic`**: Large dense 31B checkpoint suited only for high-RAM unified-memory machines (`32–48 GB+`) or GPU offload; archive externally.
- **`WeirdCompound v1.7 24B`**: Experimental 24B merge variant tracked alongside workstation/external storage candidates.
- **`Assistant_Pepe_70B`**: 70B-class checkpoint (`>35–42 GB` even at 4-bit quantization); strictly external multi-partition/SSD archive territory.
- **`Qwen4-35B-A3B-Uncensored`** (see also [local_qwen4_uncensored.md](local_qwen4_uncensored.md)): Track paired **`MTP`** (multi-token prediction) and **`mmproj`** (multimodal vision projector) companion files alongside the main GGUF and 138 MB LoRA adapter so runtime capabilities remain complete on `llama.cpp` / Ollama.

## 4. Download, HTTP Probe & Verification Workflow

1. **Preflight Repository & HTTP Status Check**:
   - Query the public Hugging Face Hub API metadata endpoint (`curl -sI` / `urllib.request` `HEAD` or model JSON check) to confirm `HTTP 200`, filename spelling, and published LFS file size before downloading multi-GB weights. Never print or store personal access tokens in logs or docs.
2. **Resumable Local Download (`huggingface-cli`)**:
   - Pull target quantizations explicitly via `huggingface-cli download <repo_id> <filename>.gguf --local-dir <archive_dir>` so partial transfers resume cleanly and unrelated quants are skipped.
   - Check free space on the destination SSD/SD card (`df -h`) before starting.
3. **Byte-Exact & SHA-256 Verification**:
   - Confirm exact byte count matches the upstream LFS size (`stat -c%s <file>.gguf` on Linux / `stat -f%z` on macOS).
   - Run `sha256sum <file>.gguf` (Linux) or `CertUtil -hashfile <file>.gguf SHA256` (Windows) and match against the repository manifest or keeper table above (`d7804d26...` for `Qwen3.5-4B-SOMPOA-heresy-v2`, `92c996ea...` for `Qwen3.5-9B-heretic-v2`) before keeping or moving to cold external storage.
