---
title: Chromebook Runtime Constraints
category: Entities
tags: [chromebook, hardware, ram, constraints]
sources:
  - system:hardware-audit
related: none
volatility: slow
last_updated: 2026-12-03
---

# Chromebook Runtime Constraints

Host container runs Debian on x86_64 with ~14 GB total RAM, 0 swap, no discrete GPU, and ~9.8 GB free disk. Avoid heavy resident 7B+ local models or un-capped workers; use Groq free models (openai/gpt-oss-120b, llama-3.3-70b-versatile), faster-whisper tiny/base, and Piper ONNX TTS.
