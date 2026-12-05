# data/models — populated by bootstrap, not committed

`data/models/` is gitignored because it holds ~350 MB of model weights.

To populate after a fresh clone:
  mkdir -p data/models/kokoro
  cp -n ~/jarvis-x/models/kokoro/kokoro-v1.0.onnx  data/models/kokoro/
  cp -n ~/jarvis-x/models/kokoro/voices-v1.0.bin   data/models/kokoro/

config.json's voice.kokoro_model points at ~/jarvis/data/models/kokoro/kokoro-v1.0.onnx
(the tilde-absolute form was chosen in commit 0c1c1b7 so it works from any cwd).

`git clean -fdx` will delete this directory. Do not run it without re-populating.
