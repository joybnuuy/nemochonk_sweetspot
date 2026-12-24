# Runtime Control Vectors (`vectors/`)

Drop portable `.safetensors` activation-steering vectors here (typical size: **~270 KB** in BF16 for all 44 blocks, or **~150 KB** for a targeted mid-layer range).

- **Engine usage:** See [`docs/control_vectors.md`](../docs/control_vectors.md) for CLI flags (`--control-vector`, `--control-vector-scale`, `--control-vector-layers`), live HTTP knob (`POST /v1/control-vector`), and packing instructions (`scripts/build_control_vector.py`).
- **License for uploaded vectors:** Vectors extracted from Mistral 5 Nano Preview are model derivatives governed by the **Mistral 5 Ecosystem Open-Weight License** — see [`LICENSE-MISTRAL5.md`](LICENSE-MISTRAL5.md).
