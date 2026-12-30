# Runtime Control Vectors (Activation Steering)

← Back to [README](../README.md) · See also: [Architecture](architecture.md) · [Building & Setup](building_and_setup.md) · [Mistral 5 Vector License](../vectors/LICENSE-MISTRAL5.md)

`nemochonk-rs` includes a **zero-overhead, CUDA-Graph-safe Runtime Control Vector subsystem** (`src/control_vector.rs` + `wide_read_rmsnorm_project_sm120` / `wide_steer_add_sm120`) that natively loads BOTH **`.gguf` control vectors** (including `llama.cpp` and `captain-vector` GLP v3 multi-rank projective vectors) and **`.safetensors`** steering files, with a live scalar control knob.

---

## 1. Two Supported Steering Modes (Auto-Detected)

1. **`project` Mode (Rank-$R$ Symmetric Subspace Projection — GGUF / GLP v3):**
   - Auto-enabled when a `.gguf` file sets `glp.mode = "project"` or `controlvector.mode_hint = "project"`.
   - Fused directly inside `wide_read_rmsnorm_project_sm120` on NemoChonk's **learned wide-residual read *before* RMSNorm** (leaving the 3-stream hyperstream & MTP draft weights unsteered, matching the GLP v3 spec):
     $$\mathbf{m}' = \mathbf{m} - s \sum_{k=0}^{R-1} \alpha_k \langle \mathbf{m}, \hat{\mathbf{u}}_k \rangle \hat{\mathbf{u}}_k$$
   - Supports arbitrary rank $R \in \{1, \dots, 8\}$ via either separate 1D `[3072]` tensors (`direction.{L}`, `direction.{L}.1`, ...) **or** native 2D stacked GGML `[3072, R]` / `[R, 3072]` tensors, preserves baked vector norms (e.g. `||v|| = 1.5`) and `glp.dir_scales`, supports explicit `glp.indexing = "physical_blocks"` (in addition to automatic 40-layer GGUF → 44-physical-block mapping), and leaves L+1/L+2 speculative lookahead routers unsteered.
   - **Scale-Invariant Cosine Diode Gate (`d_tau`):** Supports per-block baked thresholds (`glp.block_taus`) or a live `--control-vector-threshold <tau>` / `POST /v1/control-vector` `"threshold"` override (`-1e9` = unconditional GLP v3). When $\cos(\mathbf{m}, \hat{\mathbf{u}}_k) \le \tau_c$, the projection skips cleanly (`coeff == 0.0f`), leaving benign tokens **bit-for-bit identical**!
   - **PI-Coupled Damping & `LoopGuard` Muting:** `set_temp_scale_mult()` (`176 B` async H2D write, CUDA-Graph safe, zero KV invalidation) automatically mutes steering during `LoopGuard` escape bursts (`16→24→32` tok with post-burst attenuation `1.0×→0.5×→0.0×`) and gently damps steering when the Jaccard PI dampener detects elevated loop overlap ($\bar{\alpha}_t < 0.5$).
2. **`add` Mode (Additive Steering — `.safetensors` or Additive `.gguf`):**
   - Applies $\mathbf{S}_{t, s} \leftarrow \mathbf{S}_{t, s} + \alpha_{\text{bi}} \cdot \mathbf{v}_{\text{bi}, s}$ across the 3-stream Wide Residual (`wide_steer_add_sm120`).

- **Zero overhead when unused:** If `--control-vector` is not passed, neither steering kernel is launched (`0 B` VRAM, `0` cycles).
- **100% CUDA-Graph safe live knob:** Per-block scales (`176 B` on GPU) update asynchronously in ~1 µs whenever you dial `--control-vector-scale` or `POST /v1/control-vector` (including `0.0` bypass) without invalidating CUDA Graphs.

---

## 2. Supported File Formats (`.gguf` & `.safetensors`)

Drop user-downloaded `.gguf` or `.safetensors` vectors locally into [`vectors/`](../vectors/) (ignored by `.gitignore` so third-party vectors are never accidentally committed):

- **Native GGUF v2/v3 (`.gguf`):**
  - Tensors: `direction.{L}` (rank 0), `direction.{L}.1`, `direction.{L}.2`, ... (`F32`, `F16`, or `BF16`, shape `[3072]`).
  - Metadata: `glp.mode` / `controlvector.mode_hint` (`project` or `add`), `glp.dir_scales`, `general.name`, `general.description`, `general.license`, etc.
- **Native Safetensors (`.safetensors`):**

- **Supported tensor layouts (any mix of `F32`, `BF16`, or `F16`):**
  - Per-block single stream: `layers.{i}`, `blocks.{i}`, `direction.{i}`, `layer_{i}`, `block_{i}` of shape `[3072]` (automatically broadcast across all 3 residual streams).
  - Per-block 3-stream: same key names with shape `[3, 3072]` for independent per-stream wide-residual steering.
  - Stacked tensor: `directions`, `vectors`, `control_vector`, or `steering_vectors` of shape `[num_blocks, 3072]` or `[num_blocks, 3, 3072]`.
- **Optional `__metadata__` header:** `name`, `description`, `author`, `license`, `recommended_scale`, `layer_start`, `layer_end` — surfaced automatically by `GET /v1/control-vector` and `/health`.

### Packing & Inspecting Vectors (`scripts/build_control_vector.py`)

```powershell
# Pack a (44, 3072) or (44, 3, 3072) numpy array into an upload-ready BF16 .safetensors vector
python scripts/build_control_vector.py pack `
    --input my_directions.npy `
    --output vectors/concise_coding.safetensors `
    --name "concise-coding" `
    --description "Steers toward terse, code-first responses" `
    --dtype bf16 `
    --normalize `
    --layer-start 12 --layer-end 34

# Inspect metadata, shapes, and dtypes
python scripts/build_control_vector.py inspect vectors/concise_coding.safetensors
```

---

## 3. CLI & Live HTTP Control Knob Usage

### CLI Startup Flags
```powershell
# Direct CLI generation
.\nemochonk-rs\target\release\nemochonk.exe generate --chat `
    --control-vector vectors\concise_coding.safetensors `
    --control-vector-scale 0.75 `
    --control-vector-layers 12:34 `
    --prompt "Write a ring buffer in Rust."

# Via OpenCode server launcher
.\scripts\start_opencode_server.ps1 `
    -ControlVector vectors\concise_coding.safetensors `
    -ControlVectorScale 0.75 `
    -ControlVectorLayers 12:34
```

### Live HTTP Control Knob (`nemochonk serve`)

Dial strength, change active layers, hot-load, or unload **live without restarting the server**:

```powershell
# Inspect current steering state
curl http://127.0.0.1:8000/v1/control-vector

# Dial live strength (0.0 = bypass, positive/negative scales both work)
curl -X POST http://127.0.0.1:8000/v1/control-vector `
     -H "Content-Type: application/json" `
     -d '{"scale": 0.5, "layer_start": 14, "layer_end": 32}'

# Hot-load a different .safetensors vector on the fly
curl -X POST http://127.0.0.1:8000/v1/control-vector `
     -H "Content-Type: application/json" `
     -d '{"path": "vectors/concise_coding.safetensors", "scale": 1.0}'

# Unload completely
curl -X POST http://127.0.0.1:8000/v1/control-vector `
     -H "Content-Type: application/json" `
     -d '{"unload": true}'
```

You can also override steering on a **single request** in `POST /v1/chat/completions` by passing `"control_vector_scale": 0.0` (restores the server default immediately after the request finishes).

---

## 4. Licensing for Publishing / Uploading Control Vectors

Control vectors extracted from `mistralai/NemoChonk-Nano-95B-A7B-Preview` activations are **model-derived artifacts**, so they are governed by the **Mistral 5 Ecosystem Open-Weight License** (not the engine's `MITNC-1.0` license). You may freely publish and upload them to GitHub or Hugging Face as long as you include the `Copyright (c) 2026 - Mistral` attribution notice — `scripts/build_control_vector.py` embeds this automatically in `__metadata__`, and [`vectors/LICENSE-MISTRAL5.md`](../vectors/LICENSE-MISTRAL5.md) carries the full notice.
