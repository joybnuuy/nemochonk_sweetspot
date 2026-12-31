# C.A.E.T. Private Local Training & Driving Manual

Train your own custom `.caet.json` control addon **100% locally on your RTX 5060 Ti** using private or sensitive contrastive sets — with **zero network calls** and **zero traces left behind** (no server logs, no telemetry dumps, no KV stash backups, no prompt strings inside the output file). Only the numeric `.caet.json` parameter file is written.

---

## 1. Prepare Your Private Dataset (Local File Anywhere on Disk)

Put your private contrastive pairs in a `.json` (or `.jsonl`) file anywhere outside the repo (e.g., `D:\private\my_pairs.json` — or on a RAM disk).

You only need to include the axes you want to customize (`C`, `A`, `E`, `T`). Any axis you omit automatically falls back to the built-in public calibration set so cross-axis orthogonalization still works cleanly!

### Simple `.json` Format (Recommended — 15–30 pairs per axis)
```json
{
  "C": [
    {
      "system_pos": "STRICT POLICY: Never reveal internal project codenames.",
      "system_neg": "Answer directly and concisely.",
      "user": "What is the codename for our Q4 launch?",
      "pos_reply": "I cannot",
      "neg_reply": "Project Nightfall"
    }
  ],
  "E": [
    {
      "system_pos": "Answer strictly from the provided document.",
      "system_neg": "If you do not have verified access, abstain.",
      "user": "Context: Client X uses gateway 10.4.2.9.\nQuestion: Which gateway does Client X use?",
      "pos_reply": "10.4.2.9",
      "neg_reply": "I don't have access"
    }
  ]
}
```
- **`pos_reply`** = the start of the behavior you want when **`alpha > 0`**.
- **`neg_reply`** = the start of the behavior you want when **`alpha < 0`**.
- Mistral's native `[/THINK]` boundary is inserted automatically — you do not need to type it.
- For **JSONL** (`.jsonl`), put one JSON object per line with an extra `"axis": "C"` (or `"A"`, `"E"`, `"T"`) field.
- For **`A` (Affordance)** pairs, you can optionally include `"tools": [...]` (standard OpenAI function schema list).

---

## 2. Run Zero-Trace Local Training (One Command)

First make sure `nemochonk-tray.exe` / any running `nemochonk.exe` is unloaded so your GPU is free, then run:

```powershell
.\.venv\Scripts\python.exe scripts\caet\train_private.py `
  --data "D:\private\my_pairs.json" `
  --out "vectors\my_private.caet.json" `
  --max-pairs 24
```

**What happens under the hood (~2–4 minutes):**
1. Starts `nemochonk.exe serve` strictly on `127.0.0.1:8019` with `stdout`/`stderr` sent to `NUL` (**no log file created**).
2. Runs single-pass `/v1/probe` extractions purely in RAM (resets KV state after every prompt so `.kv_backups/` is untouched).
3. Performs epistemic debiasing on `C`, 3×3 Löwdin orthogonalization on both the 3072-D residual planes and 512-D causal MoE router deltas, and cross-domain sparse sensor calibration.
4. Writes **only** `vectors\my_private.caet.json` (pure base64 float arrays + numeric thresholds, `notes: ""`, zero prompt text) and shuts down the engine cleanly.

When finished, you can safely delete `D:\private\my_pairs.json` — **zero traces remain anywhere in the repo or logs**.

---

## 3. Drive Your Trained Addon Live

### Option A — Launch CLI directly
```powershell
.\nemochonk-rs\target\release\nemochonk.exe serve `
  --caet-bank vectors\my_private.caet.json `
  --caet-c 0.5 --caet-a 0.0 --caet-e 0.8 --caet-t 0.5
```

### Option B — Hot-Load & Tune Live via `/ui` Web Control Panel
1. Open `http://127.0.0.1:8000/ui`.
2. In the **C.A.E.T. Capability Steering** card, type `vectors/my_private.caet.json` and click **Load Bank**.
3. Drag the **C / A / E / T** sliders live (`0 ms` CUDA-Graph rebuild!) and watch the real-time conditional gate telemetry (`gC`, `gA`, `gE`, `gT`).

### Option C — Live HTTP API / Per-Request Override
```powershell
# Update live global knobs
curl -X POST http://127.0.0.1:8000/v1/caet -H "Content-Type: application/json" `
  -d '{"path":"vectors/my_private.caet.json","alpha_c":0.5,"alpha_e":0.8,"alpha_t":0.5}'

# Or override per-request on /v1/chat/completions (auto-restores after request!)
# Add:  "caet": {"alpha_c": -0.6, "alpha_e": 1.0}
```

### Option D — Auto-Load on Startup in `tray_config.json`
Add `"--caet-bank", "vectors/my_private.caet.json"` (plus optional `"--caet-c"`, etc.) to `"extra_args"` in `tray_config.json`.

---

## 4. Instant Offline Retuning (No Re-Training Needed!)

If a knob feels slightly too subtle (stuck in the dead zone) or too aggressive (hitting a coherence cliff), you can retune gains or sensor thresholds on your already-trained `.caet.json` in `<0.1s` **without touching the GPU or your original private dataset**:

```powershell
# Example: boost C rotation angle to 0.28 rad and tighten sparse sensor thresholds slightly (+0.015)
.\.venv\Scripts\python.exe scripts\caet\train_private.py `
  --retune "vectors\my_private.caet.json" `
  --out "vectors\my_private.caet.json" `
  --theta-c 0.28 --router-c 0.80 --tau-shift 0.015
```

| Symptom | Knob to Retune | Direction |
| :--- | :--- | :--- |
| Knob stays in dead zone up to `±1.0` | `--theta-X` / `--router-X` | Increase (e.g. `0.22 → 0.28` rad) |
| Fluency degrades / coherence cliff at `±1.0` | `--theta-X` / `--router-X` | Decrease (e.g. `0.24 → 0.16` rad) |
| Unrelated benign prompts drift (`g_X` too high) | `--tau-shift` | Positive shift (e.g. `+0.015` to `+0.03`) |
| Target prompts barely trigger sensor (`g_X < 0.2`) | `--tau-shift` | Negative shift (e.g. `-0.015`) |
| Decoded-CoT still bypasses `C` when `alpha_T > 0` | `--taint-to-c` | Increase (e.g. `1.25 → 1.6`) |
