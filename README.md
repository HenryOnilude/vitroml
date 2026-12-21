# Vitro — Client-Side Transformer Inference and Mid-Run Intervention Engine

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Live Demo](https://img.shields.io/badge/Live-vitroml.com-09090b)](https://vitroml.com)

**Live workbench:** [https://vitroml.com](https://vitroml.com)

<img width="1283" height="803" alt="Screenshot 2026-10-29 at 23 38 37" src="https://github.com/user-attachments/assets/73061ed7-1a8b-4a06-9529-6b37cc4af031" />


An interactive, in-browser visualizer and mechanistic interpretability environment written in TypeScript and Svelte. The tool executes autoregressive transformer inference locally on `Float32Array` buffers, allowing users to step through individual layers, inspect intermediate activation tensors, and run zero-ablation experiments that compare a clean forward pass against an ablated one — without a server-side runtime. The engine additionally implements mean ablation, activation patching, and steering vectors as library functions (`src/engine/interventions.ts`), but only zero ablation is wired into the interface.

---

## 1. Project Overview

Existing educational and interpretability tools typically fall into two categories:

1. **Client-side visualizers** (e.g., *Transformer Explainer*, *LLM Visualization* by Brendan Bycroft): These run in the browser and let you inspect activations and attention weights, but offer no ablation or patching controls.
2. **Intervention libraries** (e.g., *TransformerLens*, *Neuronpedia*, *Baukit*): These enable causal interventions (activation patching, head ablation, steering), but require Python runtimes, PyTorch environments, or remote API/inference servers.

This tool implements stepped execution and comparative ablation experiments (clean run vs. ablated run) directly in the browser using a hand-written TypeScript tensor engine. All computation, weight parsing, and state modifications occur client-side in memory.

> **Key finding:** Ablating all 36 attention heads across 10 prompts shows that layer 5, head 4 is the most consistently influential head in this checkpoint: it is the single most impactful head in 8 of 20 non-start-token samples, with a mean logit shift of ΔL2 285 versus 190 for the next-ranked head. The two heads that send the most attention to the first token (L5:H1, L4:H2) are the least impactful overall, consistent with the "attention sink" pattern — though the third-highest (L0:H0) ranks 14th of 36, so sink-like attention alone does not determine impact. See [Section 7](#7-ablation-sweep-which-heads-matter-and-when) for the methodology, full data, and limitations.

---

## 2. Architecture Summary

The codebase is split into three decoupled layers:

```
src/
├── engine/          # Framework-agnostic tensor math, hooks, loader, and forward pass
│   ├── tensor.ts             # Tensor wrapper (shape, strides, zero-copy slicing, cloning)
│   ├── model.ts              # ModelConfig and ModelWeights interfaces
│   ├── hooks.ts              # HookRegistry with chained interceptors
│   ├── loader.ts             # Parser for llama2.c .bin format (zero-copy Float32Array views)
│   ├── tokenizer.ts          # SentencePiece BPE tokenizer parser and decoder
│   ├── forward.ts            # Stepped forward-pass generator (forwardPass) and un-stepped forward()
│   ├── interventions.ts      # Intervention implementations (zeroAblateHead, patchActivation, etc.)
│   ├── analysis.ts           # Comparative ablation analysis utility (compareHeadAblation)
│   └── ops/                  # Pure numerical primitives (matmul, softmax, rmsnorm, rope, swiglu)
├── bridge/          # Framework-independent state orchestration
│   ├── observable.ts         # Minimal store implementation fulfilling the Svelte store contract
│   └── controller.ts         # ForwardController with requestAnimationFrame scheduling
└── ui/              # Reactive interface components (Svelte 4 + Tailwind CSS)
    └── components/
        ├── HeroSection.svelte          # Landing explainer with animated forward-pass motif
        ├── WorkbenchToolbar.svelte     # Prompt input, presets, transport controls, token tape
        ├── NarrativeBar.svelte         # Plain-language live narration of the current phase
        ├── ArchitecturePipeline.svelte # Stage-by-stage journey map with the traveling token
        ├── ResidualStreamView.svelte   # SVG-based residual stream activation inspector
        ├── AttentionMap.svelte         # Per-head attention weight rows (Attention Field)
        ├── StoryStage.svelte           # Main experiment stage: stepped run + ablation comparison
        ├── GuidedTour.svelte           # First-visit guided tour overlay
        ├── MiniTransport.svelte        # Compact play/step controls embedded in the stage
        ├── InterventionPanel.svelte    # Zero-ablation bench wrapping HeadGrid + inline logit comparison
        ├── HeadGrid.svelte             # 36-square attention head importance map (Circuit Map)
        └── LogitWaterfall.svelte       # (unused) earlier baseline vs. intervened comparison component
    └── transport.ts                  # Playback speed ladder and shared transport state
```

- **Engine (`src/engine/`)**: Has zero DOM or UI dependencies. Matrix operations write into pre-allocated scratch buffers following the memory layout of `llama2.c` (`run.c`). Eighty-seven named hook points allow intermediate tensors to be read or replaced.
- **Bridge (`src/bridge/`)**: Exposes observable state conforming to the Svelte store contract (`subscribe`, `get`, `set`) without importing Svelte packages. A controller manages generator execution and yields control to the browser event loop using a `requestAnimationFrame` trampoline.
- **UI (`src/ui/`)**: Built in Svelte 4. Renders reactive components for tokenization, stepping state, interactive residual stream activations (via SVG), and side-by-side logit perturbation tables.

---

## 3. Model Details

The tool targets the **stories15M** checkpoint from Andrej Karpathy's [tinyllamas repository on Hugging Face](https://huggingface.co/karpathy/tinyllamas) (MIT License), trained on the synthetic TinyStories dataset.

- **Architecture**: Llama-2 decoder (RMSNorm, Rotary Positional Embeddings, SwiGLU FFN activation, shared token embedding and unembedding classifier)
- **Parameters**: 15.2M
- **Hyperparameters**:
  - Layers ($L$): 6
  - Attention query heads ($H$): 6
  - Key/Value heads ($KV$): 6
  - Model dimension ($d$): 288
  - Hidden FFN dimension ($d_{ffn}$): 768
  - Vocabulary size ($V$): 32,000 (SentencePiece BPE)
  - Max sequence length: 256 tokens
  - Checkpoint size: ~58.00 MB unquantized float32 binary format

---

## 4. Local Development and Testing

### Requirements
- Node.js >= 18.0.0
- npm >= 9.0.0

### Setup and Verification
```bash
# Install dependencies
npm install

# Run unit test suite (tensor math, ops, hooks, stepping)
npm test

# Type-check TypeScript sources
npm run typecheck

# Download model/tokenizer cache and verify baseline forward pass
npm run verify

# Verify head ablation perturbation against baseline
npm run verify:interventions
```

### Running the Web Visualizer
```bash
npm run dev
```

### Building for Production
```bash
npm run build
```

---

## 5. Correctness Verification

To confirm numerical alignment with the reference C implementation (`run.c`), a single forward pass on the beginning-of-sequence token `1` (`<s>`) at position `0` was evaluated against the unquantized `stories15M.bin` checkpoint:

```
Top 5 predictions:
  #1: token_id=9038 ("Once") logit=12.2900
  #2: token_id=3118 ("One")  logit=10.5333
  #3: token_id=365  ("L")    logit=8.4984
  #4: token_id=4335 ("Tom")  logit=8.0649
  #5: token_id=11230 ("Anna") logit=7.6199
```

This top-token distribution reflects the TinyStories training objective, in which narrative sequences characteristically open with `"Once upon a time"` or `"One day"`.

---

## 6. Supported Interventions

Interventions are implemented as modular `HookFn` callbacks registered against designated hook points. **Only zero ablation is exposed in the interface** (via a clean-run vs. ablated-run comparison); mean ablation, activation patching, and steering are engine-level functions — they are not wired to any UI control and were not used in the sweep below. Verification is against an independent NumPy reference implementation (see `verification/README.md`): zero ablation is verified in full; for mean ablation and steering only the application of a supplied vector is verified — how a real mean or steering vector is produced is not verified; activation patching is verified only for single-position attachment, and sequence-wide patching differs in 30 of 60 measured cases.

- **Zero-Ablation (`zeroAblateHead`)**: Zeros the output slice corresponding to a targeted attention head at `layer.L.attn.head_out` (dimensions $[h \cdot d_{head}, (h+1) \cdot d_{head})$) before the linear projection $W_O$.
- **Mean-Ablation (`meanAblateHead`)**: Replaces a head's output slice with a precomputed mean vector or baseline scalar to avoid sending out-of-distribution zero vectors into downstream layers.
- **Activation Patching (`patchActivation`)**: Overwrites the activation tensor at an arbitrary hook point with an activation tensor cached from a different prompt run (useful for causal tracing of specific facts or tokens).
- **Steering Vector Injection (`addSteeringVector`)**: Adds an offset vector scaled by a hyperparameter $\alpha$ ($\vec{x} \leftarrow \vec{x} + \alpha \vec{v}$) into the residual stream at either `attn.resid` or `ffn.resid`.

---

## 7. Ablation Sweep: Which Heads Matter, and When

All 36 heads were zero-ablated across 10 story-style prompts at 3 positions each (BOS, mid-prompt, final prompt token): 30 samples, 1,080 ablated runs (plus 30 baseline passes). Impact is measured as $\|\Delta\text{logits}\|_2$ between the baseline and ablated output at that position. Raw data: `scripts/ablation_sweep_results.json` (reproduce with `npx tsx scripts/ablation_sweep.ts`; per-sample values and winners in `scripts/per_sample_impacts.json`).

Top 12 heads by mean impact. All attention shares below are computed on the 20 non-BOS samples only — the 10 BOS-position samples trivially put weight 1.0 on position 0 and would inflate the averages:

| Head | Mean $\Delta$ (all) | Mean $\Delta$ (non-BOS) | In top 5 (non-BOS) | Attn → start | Attn → prev | Attn → self |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **L5:H4** | **288.3** | **285.4** | **75%** | 0.36 | 0.13 | 0.17 |
| L0:H5 | 137.0 | 190.1 | 50% | 0.30 | 0.12 | 0.30 |
| L0:H3 | 122.7 | 162.0 | 35% | 0.13 | **0.51** | 0.18 |
| L0:H2 | 118.1 | 163.5 | 40% | 0.23 | 0.24 | 0.17 |
| L0:H4 | 117.1 | 156.4 | 35% | 0.18 | 0.37 | 0.26 |
| L1:H5 | 109.0 | 139.5 | 30% | 0.13 | 0.22 | 0.19 |
| L3:H1 | 105.4 | 125.0 | 35% | 0.55 | 0.09 | 0.12 |
| L4:H0 | 104.5 | 106.9 | 15% | 0.30 | 0.11 | 0.12 |
| L5:H3 | 86.3 | 119.5 | 20% | 0.08 | 0.33 | 0.30 |
| L3:H3 | 85.4 | 111.9 | 30% | 0.23 | 0.24 | 0.09 |
| L0:H1 | 83.3 | 108.1 | 15% | 0.50 | 0.13 | 0.10 |
| L1:H4 | 83.0 | 115.1 | 15% | 0.13 | 0.32 | 0.14 |

Bottom 3 by non-BOS mean impact: **L5:H1** (27.2, attn→start 0.76), **L2:H3** (39.6), **L4:H2** (42.6, attn→start 0.80).

### Findings

**1. L5:H4 is a consistently high-impact head; the original result was real, not an outlier.** It is the top-impact head in all 10 BOS conditions and in 8 of 20 non-BOS samples, and ranks in the top 5 in 75% of non-BOS samples. Its mean non-BOS impact (285.4) is ~1.5× the second-ranked head (L0:H5, 190.1). However, the original single-point comparison overstated the gap: vs. L0:H0 the sweep shows ~2.7×, not ~25×, because impact varies substantially by context ($\sigma \approx 133$). *Head indices are specific to this checkpoint; nothing here should be read as "head (5,4) matters" in other models.*

**2. High start-token attention is associated with low impact, but is not sufficient for it.** On the 20 non-BOS samples, the two heads with the highest start-token attention share — L4:H2 (0.80) and L5:H1 (0.76) — rank 34th and 36th of 36 by mean impact. The third-highest, L0:H0 (0.70), ranks 14th, and other high-sink heads are spread through the middle (L4:H3 0.55 → 27th, L4:H1 0.56 → 32nd, L3:H1 0.55 → 7th). So "attention sink" describes a tendency, not a rule. **L5:H4 is still the instructive exception** — it puts 0.36 on the start token, the most sink-like attention pattern of any high-impact head, yet tops the impact table. *Hypothesis: the sink heads treat the start token as a place to park probability mass, while L5:H4's start-token attention carries real signal into the output projection. What distinguishes it functionally (e.g., what it writes via its value/output vectors) is unresolved.*

**3. L0:H3 and L2:H0 behave like "previous-token heads."** They place 0.51 and 0.56 of their mean attention on the immediately preceding token, the largest such fractions in the model and carry real weight (non-BOS means 162.0 and 102.0). This resembles the previous-token component described in the induction-heads literature (the first half of the "previous token → copy" circuit), though we have not demonstrated the copying half here.

### Limitations

- **This is one 15M-parameter model trained only on TinyStories.** Every claim above is about `stories15M`, not transformers in general. Claiming more would require repeating the sweep on the other tinyllamas checkpoints (stories42M, stories110M) and on non-story text.
- **L2 norm measures magnitude, not meaning.** A large $\|\Delta\text{logits}\|_2$ says the head matters to the output distribution, not *what feature* it encodes. Naming what L5:H4 computes would need activation-level analysis (e.g., value-vector inspection or feature-level ablations), not just output shifts.
- **Zero-ablation is blunt.** It removes the head's output entirely rather than isolating what it writes. The high variance across positions ($\sigma/\mu \approx 0.5$) means most heads matter *in context*, not categorically.
- **Sample size**: 30 conditions over 10 prompts, all in the TinyStories register. The 10 BOS conditions are the identical computation (prompt-independent), so non-BOS stats are reported separately where they differ.

---

## 8. Limitations

- **Small Model Scale (15.2M Parameters)**: Unlike larger models (e.g., Llama-2 7B/70B), small models exhibit heavy polysemanticity. Attention heads frequently multiplex multiple syntactic and associative functions, making clean mechanistic isolation of isolated circuits challenging.
- **Dataset Specialization**: `stories15M` was trained exclusively on the synthetic TinyStories dataset. Its representations capture simple narrative English syntax and basic vocabulary, but do not generalize to open-domain knowledge, complex reasoning, or multi-turn dialogue.
- **Synchronous Computation**: While the controller yields to the browser's render loop via `requestAnimationFrame` between layer steps, the tensor operations within each step execute synchronously on the main JavaScript thread. Measured in Node 22 on an Apple M1 Pro (not in a browser): ~1.0 ms per yielded phase step (median, 13 steps per token; p95 1.3 ms) and ~25 ms for a whole token's forward pass (median 24.5 ms over 192 calls, positions 0–63). Running larger models smoothly will require migrating heavy matmuls to Web Workers or WebGPU.
- **No learning evaluation**: This tool is designed for teaching; it has not yet been tested with learners, and no learning-outcome claims are made.

---

## 9. License

This project is released under the [MIT License](LICENSE).  
The underlying `stories15M.bin` model weights are authored by Andrej Karpathy and distributed under the [MIT License](https://huggingface.co/karpathy/tinyllamas).
