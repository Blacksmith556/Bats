# BATS: Budget-Aware Timestep Selection

A training-free framework for adaptive CFG allocation in video diffusion models.

## Key Insight

CFG effectiveness varies dramatically across the denoising trajectory:
- **Early steps (low drift)**: CFG is essential for semantic anchoring
- **Late steps (high drift)**: CFG has diminishing returns

BATS detects the structure-to-refinement transition through drift monitoring and concentrates CFG budget in early steps where it is most effective.

## Architecture

```
Latent z_t
    │
    ▼
Drift Estimator ──────────┐
                          ▼
                   Proposal Layer (Soft)
                   - warmup → CFG
                   - structure → CFG  
                   - refinement → SINGLE
                          │
                          ▼
                   Controller (Hard)
                   - budget_exhausted → SINGLE
                   - early_fill → CFG
                   - no_late_after → SINGLE
                   - else → accept proposal
                          │
                          ▼
                    CFG / SINGLE
```

**Key Point**: Proposal ≠ Decision. Controller can override.

## Installation

```bash
# Clone repository
git clone https://github.com/your-username/BATS.git
cd BATS

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### Run BATS

```bash
python scripts/run_bats.py \
    --prompt "A cat walking in a garden" \
    --budget 90 \
    --seed 42
```

### Run Baselines

```bash
# Full CFG (reference, NFE=100)
python scripts/run_full_cfg.py --prompt "A cat walking in a garden"

# Front-Only baseline
python scripts/run_front_only.py --prompt "A cat walking in a garden" --budget 90
```

### Python API

```python
from bats import BATSScheduler, denoise_with_bats, load_pipeline

# Load pipeline
pipe = load_pipeline()

# Run BATS
video, scheduler = denoise_with_bats(
    pipe=pipe,
    prompt="A cat walking in a garden",
    target_budget=90,
    seed=42,
)

# Check results
print(f"NFE: {scheduler.nfe}")
print(f"CFG Distribution: {scheduler.get_cfg_distribution()}")
print(f"Discovered Cutoff: {scheduler.discovered_cutoff}")
```

## Budget Guide

| Budget | NFE | Speedup | CFG Steps |
|--------|-----|---------|-----------|
| 100    | 100 | 1.0x    | 50 (full) |
| 90     | 90  | 1.11x   | 40        |
| 80     | 80  | 1.25x   | 30        |
| 70     | 70  | 1.43x   | 20        |

## Project Structure

```
BATS/
├── bats/                      # Core algorithm
│   ├── __init__.py
│   ├── controller.py          # Budget constraints (hard)
│   ├── proposal.py            # Drift-based recommendations (soft)
│   ├── drift.py               # Drift computation
│   ├── scheduler.py           # Proposal + Controller glue
│   └── utils.py               # Video saving, metrics
│
├── scripts/                   # Entry points
│   ├── run_bats.py
│   ├── run_front_only.py
│   └── run_full_cfg.py
│
├── experiments/               # Ablation studies
│   ├── ablation_cfg_steps.py
│   └── drift_validation.py
│
└── outputs/                   # Generated videos
    ├── videos/
    └── results/
```

## Method Overview

BATS solves a constrained binary optimization problem:

```
min   L({a_t})
s.t.  Σ(1 + a_t) = B
      a_t ∈ {0, 1}
```

where `a_t = 1` means CFG at step t (cost = 2 NFE), and `a_t = 0` means SINGLE (cost = 1 NFE).

### Controller Priority (Hard Constraints)

1. **Budget Exhausted**: Must use SINGLE if no CFG budget remains
2. **Early-Fill**: Must use CFG to meet budget in early window
3. **Budget Surplus**: Must use CFG if remaining budget ≥ remaining steps
4. **Proposal**: Accept Proposal Layer's recommendation
5. **Default**: Use SINGLE

### Drift-Based Structure Detection

```python
d_t = ||z_t - z_{t-1}||_1  # Latent drift

# EMA smoothing
d̄_t = (1 - β) * d̄_{t-1} + β * d_t

# Rising trend detection
r_t = (1 / (W-1)) * Σ 𝟙[d̄_i > d̄_{i-1}]

# Structure ended when r_t > τ_rise
```

## Citation

```bibtex
@article{bats2024,
  title={BATS: Budget-Aware Timestep Selection for Video Diffusion},
  author={...},
  year={2024}
}
```

## License

MIT License
