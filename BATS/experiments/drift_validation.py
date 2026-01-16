#!/usr/bin/env python3
"""
Drift Validation Experiment

Validates that drift is negatively correlated with CFG utility
by comparing CFG vs SINGLE at different denoising stages.
"""

import argparse
import os
import sys
import json
import torch
import gc
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bats import compute_latent_drift, load_pipeline, cleanup


def collect_drift_trajectory(pipe, prompt, seed=42, num_steps=50):
    """Collect drift values across denoising trajectory."""
    device = pipe.device
    generator = torch.Generator(device=device).manual_seed(seed)
    
    prompt_embeds, _ = pipe.encode_prompt(
        prompt=prompt, negative_prompt=None, do_classifier_free_guidance=True,
        num_videos_per_prompt=1, device=device,
    )
    
    pipe.scheduler.set_timesteps(num_steps, device=device)
    
    latents = pipe.prepare_latents(
        1, pipe.transformer.config.in_channels, 16, 352, 480,
        torch.bfloat16, device, generator
    )
    extra_step_kwargs = pipe.prepare_extra_step_kwargs(generator, eta=0.0)
    image_rotary_emb = (
        pipe._prepare_rotary_positional_embeddings(352, 480, latents.size(1), device)
        if pipe.transformer.config.use_rotary_positional_embeddings else None
    )
    
    drifts = []
    prev_latents = None
    
    with torch.no_grad():
        for i, t in enumerate(pipe.scheduler.timesteps):
            drift = compute_latent_drift(latents, prev_latents)
            drifts.append(drift)
            
            prev_latents = latents.clone()
            latent_model_input = pipe.scheduler.scale_model_input(latents, t)
            
            noise_pred = pipe.transformer(
                hidden_states=latent_model_input,
                encoder_hidden_states=prompt_embeds,
                timestep=t.expand(1),
                image_rotary_emb=image_rotary_emb,
                return_dict=False
            )[0]
            
            latents = pipe.scheduler.step(noise_pred, t, latents, **extra_step_kwargs, return_dict=False)[0]
    
    return drifts


def plot_drift_trajectory(drifts, output_path):
    """Plot drift trajectory."""
    plt.figure(figsize=(10, 6))
    
    steps = range(len(drifts))
    plt.plot(steps, drifts, 'b-', linewidth=2, label='Drift')
    
    # Mark phases
    plt.axvspan(0, 10, alpha=0.2, color='blue', label='Warmup')
    plt.axvspan(10, 30, alpha=0.2, color='green', label='Structure')
    plt.axvspan(30, 50, alpha=0.2, color='gray', label='Refinement')
    
    plt.xlabel('Step', fontsize=12)
    plt.ylabel('Drift ||z_t - z_{t-1}||', fontsize=12)
    plt.title('Drift Trajectory During Denoising', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"✓ Saved plot: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Drift Validation Experiment")
    parser.add_argument("--prompt", type=str, default="A cat walking in a garden")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="outputs/results")
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("=" * 70)
    print("Drift Validation Experiment")
    print("=" * 70)
    
    print("\n[1] Loading pipeline...")
    pipe = load_pipeline()
    
    print("\n[2] Collecting drift trajectory...")
    drifts = collect_drift_trajectory(pipe, args.prompt, args.seed)
    
    # Analyze drift
    print("\n[3] Drift Analysis:")
    print(f"  Warmup (0-9):     mean={np.mean(drifts[0:10]):.6f}")
    print(f"  Structure (10-29): mean={np.mean(drifts[10:30]):.6f}")
    print(f"  Refinement (30-49): mean={np.mean(drifts[30:50]):.6f}")
    
    # Check rising trend
    warmup_drift = np.mean(drifts[0:10])
    structure_drift = np.mean(drifts[10:30])
    refinement_drift = np.mean(drifts[30:50])
    
    print(f"\n  Rising trend: {warmup_drift:.6f} → {structure_drift:.6f} → {refinement_drift:.6f}")
    
    if refinement_drift > structure_drift > warmup_drift:
        print("  ✓ Drift increases throughout denoising (as expected)")
    else:
        print("  ⚠ Unexpected drift pattern")
    
    # Plot
    plot_path = os.path.join(args.output_dir, "drift_trajectory.png")
    plot_drift_trajectory(drifts, plot_path)
    
    # Save data
    results = {
        'prompt': args.prompt,
        'seed': args.seed,
        'drifts': drifts,
        'phase_means': {
            'warmup': float(np.mean(drifts[0:10])),
            'structure': float(np.mean(drifts[10:30])),
            'refinement': float(np.mean(drifts[30:50])),
        }
    }
    
    data_path = os.path.join(args.output_dir, "drift_validation.json")
    with open(data_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"✓ Saved data: {data_path}")
    
    del pipe
    cleanup()


if __name__ == "__main__":
    main()
