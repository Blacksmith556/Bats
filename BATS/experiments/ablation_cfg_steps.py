#!/usr/bin/env python3
"""
Ablation Study: CFG Steps vs Quality

Tests different CFG step counts (contiguous from step 0) to validate
that early CFG steps are most effective.

Phases (50 steps total):
- Step 0-9:   Warmup
- Step 10-19: Mid-Early (first half)
- Step 20-29: Mid-Early (second half)
- Step 30-39: Mid-Late (first half)
- Step 40-49: Mid-Late (second half)
"""

import argparse
import os
import sys
import json
import torch
import gc
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bats import save_video, compute_ssim, compute_psnr, load_pipeline, cleanup


def denoise_fixed_cfg(pipe, prompt, cfg_steps, seed=42, num_inference_steps=50, guidance_scale=6.0, verbose=True):
    """Run denoising with fixed first N steps using CFG."""
    device = pipe.device
    
    if verbose:
        print(f"\n{'='*50}")
        print(f"Fixed CFG | First {cfg_steps} steps")
        print(f"{'='*50}")
    
    generator = torch.Generator(device=device).manual_seed(seed)
    
    prompt_embeds, negative_prompt_embeds = pipe.encode_prompt(
        prompt=prompt, negative_prompt=None, do_classifier_free_guidance=True,
        num_videos_per_prompt=1, device=device,
    )
    
    pipe.scheduler.set_timesteps(num_inference_steps, device=device)
    timesteps = pipe.scheduler.timesteps
    
    latents = pipe.prepare_latents(
        1, pipe.transformer.config.in_channels, 16, 352, 480,
        torch.bfloat16, device, generator
    )
    extra_step_kwargs = pipe.prepare_extra_step_kwargs(generator, eta=0.0)
    image_rotary_emb = (
        pipe._prepare_rotary_positional_embeddings(352, 480, latents.size(1), device)
        if pipe.transformer.config.use_rotary_positional_embeddings else None
    )
    
    nfe = 0
    with torch.no_grad():
        for i, t in enumerate(timesteps):
            use_cfg = (i < cfg_steps)
            latent_model_input = pipe.scheduler.scale_model_input(latents, t)
            
            if use_cfg:
                noise_pred_cond = pipe.transformer(
                    hidden_states=latent_model_input,
                    encoder_hidden_states=prompt_embeds,
                    timestep=t.expand(1),
                    image_rotary_emb=image_rotary_emb,
                    return_dict=False
                )[0]
                noise_pred_uncond = pipe.transformer(
                    hidden_states=latent_model_input,
                    encoder_hidden_states=negative_prompt_embeds,
                    timestep=t.expand(1),
                    image_rotary_emb=image_rotary_emb,
                    return_dict=False
                )[0]
                noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)
                nfe += 2
            else:
                noise_pred = pipe.transformer(
                    hidden_states=latent_model_input,
                    encoder_hidden_states=prompt_embeds,
                    timestep=t.expand(1),
                    image_rotary_emb=image_rotary_emb,
                    return_dict=False
                )[0]
                nfe += 1
            
            latents = pipe.scheduler.step(noise_pred, t, latents, **extra_step_kwargs, return_dict=False)[0]
    
    budget = cfg_steps * 2 + (num_inference_steps - cfg_steps)
    if verbose:
        print(f"CFG steps: {cfg_steps}, NFE: {nfe}, Budget: {budget}")
    
    with torch.no_grad():
        video = pipe.decode_latents(latents)
        video = pipe.video_processor.postprocess_video(video=video, output_type="np")[0]
    
    return video, nfe, budget


def generate_baseline(pipe, prompt, seed=42, num_steps=50):
    """Generate full CFG baseline."""
    generator = torch.Generator(device=pipe.device).manual_seed(seed)
    video = pipe(
        prompt=prompt, num_frames=16, height=352, width=480,
        num_inference_steps=num_steps, guidance_scale=6.0, generator=generator
    ).frames[0]
    video_np = np.array([np.array(f) for f in video])
    return video_np


def main():
    parser = argparse.ArgumentParser(description="CFG Steps Ablation Study")
    parser.add_argument("--prompt", type=str, default="A cat walking in a garden")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="outputs/results")
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # CFG steps to test
    cfg_steps_list = [10, 15, 20, 25, 30, 35, 40]
    
    print("=" * 70)
    print("Ablation Study: CFG Steps vs Quality")
    print("=" * 70)
    print("\nPhase breakdown (50 steps):")
    print("  Step 0-9:   Warmup")
    print("  Step 10-19: Mid-Early (first half)")
    print("  Step 20-29: Mid-Early (second half)")
    print("  Step 30-39: Mid-Late (first half)")
    print("  Step 40-49: Mid-Late (second half)")
    
    print("\n[1] Loading pipeline...")
    pipe = load_pipeline()
    
    print("\n[2] Generating baseline (full CFG)...")
    baseline = generate_baseline(pipe, args.prompt, args.seed)
    
    results = []
    for cfg_steps in cfg_steps_list:
        video, nfe, budget = denoise_fixed_cfg(pipe, args.prompt, cfg_steps, args.seed)
        ssim = compute_ssim(video, baseline)
        psnr = compute_psnr(video, baseline)
        
        results.append({
            'cfg_steps': cfg_steps,
            'budget': budget,
            'nfe': nfe,
            'ssim': round(ssim, 4),
            'psnr': round(psnr, 2),
        })
        
        print(f"\n>>> CFG={cfg_steps} steps | Budget={budget} | SSIM={ssim:.4f} | PSNR={psnr:.2f}")
        
        gc.collect()
        torch.cuda.empty_cache()
    
    # Summary
    print("\n" + "=" * 70)
    print("Ablation Results Summary")
    print("=" * 70)
    print(f"{'CFG Steps':<12} {'Budget':<10} {'SSIM':<10} {'PSNR':<10} {'Δ SSIM':<10}")
    print("-" * 70)
    
    prev_ssim = 0
    for r in results:
        delta = r['ssim'] - prev_ssim
        delta_str = f"+{delta:.4f}" if prev_ssim > 0 else "-"
        print(f"{r['cfg_steps']:<12} {r['budget']:<10} {r['ssim']:<10.4f} {r['psnr']:<10.2f} {delta_str:<10}")
        prev_ssim = r['ssim']
    
    # Marginal gains
    print("\n" + "-" * 70)
    print("Marginal Gains (per 5 CFG steps):")
    for i in range(1, len(results)):
        prev = results[i-1]
        curr = results[i]
        delta_ssim = curr['ssim'] - prev['ssim']
        delta_budget = curr['budget'] - prev['budget']
        efficiency = delta_ssim / delta_budget if delta_budget > 0 else 0
        print(f"  Step {prev['cfg_steps']}-{curr['cfg_steps']-1}: ΔSSIM={delta_ssim:+.4f}, Efficiency={efficiency:.5f}")
    
    # Save results
    output_path = os.path.join(args.output_dir, "ablation_cfg_steps.json")
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Results saved to {output_path}")
    
    del pipe
    cleanup()


if __name__ == "__main__":
    main()
