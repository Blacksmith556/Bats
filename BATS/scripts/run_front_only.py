#!/usr/bin/env python3
"""
Front-Only Baseline

CFG applied to first K steps only (fixed cutoff).

Usage:
    python scripts/run_front_only.py --prompt "A cat walking in a garden" --budget 90
"""

import argparse
import os
import sys
import json
import torch
import gc
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bats import save_video, cleanup


def denoise_front_only(
    pipe,
    prompt: str,
    target_budget: float,
    seed: int = 42,
    num_inference_steps: int = 50,
    guidance_scale: float = 6.0,
    verbose: bool = True,
):
    """Run denoising with front-only CFG allocation."""
    device = pipe.device
    total_cfg = int(target_budget - num_inference_steps)
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"Front-Only | Budget={target_budget} | CFG steps=0-{total_cfg-1}")
        print(f"{'='*70}")
    
    generator = torch.Generator(device=device).manual_seed(seed)
    
    prompt_embeds, negative_prompt_embeds = pipe.encode_prompt(
        prompt=prompt, negative_prompt=None, do_classifier_free_guidance=True,
        num_videos_per_prompt=1, device=device,
    )
    
    pipe.scheduler.set_timesteps(num_inference_steps, device=device)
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
    cfg_count = 0
    
    with torch.no_grad():
        for i, t in enumerate(pipe.scheduler.timesteps):
            use_cfg = (i < total_cfg)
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
                cfg_count += 1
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
            
            if verbose and (i % 10 == 0 or i == num_inference_steps - 1):
                print(f"Step {i+1:2}/{num_inference_steps} | {'CFG' if use_cfg else 'SGL'} | NFE={nfe}")
    
    if verbose:
        print(f"\nFront-Only: CFG={cfg_count}, NFE={nfe}")
    
    with torch.no_grad():
        video = pipe.decode_latents(latents)
        video = pipe.video_processor.postprocess_video(video=video, output_type="np")[0]
    
    return video, {'nfe': nfe, 'cfg_count': cfg_count, 'cutoff': total_cfg}


def main():
    parser = argparse.ArgumentParser(description="Run Front-Only baseline")
    parser.add_argument("--prompt", type=str, default="A cat walking in a garden")
    parser.add_argument("--budget", type=float, default=90)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance_scale", type=float, default=6.0)
    parser.add_argument("--output_dir", type=str, default="outputs/videos")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    from bats import load_pipeline
    
    print("=" * 70)
    print("Front-Only Baseline")
    print("=" * 70)
    
    print("\n[1] Loading pipeline...")
    pipe = load_pipeline()
    
    print("\n[2] Running Front-Only denoising...")
    video, info = denoise_front_only(
        pipe=pipe,
        prompt=args.prompt,
        target_budget=args.budget,
        seed=args.seed,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        verbose=not args.quiet,
    )
    
    output_path = os.path.join(args.output_dir, f"front_only_b{int(args.budget)}_s{args.seed}.mp4")
    save_video(video, output_path)
    
    metadata = {
        "method": "front_only",
        "prompt": args.prompt,
        "budget": args.budget,
        "seed": args.seed,
        "nfe": info['nfe'],
        "cfg_count": info['cfg_count'],
        "cutoff": info['cutoff'],
    }
    
    metadata_path = os.path.join(args.output_dir, f"front_only_b{int(args.budget)}_s{args.seed}.json")
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\n✓ Output: {output_path}")
    
    del pipe
    cleanup()
    
    return video, info


if __name__ == "__main__":
    main()
