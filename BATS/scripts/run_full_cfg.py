#!/usr/bin/env python3
"""
Full CFG Baseline

Standard diffusion with CFG at every step (NFE = 2T).

Usage:
    python scripts/run_full_cfg.py --prompt "A cat walking in a garden"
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


def generate_full_cfg(
    pipe,
    prompt: str,
    seed: int = 42,
    num_inference_steps: int = 50,
    guidance_scale: float = 6.0,
    verbose: bool = True,
):
    """Generate video with full CFG (standard diffusion)."""
    device = pipe.device
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"Full CFG | Steps={num_inference_steps} | NFE={2*num_inference_steps}")
        print(f"{'='*70}")
    
    generator = torch.Generator(device=device).manual_seed(seed)
    
    video_output = pipe(
        prompt=prompt,
        num_frames=16,
        height=352,
        width=480,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        generator=generator,
    )
    
    video = video_output.frames[0]
    video_np = np.array([np.array(f) for f in video])
    
    if verbose:
        print(f"Full CFG: NFE={2*num_inference_steps}")
    
    return video_np, {'nfe': 2 * num_inference_steps, 'cfg_count': num_inference_steps}


def main():
    parser = argparse.ArgumentParser(description="Run Full CFG baseline")
    parser.add_argument("--prompt", type=str, default="A cat walking in a garden")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance_scale", type=float, default=6.0)
    parser.add_argument("--output_dir", type=str, default="outputs/videos")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    from bats import load_pipeline
    
    print("=" * 70)
    print("Full CFG Baseline (Reference)")
    print("=" * 70)
    
    print("\n[1] Loading pipeline...")
    pipe = load_pipeline()
    
    print("\n[2] Running Full CFG generation...")
    video, info = generate_full_cfg(
        pipe=pipe,
        prompt=args.prompt,
        seed=args.seed,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        verbose=not args.quiet,
    )
    
    output_path = os.path.join(args.output_dir, f"full_cfg_s{args.seed}.mp4")
    save_video(video, output_path)
    
    metadata = {
        "method": "full_cfg",
        "prompt": args.prompt,
        "seed": args.seed,
        "steps": args.steps,
        "nfe": info['nfe'],
        "cfg_count": info['cfg_count'],
    }
    
    metadata_path = os.path.join(args.output_dir, f"full_cfg_s{args.seed}.json")
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\n✓ Output: {output_path}")
    
    del pipe
    cleanup()
    
    return video, info


if __name__ == "__main__":
    main()
