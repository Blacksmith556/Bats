#!/usr/bin/env python3
"""
BATS: Budget-Aware Timestep Selection

Main entry point for running BATS video generation.

Usage:
    python scripts/run_bats.py --prompt "A cat walking in a garden" --budget 90
"""

import argparse
import os
import sys
import json
import torch
import gc

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bats import denoise_with_bats, load_pipeline, save_video, cleanup


def main():
    parser = argparse.ArgumentParser(description="Run BATS video generation")
    parser.add_argument("--prompt", type=str, default="A cat walking in a garden",
                        help="Text prompt for video generation")
    parser.add_argument("--budget", type=float, default=90,
                        help="Target NFE budget (50-100)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--steps", type=int, default=50,
                        help="Number of denoising steps")
    parser.add_argument("--warmup", type=int, default=10,
                        help="Warmup steps (always CFG)")
    parser.add_argument("--guidance_scale", type=float, default=6.0,
                        help="CFG guidance scale")
    parser.add_argument("--output_dir", type=str, default="outputs/videos",
                        help="Output directory for videos")
    parser.add_argument("--quiet", action="store_true",
                        help="Suppress verbose output")
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("=" * 70)
    print("BATS: Budget-Aware Timestep Selection")
    print("=" * 70)
    print(f"Prompt: {args.prompt}")
    print(f"Budget: {args.budget} NFE")
    print(f"Speedup: {100 / args.budget:.2f}x")
    print("=" * 70)
    
    # Load pipeline
    print("\n[1] Loading CogVideoX pipeline...")
    pipe = load_pipeline()
    
    # Run BATS
    print("\n[2] Running BATS denoising...")
    video, scheduler = denoise_with_bats(
        pipe=pipe,
        prompt=args.prompt,
        target_budget=args.budget,
        seed=args.seed,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        warmup_steps=args.warmup,
        verbose=not args.quiet,
    )
    
    # Save video
    output_path = os.path.join(args.output_dir, f"bats_b{int(args.budget)}_s{args.seed}.mp4")
    save_video(video, output_path)
    
    # Save metadata
    dist = scheduler.get_cfg_distribution()
    metadata = {
        "prompt": args.prompt,
        "budget": args.budget,
        "seed": args.seed,
        "steps": args.steps,
        "warmup": args.warmup,
        "guidance_scale": args.guidance_scale,
        "nfe": scheduler.nfe,
        "cfg_count": scheduler.cfg_count,
        "discovered_cutoff": scheduler.discovered_cutoff,
        "cfg_distribution": dist,
    }
    
    metadata_path = os.path.join(args.output_dir, f"bats_b{int(args.budget)}_s{args.seed}.json")
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"  ✓ Saved metadata: {metadata_path}")
    
    # Summary
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"NFE: {scheduler.nfe}/{int(args.budget)}")
    print(f"CFG Distribution: Warmup={dist['warmup']}, Mid-Early={dist['mid_early']}, Mid-Late={dist['mid_late']}")
    print(f"Discovered Cutoff: step {scheduler.discovered_cutoff}")
    print(f"Output: {output_path}")
    print("=" * 70)
    
    # Cleanup
    del pipe
    cleanup()
    
    return video, scheduler


if __name__ == "__main__":
    main()
