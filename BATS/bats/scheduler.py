"""
BATS Scheduler

Main scheduler that combines Proposal Layer and Controller for CFG allocation.
"""

import torch
import gc
import numpy as np
from typing import Tuple, Dict, Any, Optional

from .drift import compute_latent_drift
from .proposal import ProposalLayer
from .controller import Controller


class BATSScheduler:
    """
    BATS Scheduler: Budget-Aware Timestep Selection
    
    Combines Proposal Layer (drift-based recommendations) with
    Controller (budget constraints) for adaptive CFG allocation.
    
    Usage:
        scheduler = BATSScheduler(total_steps=50, target_budget=90)
        
        for t in range(total_steps):
            use_cfg, reason = scheduler.step(latents, prev_latents, t)
            # ... perform denoising step ...
            scheduler.update(use_cfg)
    """
    
    def __init__(
        self,
        total_steps: int,
        target_budget: float,
        warmup_steps: int = 10,
        window_size: int = 5,
        min_rise_ratio: float = 0.75,
    ):
        """
        Args:
            total_steps: Total number of denoising steps (T)
            target_budget: Target NFE budget (B)
            warmup_steps: Initial steps that always use CFG
            window_size: Drift trend detection window
            min_rise_ratio: Threshold for detecting rising drift
        """
        self.total_steps = total_steps
        self.target_budget = target_budget
        
        self.proposal_layer = ProposalLayer(
            warmup_steps=warmup_steps,
            window_size=window_size,
            min_rise_ratio=min_rise_ratio,
        )
        
        self.controller = Controller(total_steps, target_budget)
    
    def step(self, latents: torch.Tensor, prev_latents: Optional[torch.Tensor], step: int) -> Tuple[bool, str]:
        """
        Decide CFG allocation for current step.
        
        Args:
            latents: Current latent tensor
            prev_latents: Previous latent tensor
            step: Current step index
        
        Returns:
            Tuple of (use_cfg, reason)
        """
        drift = compute_latent_drift(latents, prev_latents)
        proposal = self.proposal_layer.propose(step, drift)
        use_cfg, reason = self.controller.decide(step, proposal, drift)
        return use_cfg, reason
    
    def update(self, use_cfg: bool):
        """Update state after step execution."""
        self.controller.update(use_cfg)
    
    @property
    def nfe(self) -> int:
        """Current NFE count."""
        return self.controller.nfe
    
    @property
    def cfg_count(self) -> int:
        """Current CFG step count."""
        return self.controller.cfg_count
    
    @property
    def discovered_cutoff(self) -> Optional[int]:
        """Discovered cutoff step (if detected)."""
        return self.proposal_layer.discovered_cutoff
    
    def get_cfg_distribution(self) -> Dict[str, int]:
        """Get CFG distribution across phases."""
        return self.controller.get_cfg_distribution()
    
    def summary(self) -> str:
        """Generate summary string."""
        base = self.controller.summary()
        cutoff_info = f"\nDiscovered Cutoff: step {self.discovered_cutoff}" if self.discovered_cutoff else "\nDiscovered Cutoff: not detected"
        return base + cutoff_info
    
    def reset(self):
        """Reset scheduler state."""
        self.proposal_layer.reset()
        self.controller.reset()


def denoise_with_bats(
    pipe,
    prompt: str,
    target_budget: float,
    seed: int = 42,
    num_inference_steps: int = 50,
    guidance_scale: float = 6.0,
    warmup_steps: int = 10,
    verbose: bool = True,
) -> Tuple[np.ndarray, BATSScheduler]:
    """
    Run denoising with BATS scheduler.
    
    Args:
        pipe: CogVideoXPipeline instance
        prompt: Text prompt
        target_budget: Target NFE budget
        seed: Random seed
        num_inference_steps: Number of denoising steps
        guidance_scale: CFG guidance scale
        warmup_steps: Initial CFG warmup steps
        verbose: Print progress
    
    Returns:
        Tuple of (video_np, scheduler)
    """
    device = pipe.device
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"BATS | Budget={target_budget} | Warmup={warmup_steps}")
        print(f"{'='*70}")
    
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
    
    scheduler = BATSScheduler(
        num_inference_steps, target_budget,
        warmup_steps=warmup_steps,
    )
    prev_latents = None
    
    with torch.no_grad():
        for i, t in enumerate(timesteps):
            use_cfg, reason = scheduler.step(latents, prev_latents, i)
            prev_latents = latents.clone()
            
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
            else:
                noise_pred = pipe.transformer(
                    hidden_states=latent_model_input,
                    encoder_hidden_states=prompt_embeds,
                    timestep=t.expand(1),
                    image_rotary_emb=image_rotary_emb,
                    return_dict=False
                )[0]
            
            latents = pipe.scheduler.step(noise_pred, t, latents, **extra_step_kwargs, return_dict=False)[0]
            scheduler.update(use_cfg)
            
            if verbose and (i % 5 == 0 or i == num_inference_steps - 1):
                print(f"Step {i+1:2}/{num_inference_steps} | {'CFG' if use_cfg else 'SGL'} | {reason:<35} | NFE={scheduler.nfe}")
    
    if verbose:
        print(scheduler.summary())
    
    with torch.no_grad():
        video = pipe.decode_latents(latents)
        video = pipe.video_processor.postprocess_video(video=video, output_type="np")[0]
    
    return video, scheduler
