"""
BATS Drift Module

Drift computation and trend detection for structure-to-refinement transition.
"""

import torch
import torch.nn.functional as F
from typing import List, Optional


def compute_latent_drift(latents: torch.Tensor, prev_latents: Optional[torch.Tensor], pool_size: int = 4) -> float:
    """
    Compute latent drift: ||z_t - z_{t-1}||_1
    
    Args:
        latents: Current latent tensor
        prev_latents: Previous latent tensor (None for first step)
        pool_size: Spatial pooling size to reduce noise
    
    Returns:
        Drift value (scalar)
    """
    if prev_latents is None:
        return 0.0
    
    if latents.dim() == 5:
        B, C, T, H, W = latents.shape
        x_cur = latents.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        x_prev = prev_latents.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
    else:
        x_cur = latents
        x_prev = prev_latents
    
    cur_lp = F.avg_pool2d(x_cur, kernel_size=pool_size, stride=pool_size)
    prev_lp = F.avg_pool2d(x_prev, kernel_size=pool_size, stride=pool_size)
    
    drift = (cur_lp - prev_lp).abs().mean().item()
    return drift


class DriftTrendDetector:
    """
    Detects when drift begins to consistently rise (structure -> refinement transition).
    
    The detector monitors the drift EMA and fires when the rise ratio
    exceeds a threshold over a sliding window.
    """
    
    def __init__(
        self,
        window_size: int = 5,
        min_rise_ratio: float = 0.75,
        ema_beta: float = 0.3,
        min_steps_before_check: int = 10,
    ):
        """
        Args:
            window_size: Size of sliding window for trend detection
            min_rise_ratio: Minimum ratio of rising steps to trigger
            ema_beta: EMA smoothing coefficient
            min_steps_before_check: Minimum steps before checking for cutoff
        """
        self.window_size = window_size
        self.min_rise_ratio = min_rise_ratio
        self.ema_beta = ema_beta
        self.min_steps_before_check = min_steps_before_check
        
        self.raw_history: List[float] = []
        self.ema_history: List[float] = []
        self.ema: Optional[float] = None
        
        self.structure_ended = False
        self.cutoff_step: Optional[int] = None
    
    def update(self, drift: float, step: int) -> bool:
        """
        Update detector with new drift value.
        
        Args:
            drift: Current drift value
            step: Current step index
        
        Returns:
            True if structure formation has ended
        """
        self.raw_history.append(drift)
        
        if drift > 0:
            if self.ema is None:
                self.ema = drift
            else:
                self.ema = (1 - self.ema_beta) * self.ema + self.ema_beta * drift
        
        self.ema_history.append(self.ema if self.ema else drift)
        
        if self.structure_ended:
            return True
        
        if step < self.min_steps_before_check:
            return False
        
        if self._is_rising():
            self.structure_ended = True
            self.cutoff_step = step
            return True
        
        return False
    
    def _is_rising(self) -> bool:
        """Check if drift EMA is consistently rising."""
        if len(self.ema_history) < self.window_size:
            return False
        
        recent = self.ema_history[-self.window_size:]
        rise_count = sum(1 for i in range(1, len(recent)) if recent[i] > recent[i-1])
        rise_ratio = rise_count / (self.window_size - 1)
        return rise_ratio >= self.min_rise_ratio
    
    def reset(self):
        """Reset detector state."""
        self.raw_history = []
        self.ema_history = []
        self.ema = None
        self.structure_ended = False
        self.cutoff_step = None
