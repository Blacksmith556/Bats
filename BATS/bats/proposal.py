"""
BATS Proposal Layer

Generates CFG recommendations based on drift analysis.
Proposals are suggestions that can be overridden by the Controller.
"""

from dataclasses import dataclass
from typing import Optional

from .drift import DriftTrendDetector


@dataclass
class Proposal:
    """CFG proposal for a single step."""
    want_cfg: bool
    confidence: float
    source: str


class ProposalLayer:
    """
    Proposal Layer: Generates CFG recommendations based on drift trends.
    
    The proposal layer monitors the denoising trajectory and suggests
    CFG allocation based on the current phase:
    - Warmup: Always suggest CFG
    - Structure: Suggest CFG (drift not rising)
    - Refinement: Suggest SINGLE (drift rising)
    
    Note: Proposals are suggestions only. The Controller has final authority.
    """
    
    def __init__(
        self,
        warmup_steps: int = 10,
        window_size: int = 5,
        min_rise_ratio: float = 0.75,
    ):
        """
        Args:
            warmup_steps: Number of initial steps that always use CFG
            window_size: Drift trend detection window size
            min_rise_ratio: Threshold for detecting rising drift
        """
        self.warmup_steps = warmup_steps
        
        self.detector = DriftTrendDetector(
            window_size=window_size,
            min_rise_ratio=min_rise_ratio,
            min_steps_before_check=warmup_steps,
        )
        
        self.discovered_cutoff: Optional[int] = None
    
    def propose(self, step: int, drift: float) -> Proposal:
        """
        Generate proposal for current step.
        
        Args:
            step: Current step index (0-indexed)
            drift: Current drift value
        
        Returns:
            Proposal with CFG recommendation
        """
        structure_ended = self.detector.update(drift, step)
        
        if structure_ended and self.discovered_cutoff is None:
            self.discovered_cutoff = step
        
        # Warmup: Must CFG
        if step < self.warmup_steps:
            return Proposal(want_cfg=True, confidence=1.0, source="warmup")
        
        # Structure: Suggest CFG (drift not rising)
        if not structure_ended:
            return Proposal(want_cfg=True, confidence=0.8, source="structure")
        
        # Refinement: Suggest SINGLE (drift rising)
        return Proposal(want_cfg=False, confidence=0.0, source="refinement")
    
    def reset(self):
        """Reset proposal layer state."""
        self.detector.reset()
        self.discovered_cutoff = None
