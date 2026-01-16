"""
BATS Controller

Enforces hard budget constraints and makes final CFG allocation decisions.
The Controller has final authority over CFG decisions, potentially overriding proposals.
"""

from typing import Dict, List, Tuple, Optional

from .proposal import Proposal


class Controller:
    """
    BATS Controller: Budget-aware decision making with hard constraints.
    
    The Controller enforces:
    1. Budget exhausted: Must use SINGLE if no CFG budget remains
    2. Early-fill: Must use CFG to meet budget in early window
    3. No-late-after: Prevents CFG in refinement phase
    4. Budget surplus: Must use CFG if budget must be spent
    
    The controller has final authority over CFG decisions and can override
    any proposal to satisfy budget constraints.
    """
    
    def __init__(self, total_steps: int, target_budget: float):
        """
        Args:
            total_steps: Total number of denoising steps (T)
            target_budget: Target NFE budget (B)
        """
        self.T = total_steps
        self.B = target_budget
        self.target_cfg = int(target_budget - total_steps)  # K = B - T
        
        # No-late-after constraint: CFG only in first K steps
        self.no_late_after = self.target_cfg
        
        # State tracking
        self.cfg_count = 0
        self.budget_used = 0
        self.history: List[bool] = []
        
        # Statistics
        self.source_stats: Dict[str, int] = {
            'early_fill': 0,
            'budget_must_cfg': 0,
            'budget_must_single': 0,
            'warmup': 0,
            'structure': 0,
            'refinement': 0,
        }
        self.detailed_log: List[Dict] = []
    
    @property
    def steps_remaining(self) -> int:
        """Number of steps remaining."""
        return self.T - len(self.history)
    
    @property
    def extra_budget(self) -> int:
        """Extra budget available for CFG."""
        return int(self.B) - self.budget_used - self.steps_remaining
    
    @property
    def nfe(self) -> int:
        """Current NFE count."""
        return self.budget_used
    
    @property
    def cfg_needed(self) -> int:
        """CFG steps still needed to meet target."""
        return max(0, self.target_cfg - self.cfg_count)
    
    @property
    def early_steps_left(self) -> int:
        """Steps remaining in early window."""
        current_step = len(self.history)
        return max(0, self.no_late_after - current_step)
    
    def decide(self, step: int, proposal: Proposal, drift: float) -> Tuple[bool, str]:
        """
        Make final CFG decision based on proposal and constraints.
        
        Decision Priority:
        1. Early-fill: Must use CFG to meet budget in early window
        2. Budget surplus: Must use CFG if remaining budget >= remaining steps
        3. Budget exhausted: Must use SINGLE if no CFG budget remains
        4. Accept proposal
        5. Default: SINGLE
        
        Args:
            step: Current step index
            proposal: Proposal from ProposalLayer
            drift: Current drift value
        
        Returns:
            Tuple of (use_cfg, reason)
        """
        use_cfg = False
        reason = ""
        source = "refinement"
        
        # 1. Early-fill: Must use CFG to meet budget in early window
        if step < self.no_late_after and self.cfg_needed > 0:
            if self.cfg_needed >= self.early_steps_left:
                use_cfg = True
                reason = f"early_fill(need={self.cfg_needed},left={self.early_steps_left})"
                source = "early_fill"
                
                self.source_stats[source] += 1
                self._log(step, drift, proposal, use_cfg, source, reason)
                return use_cfg, reason
        
        # 2. Budget surplus: Must use CFG
        if step < self.no_late_after and self.extra_budget >= self.steps_remaining:
            use_cfg = True
            reason = f"budget_must_cfg(E={self.extra_budget})"
            source = "budget_must_cfg"
        
        # 3. Budget exhausted: Must use SINGLE
        elif self.extra_budget <= 0:
            use_cfg = False
            reason = f"budget_must_single(E={self.extra_budget})"
            source = "budget_must_single"
        
        # 4. Accept proposal (only in early window with budget)
        elif proposal.want_cfg and step < self.no_late_after and self.extra_budget > 0:
            use_cfg = True
            reason = f"{proposal.source}(conf={proposal.confidence:.1f})"
            source = proposal.source
        
        # 5. Default: SINGLE
        else:
            use_cfg = False
            reason = f"default(step>={self.no_late_after})" if step >= self.no_late_after else "default"
            source = "refinement" if proposal.source == "refinement" else "default"
        
        self.source_stats[source] = self.source_stats.get(source, 0) + 1
        self._log(step, drift, proposal, use_cfg, source, reason)
        return use_cfg, reason
    
    def _log(self, step: int, drift: float, proposal: Proposal, use_cfg: bool, source: str, reason: str):
        """Log decision details."""
        self.detailed_log.append({
            'step': step,
            'drift': round(drift, 6),
            'proposal_source': proposal.source,
            'cfg_needed': self.cfg_needed,
            'early_steps_left': self.early_steps_left,
            'use_cfg': use_cfg,
            'source': source,
            'reason': reason,
        })
    
    def update(self, use_cfg: bool):
        """Update state after step execution."""
        if use_cfg:
            self.cfg_count += 1
            self.budget_used += 2
        else:
            self.budget_used += 1
        self.history.append(use_cfg)
    
    def get_cfg_distribution(self) -> Dict[str, int]:
        """Get CFG distribution across phases."""
        warmup = sum(1 for i, h in enumerate(self.history) if h and i < 10)
        mid_early = sum(1 for i, h in enumerate(self.history) if h and 10 <= i < 30)
        mid_late = sum(1 for i, h in enumerate(self.history) if h and i >= 30)
        return {
            'warmup': warmup,
            'mid_early': mid_early,
            'mid_late': mid_late,
            'total': self.cfg_count
        }
    
    def summary(self) -> str:
        """Generate summary string."""
        dist = self.get_cfg_distribution()
        lines = [
            "",
            "=" * 60,
            "BATS Controller Summary",
            "=" * 60,
            f"Budget: {self.budget_used}/{int(self.B)} NFE",
            f"CFG: {self.cfg_count}/{self.target_cfg}",
            f"no_late_after: {self.no_late_after}",
            "",
            "CFG Distribution:",
            f"  Warmup (0-9):      {dist['warmup']}",
            f"  Mid-Early (10-29): {dist['mid_early']}",
            f"  Mid-Late (30-49):  {dist['mid_late']}",
            "",
            "Decision Sources:",
        ]
        for src, cnt in self.source_stats.items():
            if cnt > 0:
                lines.append(f"  {src}: {cnt}")
        lines.append("=" * 60)
        return "\n".join(lines)
    
    def reset(self):
        """Reset controller state."""
        self.cfg_count = 0
        self.budget_used = 0
        self.history = []
        self.source_stats = {k: 0 for k in self.source_stats}
        self.detailed_log = []
