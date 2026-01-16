"""
BATS: Budget-Aware Timestep Selection

A training-free framework for adaptive CFG allocation in video diffusion models.
"""

from .drift import compute_latent_drift, DriftTrendDetector
from .proposal import Proposal, ProposalLayer
from .controller import Controller
from .scheduler import BATSScheduler, denoise_with_bats
from .utils import (
    save_video,
    compute_ssim,
    compute_psnr,
    compute_lpips,
    load_pipeline,
    cleanup,
)

__version__ = "1.0.0"
__all__ = [
    # Core
    "BATSScheduler",
    "denoise_with_bats",
    # Components
    "Controller",
    "ProposalLayer",
    "Proposal",
    "DriftTrendDetector",
    # Functions
    "compute_latent_drift",
    "save_video",
    "compute_ssim",
    "compute_psnr",
    "compute_lpips",
    "load_pipeline",
    "cleanup",
]
