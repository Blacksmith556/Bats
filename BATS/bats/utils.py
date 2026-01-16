"""
BATS Utility Functions

Video saving, metrics computation, and helper functions.
"""

import numpy as np
import torch
from typing import List, Optional
from PIL import Image


def save_video(video_np: np.ndarray, path: str, fps: int = 8):
    """
    Save video to file.
    
    Args:
        video_np: Video as numpy array [T, H, W, C]
        path: Output path
        fps: Frames per second
    """
    from diffusers.utils import export_to_video
    
    if video_np.max() <= 1.0:
        video_np = (video_np * 255).astype(np.uint8)
    frames = [Image.fromarray(f) for f in video_np]
    export_to_video(frames, path, fps=fps)
    print(f"  ✓ Saved: {path}")


def compute_ssim(video1: np.ndarray, video2: np.ndarray) -> float:
    """
    Compute mean SSIM between two videos.
    
    Args:
        video1: First video [T, H, W, C]
        video2: Second video [T, H, W, C]
    
    Returns:
        Mean SSIM score
    """
    try:
        import cv2
        from skimage.metrics import structural_similarity as ssim
        
        scores = []
        for i in range(min(len(video1), len(video2))):
            f1 = (video1[i] * 255).astype(np.uint8) if video1[i].max() <= 1 else video1[i]
            f2 = (video2[i] * 255).astype(np.uint8) if video2[i].max() <= 1 else video2[i]
            g1 = cv2.cvtColor(f1, cv2.COLOR_RGB2GRAY)
            g2 = cv2.cvtColor(f2, cv2.COLOR_RGB2GRAY)
            scores.append(ssim(g1, g2, data_range=255))
        return np.mean(scores)
    except ImportError as e:
        print(f"Warning: SSIM computation requires cv2 and skimage: {e}")
        return 0.0


def compute_psnr(video1: np.ndarray, video2: np.ndarray) -> float:
    """
    Compute mean PSNR between two videos.
    
    Args:
        video1: First video [T, H, W, C]
        video2: Second video [T, H, W, C]
    
    Returns:
        Mean PSNR score (dB)
    """
    scores = []
    for i in range(min(len(video1), len(video2))):
        f1 = (video1[i] * 255).astype(np.float64) if video1[i].max() <= 1 else video1[i].astype(np.float64)
        f2 = (video2[i] * 255).astype(np.float64) if video2[i].max() <= 1 else video2[i].astype(np.float64)
        mse = np.mean((f1 - f2) ** 2)
        if mse == 0:
            scores.append(100.0)
        else:
            scores.append(20 * np.log10(255.0 / np.sqrt(mse)))
    return np.mean(scores)


def compute_lpips(video1: np.ndarray, video2: np.ndarray) -> float:
    """
    Compute mean LPIPS between two videos.
    
    Args:
        video1: First video [T, H, W, C]
        video2: Second video [T, H, W, C]
    
    Returns:
        Mean LPIPS score (lower is better)
    """
    try:
        import lpips
        loss_fn = lpips.LPIPS(net='alex', verbose=False)
        
        scores = []
        for i in range(min(len(video1), len(video2))):
            f1 = video1[i] if video1[i].max() <= 1 else video1[i] / 255.0
            f2 = video2[i] if video2[i].max() <= 1 else video2[i] / 255.0
            t1 = torch.from_numpy(f1).permute(2, 0, 1).unsqueeze(0).float() * 2 - 1
            t2 = torch.from_numpy(f2).permute(2, 0, 1).unsqueeze(0).float() * 2 - 1
            with torch.no_grad():
                score = loss_fn(t1, t2).item()
            scores.append(score)
        return np.mean(scores)
    except ImportError as e:
        print(f"Warning: LPIPS computation requires lpips package: {e}")
        return -1.0


def load_pipeline(device: str = "cuda"):
    """
    Load CogVideoX pipeline.
    
    Args:
        device: Device to load on
    
    Returns:
        CogVideoXPipeline instance
    """
    import torch
    from diffusers import CogVideoXPipeline
    
    pipe = CogVideoXPipeline.from_pretrained(
        "THUDM/CogVideoX-2b", 
        torch_dtype=torch.bfloat16
    ).to(device)
    
    return pipe


def cleanup():
    """Clean up GPU memory."""
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
