"""
Causal Steering in LLMs: 1D Linear SAE Feature Steering vs Manifold Trajectory Interpolation.
Evaluates:
1. Target token probability / logit change
2. Off-manifold capability degradation (KL divergence on general text distributions)
3. Geometric distance from manifold subspace
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Any, Optional, Callable


def steer_1d_sae_feature(
    x: torch.Tensor,
    sae_decoder_atom: torch.Tensor,
    alpha: float = 5.0
) -> torch.Tensor:
    """
    Standard linear SAE feature steering:
    x_steered = x + alpha * d_i
    Pushes activation along a single 1D ray, creating off-manifold distortion.
    """
    d_normed = sae_decoder_atom / torch.norm(sae_decoder_atom).clamp_min(1e-8)
    return x + alpha * d_normed


def steer_manifold_trajectory_circular(
    x: torch.Tensor,
    center: torch.Tensor,
    basis_u: torch.Tensor,
    basis_v: torch.Tensor,
    delta_angle: float,
    radius: Optional[float] = None
) -> torch.Tensor:
    """
    Manifold Trajectory Interpolation Steering for circular topologies (e.g. Days of Week):
    Rotates the coordinates along the intrinsic circular submanifold:
    x_steered = x_off + mu + r * (cos(theta + d_theta) u + sin(theta + d_theta) v)
    """
    if x.ndim != 2 or center.shape[-1] != x.shape[-1]:
        raise ValueError("x and center must have compatible [samples, d] dimensions.")
    if basis_u.shape[-1] != x.shape[-1] or basis_v.shape[-1] != x.shape[-1]:
        raise ValueError("Circular basis vectors must match the activation dimension.")
    if radius is not None and radius <= 0:
        raise ValueError("radius must be positive.")
    u_norm = torch.norm(basis_u)
    if u_norm < 1e-8:
        raise ValueError("basis_u must be non-zero.")
    u = basis_u / u_norm
    v = basis_v - (basis_v @ u.T) * u
    v_norm = torch.norm(v)
    if v_norm < 1e-8:
        raise ValueError("basis_u and basis_v must span distinct directions.")
    v = v / v_norm
    
    # Project x onto the circular plane
    x_c = x - center
    coord_u = x_c @ u.T
    coord_v = x_c @ v.T
    
    curr_r = torch.sqrt(coord_u ** 2 + coord_v ** 2).clamp_min(1e-6) if radius is None else radius
    curr_angle = torch.atan2(coord_v, coord_u)
    
    new_angle = curr_angle + delta_angle
    new_u = curr_r * torch.cos(new_angle)
    new_v = curr_r * torch.sin(new_angle)
    
    # Reconstruct while preserving orthogonal residual
    tangent_orig = coord_u * u + coord_v * v
    tangent_new = new_u * u + new_v * v
    
    return x - tangent_orig + tangent_new


def steer_bsf_block_coordinate(
    x: torch.Tensor,
    bsf_model: nn.Module,
    concept_idx: int,
    rotation_angle: float
) -> torch.Tensor:
    """
    Block-Sparse Featurizer steering: rotates the internal coordinate z_g within the active concept block.
    """
    if concept_idx < 0 or concept_idx >= bsf_model.n_groups:
        raise IndexError("concept_idx is outside the BSF block range.")
    if bsf_model.group_size < 2:
        raise ValueError("Block-coordinate rotation requires group_size >= 2.")
    z = bsf_model.encode(x) # [N, n_groups, group_size]
    # Rotate first 2 coordinates of the target concept block
    cos_a = math.cos(rotation_angle)
    sin_a = math.sin(rotation_angle)
    
    z_steered = z.clone()
    z0 = z[..., concept_idx, 0].clone()
    z1 = z[..., concept_idx, 1].clone()
    z_steered[..., concept_idx, 0] = cos_a * z0 - sin_a * z1
    z_steered[..., concept_idx, 1] = sin_a * z0 + cos_a * z1
    
    return x + bsf_model.decode(z_steered) - bsf_model.decode(z)


def compute_steering_metrics(
    logits_clean: torch.Tensor,
    logits_steered: torch.Tensor,
    target_token_idx: int,
    general_background_logits: Optional[torch.Tensor] = None,
    steered_background_logits: Optional[torch.Tensor] = None
) -> Dict[str, float]:
    """
    Computes steering efficacy and capability degradation:
    - Target token logit shift & probability
    - KL divergence on background text (measures language incoherence / off-manifold collapse)
    """
    prob_clean = F.softmax(logits_clean, dim=-1)[..., target_token_idx].mean().item()
    prob_steered = F.softmax(logits_steered, dim=-1)[..., target_token_idx].mean().item()
    logit_clean = logits_clean[..., target_token_idx].mean().item()
    logit_steered = logits_steered[..., target_token_idx].mean().item()
    
    # Capability degradation (KL divergence on background tokens)
    if general_background_logits is not None and steered_background_logits is not None:
        if general_background_logits.shape != steered_background_logits.shape:
            raise ValueError("Background logits must have matching shapes.")
        p = F.softmax(general_background_logits, dim=-1)
        q = F.log_softmax(steered_background_logits, dim=-1)
        # KL(P || Q)
        kl_div = F.kl_div(q, p, reduction="batchmean").item()
    elif general_background_logits is not None or steered_background_logits is not None:
        raise ValueError("Provide both background-logit tensors or neither.")
    else:
        # Self-KL drift
        p = F.softmax(logits_clean, dim=-1)
        q = F.log_softmax(logits_steered, dim=-1)
        kl_div = F.kl_div(q, p, reduction="batchmean").item()
        
    return {
        "target_prob_clean": prob_clean,
        "target_prob_steered": prob_steered,
        "prob_gain": prob_steered - prob_clean,
        "target_logit_shift": logit_steered - logit_clean,
        "kl_divergence_degradation": max(0.0, float(kl_div))
    }


def compare_steering_methods(
    x_test: torch.Tensor,
    forward_fn: Callable[[torch.Tensor], torch.Tensor],
    sae_atom: torch.Tensor,
    manifold_center: torch.Tensor,
    manifold_basis_u: torch.Tensor,
    manifold_basis_v: torch.Tensor,
    target_token_idx: int,
    steering_intensities: Optional[List[float]] = None,
    background_x: Optional[torch.Tensor] = None,
) -> List[Dict[str, Any]]:
    """
    Runs multi-point comparison between:
    1. Standard 1D Linear SAE feature steering
    2. Manifold trajectory interpolation steering
    """
    if steering_intensities is None:
        steering_intensities = [1.0, 2.5, 5.0, 10.0]
    if not steering_intensities:
        raise ValueError("steering_intensities cannot be empty.")
    results = []
    logits_clean = forward_fn(x_test)
    background_logits_clean = forward_fn(background_x) if background_x is not None else None
    
    for alpha in steering_intensities:
        # 1D SAE steering
        x_sae = steer_1d_sae_feature(x_test, sae_atom, alpha=alpha)
        logits_sae = forward_fn(x_sae)
        if background_x is None:
            metrics_sae = compute_steering_metrics(logits_clean, logits_sae, target_token_idx)
        else:
            steered_background = forward_fn(
                steer_1d_sae_feature(background_x, sae_atom, alpha=alpha)
            )
            metrics_sae = compute_steering_metrics(
                logits_clean,
                logits_sae,
                target_token_idx,
                background_logits_clean,
                steered_background,
            )
        
        # Manifold trajectory steering (convert alpha to trajectory angle)
        d_angle = alpha * (math.pi / 10.0)
        x_mnf = steer_manifold_trajectory_circular(
            x_test, manifold_center, manifold_basis_u, manifold_basis_v, delta_angle=d_angle
        )
        logits_mnf = forward_fn(x_mnf)
        if background_x is None:
            metrics_mnf = compute_steering_metrics(logits_clean, logits_mnf, target_token_idx)
        else:
            steered_background = forward_fn(
                steer_manifold_trajectory_circular(
                    background_x,
                    manifold_center,
                    manifold_basis_u,
                    manifold_basis_v,
                    delta_angle=d_angle,
                )
            )
            metrics_mnf = compute_steering_metrics(
                logits_clean,
                logits_mnf,
                target_token_idx,
                background_logits_clean,
                steered_background,
            )
        
        results.append({
            "intensity": alpha,
            "sae_linear": metrics_sae,
            "manifold_interpolation": metrics_mnf
        })
        
    return results
