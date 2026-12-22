import numpy as np
import torch
from torch.nn import functional as F


def source_cross_entropy(
    source_logits: list[torch.Tensor],
    source_labels: list[torch.Tensor],
    label_smoothing: float = 0.1,
) -> torch.Tensor:
    losses = [
        F.cross_entropy(logits.float(), labels, label_smoothing=label_smoothing)
        for logits, labels in zip(source_logits, source_labels, strict=True)
    ]
    return torch.stack(losses).mean()


def group_moments(features: torch.Tensor, group_ids: np.ndarray) -> tuple[torch.Tensor, torch.Tensor | None]:
    _, inverse, counts = np.unique(group_ids, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    membership = (np.arange(len(counts))[:, None] == inverse[None, :]).astype(np.float32)
    membership_t = torch.as_tensor(membership, device=features.device, dtype=features.dtype)
    centroids = (membership_t @ features) / membership_t.sum(dim=1, keepdim=True)
    valid = counts > 1
    if not np.any(valid):
        return centroids, None
    residual = features - membership_t.T @ centroids
    weights = np.zeros(len(counts), dtype=np.float32)
    weights[valid] = 1.0 / ((counts[valid] - 1) * valid.sum())
    w = torch.as_tensor(weights[inverse, None], device=features.device, dtype=features.dtype)
    within_cov = residual.T @ (residual * w)
    return centroids, within_cov


def mean_covariance_gap(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    source = source.float()
    target = target.float()
    dim = source.shape[-1]
    mean_s = source.mean(dim=0)
    mean_t = target.mean(dim=0)
    mean_gap = (mean_s - mean_t).square().sum() / dim
    if min(len(source), len(target)) < 2:
        return mean_gap
    ds = source - mean_s
    dt = target - mean_t
    cov_s = (ds.T @ ds) / (len(ds) - 1)
    cov_t = (dt.T @ dt) / (len(dt) - 1)
    cov_gap = (cov_s - cov_t).square().sum() / (4.0 * dim * dim)
    return mean_gap + cov_gap


def channel_rms_dispersion(within_cov: torch.Tensor, variance_floor: float = 1e-8) -> torch.Tensor:
    return within_cov.diagonal().clamp_min(variance_floor).sqrt()


def tsda_loss(
    source_features: torch.Tensor,
    target_views: list[torch.Tensor],
    source_group_ids: np.ndarray,
    target_group_ids: list[np.ndarray],
    lambda_between: float = 0.3,
    lambda_within: float = 0.3,
    variance_floor: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    src_centroids, src_within = group_moments(source_features, source_group_ids)
    src_disp = (
        channel_rms_dispersion(src_within, variance_floor)
        if src_within is not None and lambda_within > 0.0
        else None
    )
    zero = source_features.new_zeros(())
    between_terms = []
    within_terms = []
    dim = source_features.shape[-1]

    for tgt_feat, tgt_ids in zip(target_views, target_group_ids, strict=True):
        tgt_centroids, tgt_within = group_moments(tgt_feat, tgt_ids)
        if lambda_between > 0.0:
            between_terms.append(mean_covariance_gap(src_centroids, tgt_centroids))
        if lambda_within > 0.0 and src_disp is not None and tgt_within is not None:
            tgt_disp = channel_rms_dispersion(tgt_within, variance_floor)
            within_terms.append((src_disp - tgt_disp).square().sum() / dim)

    loss_between = torch.stack(between_terms).mean() if between_terms else zero
    loss_within = torch.stack(within_terms).mean() if within_terms else zero
    total = lambda_between * loss_between + lambda_within * loss_within
    return total, loss_between, loss_within
