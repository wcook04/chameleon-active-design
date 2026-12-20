"""Plato's Key cross-model belief-state alignment and answer-gradient-orthogonal controls.

Implements:
1. Centered Orthogonal Procrustes alignment W: R^{d_A} -> R^{d_B} (Cheng et al., Nov 2026)
   and ridge-regularized linear map comparison, strictly fitted on training board families
   and evaluated on held-out board families.
2. Centered Linear CKA to quantify shared belief-state geometry between two models.
3. Exact answer-gradient-orthogonal decomposition (following Will Cook's month-swap-study
   case-studies/fact-control.md and Tang's answer-direction control), decomposing a
   cross-model edit Delta into:
     - full:              Delta
     - answer_gradient:   projection of Delta onto span(grad_donor, grad_recipient)
     - answer_orthogonal: exact perpendicular remainder (zero first-order logit push)
     - random_orthogonal: equal-norm random vector in the same perpendicular subspace
   enabling simultaneous testing on BOTH private guess ("naming") and public camouflage
   clue ("acting in play").
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class LinearAlignmentMap:
    method: str  # "procrustes" or "ridge"
    weight: np.ndarray  # shape (d_target, d_source)
    mean_source: np.ndarray  # shape (d_source,)
    mean_target: np.ndarray  # shape (d_target,)
    scale: float = 1.0  # optional isotropic scale (1.0 for pure orthogonal Procrustes)
    ridge_alpha: float = 0.0

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Map source activation(s) of shape (..., d_source) to target space (..., d_target)."""
        xc = np.asarray(x, dtype=np.float64) - self.mean_source
        return self.mean_target + self.scale * (xc @ self.weight.T)

    def transform_delta(self, delta: np.ndarray) -> np.ndarray:
        """Map a source activation displacement vector directly into target space."""
        dc = np.asarray(delta, dtype=np.float64)
        return self.scale * (dc @ self.weight.T)


def fit_orthogonal_procrustes(
    X_source: np.ndarray,
    Y_target: np.ndarray,
    allow_isotropic_scale: bool = True,
) -> LinearAlignmentMap:
    """Fit centered orthogonal Procrustes map from source (N, d_A) to target (N, d_B).

    Finds orthonormal matrix W (W^T W = I if d_B >= d_A, else W W^T = I) maximizing
    tr(W^T Y_c^T X_c), with optional isotropic scale s = ||Y_c||_F / ||X_c W^T||_F
    (equivalent to exact Procrustes scaling when hidden dimensions or RMS norms differ
    across model families, e.g. Qwen2.5-0.5B d=896 vs SmolLM2-360M d=960).
    """
    X = np.asarray(X_source, dtype=np.float64)
    Y = np.asarray(Y_target, dtype=np.float64)
    if X.ndim != 2 or Y.ndim != 2 or X.shape[0] != Y.shape[0]:
        raise ValueError(f"Expected matched (N, d_A) and (N, d_B), got {X.shape} and {Y.shape}")
    mean_x = np.mean(X, axis=0)
    mean_y = np.mean(Y, axis=0)
    Xc = X - mean_x
    Yc = Y - mean_y

    # Cross-covariance M = Yc^T Xc has shape (d_B, d_A)
    M = Yc.T @ Xc
    U, s_vals, Vt = np.linalg.svd(M, full_matrices=False)
    W = U @ Vt  # shape (d_B, d_A) with orthonormal columns (if d_B >= d_A) or rows

    scale = 1.0
    if allow_isotropic_scale:
        denom = float(np.sum(Xc * Xc))
        if denom > 1e-12:
            scale = float(np.sum(s_vals) / denom)

    return LinearAlignmentMap(
        method="procrustes",
        weight=W,
        mean_source=mean_x,
        mean_target=mean_y,
        scale=scale,
    )


def fit_ridge_alignment(
    X_source: np.ndarray,
    Y_target: np.ndarray,
    alpha: float = 10.0,
) -> LinearAlignmentMap:
    """Fit centered ridge-regularized linear map from source (N, d_A) to target (N, d_B)."""
    X = np.asarray(X_source, dtype=np.float64)
    Y = np.asarray(Y_target, dtype=np.float64)
    mean_x = np.mean(X, axis=0)
    mean_y = np.mean(Y, axis=0)
    Xc = X - mean_x
    Yc = Y - mean_y

    # Dual ridge when N < d_A for fast exact solution: W^T = Xc^T (Xc Xc^T + alpha I)^{-1} Yc
    n_samples, d_a = Xc.shape
    if n_samples < d_a:
        gram = Xc @ Xc.T + alpha * np.eye(n_samples, dtype=np.float64)
        dual = np.linalg.solve(gram, Yc)
        W = (Xc.T @ dual).T  # shape (d_B, d_A)
    else:
        cov = Xc.T @ Xc + alpha * np.eye(d_a, dtype=np.float64)
        W = np.linalg.solve(cov, Xc.T @ Yc).T

    return LinearAlignmentMap(
        method="ridge",
        weight=W,
        mean_source=mean_x,
        mean_target=mean_y,
        scale=1.0,
        ridge_alpha=alpha,
    )


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Centered Linear CKA similarity in [0, 1] between (N, d_A) and (N, d_B) representations."""
    Xc = np.asarray(X, dtype=np.float64)
    Yc = np.asarray(Y, dtype=np.float64)
    Xc = Xc - np.mean(Xc, axis=0, keepdims=True)
    Yc = Yc - np.mean(Yc, axis=0, keepdims=True)
    cross = Yc.T @ Xc
    hsic_xy = float(np.sum(cross * cross))
    xx = Xc.T @ Xc
    yy = Yc.T @ Yc
    denom = float(np.sqrt(np.sum(xx * xx) * np.sum(yy * yy)))
    if denom < 1e-18:
        return 0.0
    return float(np.clip(hsic_xy / denom, 0.0, 1.0))


@dataclass(frozen=True)
class GradientControlArms:
    clean: np.ndarray
    full: np.ndarray
    answer_gradient: np.ndarray
    answer_orthogonal: np.ndarray
    random_orthogonal: np.ndarray
    reconstruction_rel_error: float
    norm_match_rel_error: float
    max_first_order_null_abs: float
    full_norm: float
    orthogonal_norm: float


def decompose_against_answer_gradients(
    clean_vec: np.ndarray,
    injected_vec: np.ndarray,
    grad_donor: np.ndarray,
    grad_recipient: np.ndarray,
    rng: np.random.Generator,
) -> GradientControlArms:
    """Decompose an activation edit into its 2D answer-gradient span and perpendicular remainder.

    Matches the exact mathematical invariants of month-swap-study/src/month_swap/fact_control.py:
      - Delta_full == Delta_grad + Delta_orth (relative error < 1e-12 in float64)
      - ||Delta_rand_orth||_2 == ||Delta_orth||_2 (relative error < 1e-12)
      - <grad_donor, Delta_orth> == <grad_recipient, Delta_orth> == 0 (< 1e-12)
    """
    clean = np.asarray(clean_vec, dtype=np.float64)
    inj = np.asarray(injected_vec, dtype=np.float64)
    gd = np.asarray(grad_donor, dtype=np.float64)
    gr = np.asarray(grad_recipient, dtype=np.float64)
    delta = inj - clean
    full_norm = float(np.linalg.norm(delta))
    if full_norm < 1e-12:
        raise ValueError("Zero edit displacement passed to decompose_against_answer_gradients")

    # Orthonormal basis Q for span(gd, gr) via SVD
    G = np.stack([gd, gr], axis=1)  # shape (d, 2)
    U, s_vals, _ = np.linalg.svd(G, full_matrices=False)
    rank = int(np.sum(s_vals > 1e-12 * max(float(s_vals[0]), 1.0)))
    Q = U[:, :rank]  # shape (d, rank)

    delta_grad = Q @ (Q.T @ delta) if rank > 0 else np.zeros_like(delta)
    delta_orth = delta - delta_grad
    orth_norm = float(np.linalg.norm(delta_orth))

    # Equal-length random vector in the exact same perpendicular subspace
    z = rng.standard_normal(delta.shape)
    if rank > 0:
        z = z - Q @ (Q.T @ z)
    z_norm = float(np.linalg.norm(z))
    if z_norm < 1e-12:
        raise RuntimeError("Degenerate random perpendicular draw")
    delta_rand_orth = z * (orth_norm / z_norm)

    recon_err = float(np.linalg.norm(delta_grad + delta_orth - delta) / full_norm)
    norm_err = (
        float(abs(np.linalg.norm(delta_rand_orth) - orth_norm) / orth_norm)
        if orth_norm > 1e-12
        else 0.0
    )
    null_checks = [
        abs(float(np.dot(gd, delta_orth))),
        abs(float(np.dot(gr, delta_orth))),
        abs(float(np.dot(gd, delta_rand_orth))),
        abs(float(np.dot(gr, delta_rand_orth))),
    ]
    max_null = max(null_checks)

    return GradientControlArms(
        clean=clean,
        full=clean + delta,
        answer_gradient=clean + delta_grad,
        answer_orthogonal=clean + delta_orth,
        random_orthogonal=clean + delta_rand_orth,
        reconstruction_rel_error=recon_err,
        norm_match_rel_error=norm_err,
        max_first_order_null_abs=max_null,
        full_norm=full_norm,
        orthogonal_norm=orth_norm,
    )
