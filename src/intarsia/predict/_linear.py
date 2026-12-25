"""Numerical core of the linear models: ridge, softmax regression, L-BFGS (internal)."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

__all__ = ["center_and_scale", "logistic_fit", "minimize", "ridge_fit", "softmax"]

Floats: TypeAlias = NDArray[np.float64]


def center_and_scale(X: Floats) -> tuple[Floats, Floats]:
    """Mean and standard deviation per column; a constant column gets the scale 1."""
    center, scale = X.mean(axis=0), X.std(axis=0)
    scale[scale <= 1e-12 * np.maximum(np.abs(center), 1.0)] = 1.0
    return center, scale


def ridge_fit(Z: Floats, y: Floats, alpha: float) -> tuple[Floats, float]:
    """Minimize ``|y - b - Z w|² + alpha |w|²`` for centered ``Z``; returns ``w, b``."""
    intercept = float(y.mean())
    if alpha > 0:
        gram = Z.T @ Z
        gram[np.diag_indices_from(gram)] += alpha
        weights = np.linalg.solve(gram, Z.T @ (y - intercept))
    else:
        weights = np.linalg.lstsq(Z, y - intercept, rcond=None)[0]
    return weights, intercept


def softmax(scores: Floats) -> Floats:
    """Row-wise softmax."""
    shifted = np.exp(scores - scores.max(axis=1, keepdims=True))
    out: Floats = shifted / shifted.sum(axis=1, keepdims=True)
    return out


def logistic_fit(
    Z: Floats, y: NDArray[np.int64], n_classes: int, alpha: float, max_iter: int, tol: float
) -> tuple[Floats, Floats]:
    """Fit a penalized logistic regression; returns weights ``(p, c)`` and intercepts.

    The objective is the summed log loss plus ``alpha / 2 * |w|²`` (intercepts are free).
    Two classes use one score (``c = 1``), more use one score per class.
    """
    n, p = Z.shape
    c = 1 if n_classes == 2 else n_classes
    target = np.zeros((n, c))
    if c == 1:
        target[:, 0] = y
    else:
        target[np.arange(n), y] = 1.0

    def objective(theta: Floats) -> tuple[float, Floats]:
        w, b = theta[: p * c].reshape(p, c), theta[p * c :]
        scores = Z @ w + b
        if c == 1:
            # log(1 + e^s) - y s, and the sigmoid, without overflow
            loss = float(np.sum(np.logaddexp(0.0, scores) - target * scores))
            residual = np.exp(-np.logaddexp(0.0, -scores)) - target
        else:
            top = scores.max(axis=1, keepdims=True)
            log_total = top + np.log(np.exp(scores - top).sum(axis=1, keepdims=True))
            loss = float(np.sum(log_total[:, 0] - scores[np.arange(n), y]))
            residual = np.exp(scores - log_total) - target
        gradient = np.concatenate(((Z.T @ residual + alpha * w).ravel(), residual.sum(axis=0)))
        return (loss + alpha / 2 * float(np.sum(w * w))) / n, gradient / n

    # Start at the class frequencies, the solution for infinite alpha.
    share = np.clip(target.mean(axis=0), 1e-9, 1 - 1e-9)
    start = np.zeros((p + 1) * c)
    start[p * c :] = np.log(share / (1 - share)) if c == 1 else np.log(share)
    theta = minimize(objective, start, max_iter=max_iter, tol=tol)
    return theta[: p * c].reshape(p, c), theta[p * c :]


def minimize(
    objective: Callable[[Floats], tuple[float, Floats]],
    x: Floats,
    *,
    max_iter: int,
    tol: float,
    memory: int = 10,
) -> Floats:
    """Minimize a smooth convex function with L-BFGS and a backtracking line search.

    Stops when no component of the gradient exceeds ``tol``, when no step improves the
    value any further, or after ``max_iter`` iterations. Deterministic.
    """
    value, gradient = objective(x)
    history: list[tuple[Floats, Floats, float]] = []
    for _ in range(max_iter):
        if float(np.max(np.abs(gradient), initial=0.0)) <= tol:
            break
        direction = -gradient
        coefficients = []
        for s, g, rho in reversed(history):
            a = rho * float(s @ direction)
            direction = direction - a * g
            coefficients.append(a)
        if history:
            s, g, rho = history[-1]
            direction = direction / (rho * float(g @ g))
        for (s, g, rho), a in zip(history, reversed(coefficients), strict=True):
            direction = direction + (a - rho * float(g @ direction)) * s
        slope = float(gradient @ direction)
        if slope >= 0:  # rounding spoiled the curvature estimate: restart
            history, direction, slope = [], -gradient, -float(gradient @ gradient)
        step = 1.0 if history else 1.0 / max(1.0, float(np.sqrt(-slope)))
        accepted = False
        for _ in range(50):
            candidate = x + step * direction
            new_value, new_gradient = objective(candidate)
            if new_value <= value + 1e-4 * step * slope:
                accepted = True
                break
            step /= 2
        if not accepted:
            if not history:
                break
            history = []
            continue
        s, g = candidate - x, new_gradient - gradient
        curvature = float(s @ g)
        if curvature > 1e-12 * float(g @ g):
            history = [*history[-(memory - 1) :], (s, g, 1.0 / curvature)]
        x, value, gradient = candidate, new_value, new_gradient
    return x
