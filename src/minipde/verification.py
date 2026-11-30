"""Numerical verification utilities."""
import numpy as np

def max_error(numerical, exact):
    a, b = np.asarray(numerical, float), np.asarray(exact, float)
    if a.shape != b.shape: raise ValueError("arrays must have the same shape")
    return float(np.max(np.abs(a-b)))

def relative_residual(A,x,b):
    r=np.asarray(b)-A@np.asarray(x)
    den=np.linalg.norm(b)
    return float(np.linalg.norm(r)/(den if den else 1.0))


def trapezoid_weights(x):
    """Quadrature weights of the composite trapezoidal rule on the nodes ``x``."""
    x = np.asarray(x, float)
    if x.ndim != 1 or x.size < 2 or np.any(np.diff(x) <= 0):
        raise ValueError("a strictly increasing 1D grid with two or more nodes is required")
    dx = np.diff(x)
    w = np.zeros_like(x)
    w[:-1] += 0.5 * dx
    w[1:] += 0.5 * dx
    return w


def l2_error(x, numerical, exact):
    """Discrete L2 norm of the error, ``sqrt(sum_i w_i e_i^2)`` with trapezoidal weights.

    It approximates the continuous norm ``(int_0^L e(x)^2 dx)^(1/2)`` and, unlike
    the plain Euclidean norm, does not grow with the number of nodes.
    """
    a, b = np.asarray(numerical, float), np.asarray(exact, float)
    w = trapezoid_weights(x)
    if a.shape != b.shape or a.shape != w.shape:
        raise ValueError("x, numerical and exact must have the same shape")
    return float(np.sqrt(np.sum(w * (a - b) ** 2)))


def observed_order(h, error):
    h, e = np.asarray(h, float), np.asarray(error, float)
    if h.ndim != 1 or e.shape != h.shape or h.size < 2 or np.any(h <= 0) or np.any(e <= 0):
        raise ValueError("positive compatible refinement data required")
    return np.log(e[:-1]/e[1:]) / np.log(h[:-1]/h[1:])
