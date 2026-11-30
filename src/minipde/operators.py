"""Second-order finite-difference operators on uniform 1D grids."""
import numpy as np

def _data(x, u, minimum):
    x, u = np.asarray(x, float), np.asarray(u, float)
    if x.ndim != 1 or u.ndim != 1 or x.shape != u.shape or x.size < minimum:
        raise ValueError("incompatible one-dimensional data")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(u)):
        raise ValueError("data must be finite")
    dx = np.diff(x)
    if np.any(dx <= 0) or not np.allclose(dx, dx[0], rtol=1e-12, atol=1e-14):
        raise ValueError("a strictly increasing uniform grid is required")
    return u, float(dx[0])

def first_derivative(x, u):
    u, h = _data(x, u, 3); out = np.empty_like(u)
    out[1:-1] = (u[2:] - u[:-2]) / (2*h)
    out[0] = (-3*u[0] + 4*u[1] - u[2]) / (2*h)
    out[-1] = (3*u[-1] - 4*u[-2] + u[-3]) / (2*h)
    return out

def second_derivative(x, u):
    u, h = _data(x, u, 4); out = np.empty_like(u); h2 = h*h
    out[1:-1] = (u[:-2] - 2*u[1:-1] + u[2:]) / h2
    out[0] = (2*u[0] - 5*u[1] + 4*u[2] - u[3]) / h2
    out[-1] = (2*u[-1] - 5*u[-2] + 4*u[-3] - u[-4]) / h2
    return out


# ---------------------------------------------------------------------------
# Conservative diffusion operator  -(k u')'  (Actividad 1)
# ---------------------------------------------------------------------------

INTERFACE_MEANS = ("harmonic", "arithmetic")


def interface_conductivity(k_nodes, mean="harmonic"):
    """Conductivity at the cell interfaces ``x_{i+1/2}`` from nodal values.

    Parameters
    ----------
    k_nodes
        Strictly positive conductivity at the ``n`` nodes.
    mean
        ``"harmonic"``: ``2 k_i k_{i+1} / (k_i + k_{i+1})`` (thermal resistances
        in series; exact for piecewise-constant layers).
        ``"arithmetic"``: ``(k_i + k_{i+1}) / 2``.

    Returns
    -------
    numpy.ndarray
        ``n - 1`` interface values. Both means are second-order accurate
        approximations of ``k(x_{i+1/2})`` when ``k`` is smooth.
    """
    k = np.asarray(k_nodes, float)
    if k.ndim != 1 or k.size < 2:
        raise ValueError("k_nodes must be a 1D array with at least two values")
    if not np.all(np.isfinite(k)) or np.any(k <= 0.0):
        raise ValueError("conductivity must be finite and strictly positive")
    left, right = k[:-1], k[1:]
    if mean == "harmonic":
        return 2.0 * left * right / (left + right)
    if mean == "arithmetic":
        return 0.5 * (left + right)
    raise ValueError(f"unknown interface mean '{mean}', use one of {INTERFACE_MEANS}")


def diffusion_stencil(k_faces, dx):
    """Tridiagonal coefficients of the flux balance at every interior node.

    For node ``i`` (control volume ``[x_{i-1/2}, x_{i+1/2}]`` of width ``dx``)
    with ``F_{i+1/2} = -k_{i+1/2} (u_{i+1} - u_i) / dx`` the balance
    ``F_{i+1/2} - F_{i-1/2} = q_i dx`` reads::

        -(k_{i-1/2}/dx) u_{i-1} + ((k_{i-1/2} + k_{i+1/2})/dx) u_i - (k_{i+1/2}/dx) u_{i+1}

    Returns ``lower, diag, upper`` (lengths ``n-1, n, n-1``); the boundary rows
    (``0`` and ``n-1``) are left at zero and must be filled by the boundary
    conditions.
    """
    kf = np.asarray(k_faces, float)
    dx = float(dx)
    if kf.ndim != 1 or kf.size < 2:
        raise ValueError("at least two interfaces (three nodes) are required")
    if not np.isfinite(dx) or dx <= 0.0:
        raise ValueError("dx must be positive")
    n = kf.size + 1
    lower = np.zeros(n - 1)
    diag = np.zeros(n)
    upper = np.zeros(n - 1)
    west, east = kf[:-1] / dx, kf[1:] / dx  # interior nodes 1..n-2
    diag[1:-1] = west + east
    lower[:-1] = -west   # A[i, i-1] for i = 1..n-2  ->  lower[i-1]
    upper[1:] = -east    # A[i, i+1] for i = 1..n-2  ->  upper[i]
    return lower, diag, upper
