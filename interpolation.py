"""Trilinear interpolation and finite-difference derivatives on a regular grid.

The field layout is ``(lon, lat, time)``.  Axes must be uniformly spaced and
increasing (the background reader normalizes the input coordinates).  The
zonal axis may be periodic.  The functions return NaN outside the domain.
"""

import numba as nb
import numpy as np


def periodic_x(x, x0, x1):
    """Wrap ``x`` into the half-open interval ``[x0, x1)``."""
    period = x1 - x0
    return (x - x0) % period + x0


def clamp(x, x_bottom, x_top):
    """Clamp ``x`` to the interval whose bounds may be given in either order."""
    if x_bottom > x_top:
        return np.maximum(np.minimum(x, x_bottom), x_top)
    return np.minimum(np.maximum(x, x_bottom), x_top)


def safe_shift(x, dx, x_bottom, x_top, periodic=False):
    """Return ``x + dx`` and ``x - dx`` with the requested boundary treatment.

    ``x_bottom`` and ``x_top`` are the first and last grid coordinates.  For
    a periodic axis the true period is ``(x_top - x_bottom) + dx`` because the
    endpoint duplicate is not stored in the array.  Non-periodic shifts are
    clamped to the grid.
    """
    xp = x + dx
    xm = x - dx
    if periodic:
        period = (x_top - x_bottom) + dx
        xp = periodic_x(xp, x_bottom, x_bottom + period)
        xm = periodic_x(xm, x_bottom, x_bottom + period)
    else:
        xp = clamp(xp, x_bottom, x_top)
        xm = clamp(xm, x_bottom, x_top)
    return xp, xm


@nb.njit(inline="always")
def interp3d_point(xi, yi, ti, fi, xo, yo, to, xcyclic):
    """Trilinearly interpolate one point of ``fi(lon, lat, time)``.

    ``xi``, ``yi``, and ``ti`` are uniformly spaced, increasing coordinates.
    A periodic longitude is wrapped by modulo index; other coordinates are
    clamped.  Domain checks are performed by the callers.
    """
    nx = xi.shape[0]
    ny = yi.shape[0]
    nt = ti.shape[0]

    dx = xi[1] - xi[0]
    dy = yi[1] - yi[0]
    dt = ti[1] - ti[0]

    ix = (xo - xi[0]) / dx
    iy = (yo - yi[0]) / dy
    it = (to - ti[0]) / dt

    ix_floor = np.floor(ix)
    iy_floor = np.floor(iy)
    it_floor = np.floor(it)
    x0 = int(ix_floor)
    y0 = int(iy_floor)
    t0 = int(it_floor)
    # Keep the fractional position of the wrapped cell, not of the original
    # unwrapped index.
    xd = ix - ix_floor
    yd = iy - iy_floor
    td = it - it_floor

    if xcyclic:
        x0 = x0 % nx
        x1 = (x0 + 1) % nx
    else:
        if x0 < 0:
            x0 = 0
            xd = 0.0
        if x0 > nx - 1:
            x0 = nx - 1
            xd = 0.0
        x1 = x0 + 1
        if x1 > nx - 1:
            x1 = nx - 1

    y1 = y0 + 1
    if y0 < 0:
        y0 = 0
        yd = 0.0
    if y0 > ny - 1:
        y0 = ny - 1
        yd = 0.0
    if y1 < 0:
        y1 = 0
    if y1 > ny - 1:
        y1 = ny - 1

    t1 = t0 + 1
    if t0 < 0:
        t0 = 0
        td = 0.0
    if t0 > nt - 1:
        t0 = nt - 1
        td = 0.0
    if t1 < 0:
        t1 = 0
    if t1 > nt - 1:
        t1 = nt - 1

    if xd < 0.0:
        xd = 0.0
    if xd > 1.0:
        xd = 1.0
    if yd < 0.0:
        yd = 0.0
    if yd > 1.0:
        yd = 1.0
    if td < 0.0:
        td = 0.0
    if td > 1.0:
        td = 1.0

    wx0 = 1.0 - xd
    wx1 = xd
    wy0 = 1.0 - yd
    wy1 = yd
    wt0 = 1.0 - td
    wt1 = td

    f = 0.0
    f += fi[x0, y0, t0] * wx0 * wy0 * wt0
    f += fi[x0, y0, t1] * wx0 * wy0 * wt1
    f += fi[x0, y1, t0] * wx0 * wy1 * wt0
    f += fi[x0, y1, t1] * wx0 * wy1 * wt1
    f += fi[x1, y0, t0] * wx1 * wy0 * wt0
    f += fi[x1, y0, t1] * wx1 * wy0 * wt1
    f += fi[x1, y1, t0] * wx1 * wy1 * wt0
    f += fi[x1, y1, t1] * wx1 * wy1 * wt1
    return f


@nb.njit(parallel=True)
def interp3d_only(xi, yi, ti, fi, xo, yo, to, xcyclic=True):
    """Vectorized trilinear interpolation at one time level.

    ``xo`` and ``yo`` are one-dimensional arrays; ``to`` is a scalar time.
    Non-finite positions return NaN.
    """
    n = xo.shape[0]
    out = np.empty(n, dtype=np.float64)
    for i in nb.prange(n):
        if not (np.isfinite(xo[i]) and np.isfinite(yo[i]) and np.isfinite(to)):
            out[i] = np.nan
            continue
        out[i] = interp3d_point(xi, yi, ti, fi, xo[i], yo[i], to, xcyclic)
    return out


def _valid_points(xi, yi, ti, xo, yo, to, xcyclic):
    """Return the mask of finite points inside the spatial/temporal domain."""
    if xcyclic:
        x_ok = np.isfinite(xo)
    else:
        x_ok = np.isfinite(xo) & (xo >= np.min(xi)) & (xo <= np.max(xi))
    return (
        x_ok
        & np.isfinite(yo)
        & np.isfinite(to)
        & (yo >= np.min(yi))
        & (yo <= np.max(yi))
        & (to >= np.min(ti))
        & (to <= np.max(ti))
    )


def interp3d_value(xi, yi, ti, fi, xo, yo, to, xcyclic=True):
    """Interpolate ``fi`` at arbitrary positions; return NaN outside the grid."""
    xo = np.asarray(xo, dtype=np.float64)
    yo = np.asarray(yo, dtype=np.float64)
    to = float(to)
    f = np.full(xo.size, np.nan)
    valid = _valid_points(xi, yi, ti, xo, yo, to, xcyclic)
    if not np.any(valid):
        return f
    f[valid] = interp3d_only(xi, yi, ti, fi, xo[valid], yo[valid], to, xcyclic)
    return f


def interp3d_grad(xi, yi, ti, fi, xo, yo, to, xcyclic=True):
    """Return ``fi`` and its first derivatives at the requested points.

    Derivatives are centered finite differences in the interior.  At
    non-periodic boundaries the stencil is clamped, which reduces the local
    accuracy; periodic longitude uses the full 360-degree wrap.  Returns
    ``(f, df/dlon, df/dlat, df/dt)`` as arrays, with NaN outside the domain.
    """
    xo = np.asarray(xo, dtype=np.float64)
    yo = np.asarray(yo, dtype=np.float64)
    to = float(to)
    n = xo.size
    f = np.full(n, np.nan)
    fx = np.full(n, np.nan)
    fy = np.full(n, np.nan)
    ft = np.full(n, np.nan)
    valid = _valid_points(xi, yi, ti, xo, yo, to, xcyclic)
    if not np.any(valid):
        return f, fx, fy, ft

    xv = xo[valid]
    yv = yo[valid]

    dx = xi[1] - xi[0]
    dy = yi[1] - yi[0]
    dt = ti[1] - ti[0]

    fv = interp3d_only(xi, yi, ti, fi, xv, yv, to, xcyclic)
    xp, xm = safe_shift(xv, dx, xi[0], xi[-1], xcyclic)
    yp, ym = safe_shift(yv, dy, yi[0], yi[-1], False)
    tp, tm = safe_shift(to, dt, ti[0], ti[-1], False)

    fxv = (
        interp3d_only(xi, yi, ti, fi, xp, yv, to, xcyclic)
        - interp3d_only(xi, yi, ti, fi, xm, yv, to, xcyclic)
    ) / (2.0 * dx)
    fyv = (
        interp3d_only(xi, yi, ti, fi, xv, yp, to, xcyclic)
        - interp3d_only(xi, yi, ti, fi, xv, ym, to, xcyclic)
    ) / (2.0 * dy)
    ftv = (
        interp3d_only(xi, yi, ti, fi, xv, yv, tp, xcyclic)
        - interp3d_only(xi, yi, ti, fi, xv, yv, tm, xcyclic)
    ) / (2.0 * dt)

    f[valid] = fv
    fx[valid] = fxv
    fy[valid] = fyv
    ft[valid] = ftv
    return f, fx, fy, ft


def interp3d_grad2(xi, yi, ti, fi, xo, yo, to, xcyclic=True):
    """Return the value, first derivatives, and second derivatives of ``fi``.

    The result is ordered as ``(f, fx, fy, ft, fxx, fxy, fxt, fyx, fyy,
    fyt, ftt)``.  Mixed partial derivatives are computed by centered
    differences from the trilinearly interpolated field.
    """
    f, fx, fy, ft = interp3d_grad(xi, yi, ti, fi, xo, yo, to, xcyclic)
    xo = np.asarray(xo, dtype=np.float64)
    yo = np.asarray(yo, dtype=np.float64)
    to = float(to)

    n = xo.size
    fxx = np.full(n, np.nan)
    fxy = np.full(n, np.nan)
    fxt = np.full(n, np.nan)
    fyy = np.full(n, np.nan)
    fyt = np.full(n, np.nan)
    ftt = np.full(n, np.nan)
    valid = np.isfinite(f)
    if not np.any(valid):
        return (
            f,
            fx,
            fy,
            ft,
            fxx,
            fxy,
            fxt,
            fxy,
            fyy,
            fyt,
            ftt,
        )

    xv = xo[valid]
    yv = yo[valid]
    dx = xi[1] - xi[0]
    dy = yi[1] - yi[0]
    dt = ti[1] - ti[0]

    xp, xm = safe_shift(xv, dx, xi[0], xi[-1], xcyclic)
    yp, ym = safe_shift(yv, dy, yi[0], yi[-1], False)
    tp, tm = safe_shift(to, dt, ti[0], ti[-1], False)
    fv = f[valid]

    fxxv = (
        interp3d_only(xi, yi, ti, fi, xp, yv, to, xcyclic)
        - 2.0 * fv
        + interp3d_only(xi, yi, ti, fi, xm, yv, to, xcyclic)
    ) / (dx * dx)
    fyyv = (
        interp3d_only(xi, yi, ti, fi, xv, yp, to, xcyclic)
        - 2.0 * fv
        + interp3d_only(xi, yi, ti, fi, xv, ym, to, xcyclic)
    ) / (dy * dy)
    fttv = (
        interp3d_only(xi, yi, ti, fi, xv, yv, tp, xcyclic)
        - 2.0 * fv
        + interp3d_only(xi, yi, ti, fi, xv, yv, tm, xcyclic)
    ) / (dt * dt)
    fxyv = (
        interp3d_only(xi, yi, ti, fi, xp, yp, to, xcyclic)
        - interp3d_only(xi, yi, ti, fi, xp, ym, to, xcyclic)
        - interp3d_only(xi, yi, ti, fi, xm, yp, to, xcyclic)
        + interp3d_only(xi, yi, ti, fi, xm, ym, to, xcyclic)
    ) / (4.0 * dx * dy)
    fxtv = (
        interp3d_only(xi, yi, ti, fi, xp, yv, tp, xcyclic)
        - interp3d_only(xi, yi, ti, fi, xp, yv, tm, xcyclic)
        - interp3d_only(xi, yi, ti, fi, xm, yv, tp, xcyclic)
        + interp3d_only(xi, yi, ti, fi, xm, yv, tm, xcyclic)
    ) / (4.0 * dx * dt)
    fytv = (
        interp3d_only(xi, yi, ti, fi, xv, yp, tp, xcyclic)
        - interp3d_only(xi, yi, ti, fi, xv, yp, tm, xcyclic)
        - interp3d_only(xi, yi, ti, fi, xv, ym, tp, xcyclic)
        + interp3d_only(xi, yi, ti, fi, xv, ym, tm, xcyclic)
    ) / (4.0 * dy * dt)

    fxx[valid] = fxxv
    fxy[valid] = fxyv
    fxt[valid] = fxtv
    fyy[valid] = fyyv
    fyt[valid] = fytv
    ftt[valid] = fttv
    return (
        f,
        fx,
        fy,
        ft,
        fxx,
        fxy,
        fxt,
        fxy,
        fyy,
        fyt,
        ftt,
    )
