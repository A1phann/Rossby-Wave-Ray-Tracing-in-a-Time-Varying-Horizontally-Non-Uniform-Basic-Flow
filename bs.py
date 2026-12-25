"""Basic-state (background-flow) preprocessing for RWRT_ns.

Reads the time-varying horizontal wind, normalizes the coordinates, computes
the scaled absolute vorticity and its derivatives on demand, and solves the
meridional-wavenumber cubic of the Rossby-wave dispersion relation.
"""

import numba as nb
import netCDF4 as nc
import numpy as np
from scipy.ndimage import convolve

from constants import delt, omega, pi, rearth, undef
from interpolation import interp3d_grad, interp3d_grad2


nb_para_dic = {
    "nopython": True,
    "cache": True,
}


@nb.jit(["c16[:](c16[:])"], **nb_para_dic)
def roots_numba(p):
    """Return the complex roots of a polynomial (coefficients highest first)."""
    return np.roots(p)


def _axis_step(coord, name):
    """Validate a uniform one-dimensional coordinate and return its spacing.

    ``coord`` is in radians.  A non-uniform or non-monotonic coordinate raises
    an error because the interpolation kernels assume a regular grid.
    """
    diff = np.diff(coord)
    if diff.size == 0:
        raise ValueError(f"The {name} coordinate needs at least two points.")
    if not (np.all(diff > 0) or np.all(diff < 0)):
        raise ValueError(f"The {name} coordinate must be strictly monotonic.")
    if not np.allclose(diff, diff[0], rtol=1.0e-4, atol=0.0):
        raise ValueError(
            f"The {name} coordinate must be uniformly spaced; the interpolation "
            f"only supports a regular grid. Current spacing ranges from "
            f"{diff.min():.6g} to {diff.max():.6g} rad."
        )
    return abs(float(diff[0]))


class BS:
    """Container for the background wind, vorticity, and coordinates."""

    def __init__(
        self,
        nlon,
        nlat,
        nt,
        dt,
        read_dtype="float32",
        cal_dtype="float64",
    ):
        self.all_dtype = read_dtype
        self.all_dtype_ = cal_dtype
        self.nlon = nlon
        self.nlat = nlat
        self.dt = dt
        self.nt = nt
        self.xcyclic = False
        shape = (nlon, nlat, nt)

        # Default regular grid used when coordinate variables are absent.
        # The values are overwritten by the actual spacing when available.
        self.dx = 2.0 * pi / self.nlon
        self.dy = pi / (self.nlat - 1)

        # Store only the basic fields u, v, and scaled absolute vorticity q.
        # Derivatives are evaluated point by point when they are needed.
        self.u = np.zeros(shape, dtype=self.all_dtype)
        self.v = np.zeros(shape, dtype=self.all_dtype)
        self.q = np.zeros(shape, dtype=self.all_dtype_)
        self.lat = np.zeros(nlat, dtype=self.all_dtype_)
        self.lon = np.zeros(nlon, dtype=self.all_dtype_)

    def clean(self):
        """Release the large background arrays while keeping grid metadata."""
        for name in ("u", "v", "q", "lat", "lon", "t"):
            if hasattr(self, name):
                delattr(self, name)

    def getlon(self):
        """Return longitudes in radians."""
        return self.lon

    def getlat(self):
        """Return latitudes in radians."""
        return self.lat

    def gett(self):
        """Return the uniformly generated time axis in seconds."""
        return self.t

    def gradient_x(self, f_):
        """Differentiate a field along longitude.

        Interior points use centered differences.  A periodic axis uses a
        wrapped centered stencil; a regional axis uses one-sided differences
        at its two ends.
        """
        f = f_.astype(self.all_dtype_)
        fx = np.empty_like(f, dtype=self.all_dtype_)
        fx[1:-1, :, :] = (f[2:, :, :] - f[:-2, :, :]) / (2.0 * self.dx)
        if self.xcyclic:
            fx[0, :, :] = (f[1, :, :] - f[-1, :, :]) / (2.0 * self.dx)
            fx[-1, :, :] = (f[0, :, :] - f[-2, :, :]) / (2.0 * self.dx)
        else:
            fx[0, :, :] = (f[1, :, :] - f[0, :, :]) / self.dx
            fx[-1, :, :] = (f[-1, :, :] - f[-2, :, :]) / self.dx
        return fx

    def gradient_y(self, f_):
        """Differentiate a field along latitude; the axis is non-periodic."""
        f = f_.astype(self.all_dtype_)
        fy = np.empty_like(f, dtype=self.all_dtype_)
        fy[:, 1:-1, :] = (f[:, 2:, :] - f[:, :-2, :]) / (2.0 * self.dy)
        fy[:, 0, :] = (f[:, 1, :] - f[:, 0, :]) / self.dy
        fy[:, -1, :] = (f[:, -1, :] - f[:, -2, :]) / self.dy
        return fy

    def loadbs_ncfile(self, ncfile):
        """Load longitude, latitude, and the horizontal wind from NetCDF.

        The wind variables must have the layout ``(time, lat, lon)``.  Common
        aliases for each coordinate and wind variable are accepted.
        Coordinates are converted to radians and normalized to increasing
        order together with their corresponding data axes.  If longitude or
        latitude is absent, the regular grid implied by ``nlon`` / ``nlat``
        is generated.
        """
        lat_candidates = ["lat", "latitude", "Lat", "Latitude"]
        lon_candidates = ["lon", "longitude", "Lon", "Longitude"]
        u_candidates = ["u", "uwnd", "u-wind", "U"]
        v_candidates = ["v", "vwnd", "v-wind", "V"]

        ds = nc.Dataset(ncfile)
        try:

            def read_coord_deg(candidates):
                for name in candidates:
                    if name in ds.variables:
                        return np.array(ds.variables[name][:], dtype=self.all_dtype_)
                return None

            lat_deg = read_coord_deg(lat_candidates)
            lon_deg = read_coord_deg(lon_candidates)

            # Latitude: always normalized to increasing order.
            lat_flip = False
            if lat_deg is None:
                self.lat = (-0.5 * pi + np.arange(self.nlat) * self.dy).astype(
                    self.all_dtype_
                )
            else:
                if lat_deg.size != self.nlat:
                    raise ValueError(
                        f"Latitude count {lat_deg.size} does not match the "
                        f"latitude dimension of u ({self.nlat})."
                    )
                self.lat = (lat_deg * pi / 180.0).astype(self.all_dtype_)
                if not np.all(np.abs(self.lat) <= 0.5 * pi + 1.0e-12):
                    raise ValueError("Latitude must lie within [-90, 90] degrees.")
                lat_flip = bool(self.lat.size > 1 and self.lat[1] < self.lat[0])
                if lat_flip:
                    self.lat = self.lat[::-1].copy()
                self.dy = _axis_step(self.lat, "latitude")

            # Longitude: always normalized to increasing order.
            lon_flip = False
            if lon_deg is None:
                self.lon = (np.arange(self.nlon) * self.dx).astype(self.all_dtype_)
            else:
                if lon_deg.size != self.nlon:
                    raise ValueError(
                        f"Longitude count {lon_deg.size} does not match the "
                        f"longitude dimension of u ({self.nlon})."
                    )
                self.lon = (lon_deg * pi / 180.0).astype(self.all_dtype_)
                lon_flip = bool(self.lon.size > 1 and self.lon[1] < self.lon[0])
                if lon_flip:
                    self.lon = self.lon[::-1].copy()
                self.dx = _axis_step(self.lon, "longitude")

            # The time axis is generated from dt; the file's time variable is
            # deliberately not used.
            self.t = np.arange(self.nt) * self.dt

            def read_field(candidates):
                for name in candidates:
                    if name in ds.variables:
                        raw = np.ma.filled(ds.variables[name][:], np.nan)
                        return np.transpose(np.array(raw, dtype=self.all_dtype))
                return None

            u_data = read_field(u_candidates)
            v_data = read_field(v_candidates)
            if u_data is None or v_data is None:
                raise ValueError(
                    "The input file must contain both u and v wind fields "
                    f"(accepted names: {u_candidates} / {v_candidates})."
                )
            expected = (self.nlon, self.nlat, self.nt)
            for name, data in (("u", u_data), ("v", v_data)):
                if data.shape != expected:
                    raise ValueError(
                        f"The transposed shape of {name}, {data.shape}, does "
                        f"not match (nlon, nlat, nt)={expected}. Check that "
                        f"{name} is stored as (time, lat, lon)."
                    )

            # Flip the data on exactly the same axes as the coordinates.
            if lat_flip:
                u_data = np.ascontiguousarray(u_data[:, ::-1, :])
                v_data = np.ascontiguousarray(v_data[:, ::-1, :])
            if lon_flip:
                u_data = np.ascontiguousarray(u_data[::-1, :, :])
                v_data = np.ascontiguousarray(v_data[::-1, :, :])

            self.u = u_data
            self.v = v_data
        finally:
            ds.close()

    def calc_absolute_vorticity(self):
        """Compute the a-scaled absolute vorticity ``q = a * (zeta + f)``.

        ``q`` is stored as ``(lon, lat, time)``.  The northernmost and
        southernmost rows are copied from their adjacent rows, matching the
        legacy treatment of the latitudinal boundary.
        """
        v1 = self.v.astype(self.all_dtype_)
        u_cos = (self.u * np.cos(self.lat[None, :, None])).astype(self.all_dtype_)
        u_cos_y = self.gradient_y(u_cos)
        v_x = self.gradient_x(v1)
        cos_lat = np.cos(self.lat[1:-1])[None, :, None]
        f_coriolis = 2.0 * omega * np.sin(self.lat[1:-1])[None, :, None] * rearth
        self.q[:, 1:-1] = (v_x[:, 1:-1] - u_cos_y[:, 1:-1]) / cos_lat + f_coriolis
        self.q[:, 0] = self.q[:, 1]
        self.q[:, -1] = self.q[:, -2]

    def smth9(self, field, p=0.5, q=0.25):
        """Apply a nine-point weighted smoother to a three-dimensional field.

        ``p`` is the weight along the four axes and ``q`` is the weight at the
        four corners.  This diagnostic utility is retained for optional use
        and is not called by the ray-tracing workflow.
        """
        kernel = np.array(
            [
                [q / 4.0, p / 4.0, q / 4.0],
                [p / 4.0, -(p + q), p / 4.0],
                [q / 4.0, p / 4.0, q / 4.0],
            ]
        )
        smooth = field
        for i in range(smooth.shape[2]):
            smooth[1:-2, 1:-2, i] = (
                smooth[1:-2, 1:-2, i]
                + convolve(field[:, :, i], kernel, mode="constant", cval=0.0)[
                    1:-2, 1:-2
                ]
            )
        return smooth

    def _drop_duplicate_lon_endpoint(self):
        """Remove a duplicated 360-degree endpoint on a periodic longitude axis."""
        if self.nlon < 3:
            return
        if not np.isclose(self.lon[-1] - self.lon[0], 2.0 * pi, rtol=1.0e-8, atol=0.0):
            return
        if not np.isclose(self.dx, 2.0 * pi / (self.nlon - 1), rtol=1.0e-6, atol=0.0):
            return
        self.lon = self.lon[:-1].copy()
        self.u = np.ascontiguousarray(self.u[:-1, :, :])
        self.v = np.ascontiguousarray(self.v[:-1, :, :])
        self.q = np.zeros((self.nlon - 1, self.nlat, self.nt), dtype=self.all_dtype_)
        self.nlon -= 1
        print(
            "WARNING: longitude includes a duplicated 360-degree endpoint; "
            f"the last column was dropped (nlon -> {self.nlon})."
        )

    def ready(self, xcyclic=False):
        """Finalize the background state and choose the zonal boundary mode."""
        self.xcyclic = xcyclic
        if self.xcyclic:
            self._drop_duplicate_lon_endpoint()
        if self.xcyclic and self.nlon > 2:
            expected = 2.0 * pi / self.nlon
            if not np.isclose(self.dx, expected, rtol=1.0e-6, atol=0.0):
                raise ValueError(
                    "xcyclic=True requires longitudes that cover a full circle "
                    f"with uniform spacing: nlon={self.nlon}, file step="
                    f"{np.degrees(self.dx):.6f} deg, expected="
                    f"{np.degrees(expected):.6f} deg. Set xcyclic=False for a "
                    "regional grid."
                )
        self.calc_absolute_vorticity()

    def cal_bs_mercator_point(self, lon, lat, t):
        """Interpolate the basic state and its derivatives at given points.

        Parameters are arrays of longitude and latitude in radians and one
        time in seconds.  The returned array contains two Mercator winds,
        six wind derivatives, and eight vorticity-derivative fields used by
        the ray equations, all in the scaling expected by the kernels.
        Derivatives are evaluated only at the requested points; no full
        three-dimensional derivative arrays are stored.
        """
        lon = np.asarray(lon, dtype=self.all_dtype_) % (2.0 * pi)
        lat = np.asarray(lat, dtype=self.all_dtype_)

        # Make local copies: setting out-of-range values to NaN must not
        # modify the caller's state arrays.
        lon_eval = lon.copy()
        lat_eval = lat.copy()
        outside = np.abs(lat) > 0.5 * pi
        if np.any(outside):
            lon_eval[outside] = np.nan
            lat_eval[outside] = np.nan

        ures = interp3d_grad(
            self.lon,
            self.lat,
            self.t,
            self.u,
            lon_eval,
            lat_eval,
            t,
            self.xcyclic,
        )
        vres = interp3d_grad(
            self.lon,
            self.lat,
            self.t,
            self.v,
            lon_eval,
            lat_eval,
            t,
            self.xcyclic,
        )
        qres = interp3d_grad2(
            self.lon,
            self.lat,
            self.t,
            self.q,
            lon_eval,
            lat_eval,
            t,
            self.xcyclic,
        )
        (
            _q,
            q_x,
            q_y,
            q_t,
            q_xx,
            q_xy,
            q_xt,
            _q_yx,
            q_yy,
            q_yt,
            _q_tt,
        ) = qres
        u, u_x, u_y, u_t = ures
        v, v_x, v_y, v_t = vres

        cos_phi = np.cos(lat)
        sin_phi = np.sin(lat)
        mask = np.ones(cos_phi.shape, dtype=self.all_dtype_)
        mask[np.abs(cos_phi) <= 0.0175] = 0.0
        # Avoid division by zero at the poles; the mask removes those points.
        cos_phi = cos_phi * mask + (1.0 - mask) * 1.0e-6

        qm_xx = q_xx * mask
        qm_yx = q_xy * cos_phi * mask
        qm_xy = q_xy * mask
        qm_yy = (q_yy * cos_phi - q_y * sin_phi) * cos_phi * mask

        qm_x = q_x * mask
        qm_y = q_y * cos_phi * mask

        um_x = u_x / cos_phi * mask
        vm_x = v_x / cos_phi * mask
        um_y = (u_y + np.tan(lat) * u) * mask
        vm_y = (v_y + np.tan(lat) * v) * mask

        um = u / cos_phi * mask
        vm = v / cos_phi * mask
        um_t = u_t / cos_phi * mask
        vm_t = v_t / cos_phi * mask

        qm_xt = q_xt * mask
        qm_yt = q_yt * cos_phi * mask
        return np.array(
            [
                um,
                vm,
                um_x,
                um_y,
                um_t,
                vm_t,
                vm_x,
                vm_y,
                qm_x,
                qm_y,
                qm_xt,
                qm_yt,
                qm_xx,
                qm_xy,
                qm_yx,
                qm_yy,
            ],
            dtype=self.all_dtype_,
        )


def change_roots_order(mwn, deg):
    """Sort up to three real roots and discard roots with ``|m| > 100``.

    The ordering follows the legacy routine so that existing post-processing
    scripts see the same root slots.  ``deg`` is updated when a root is
    discarded.
    """
    if deg == 3:
        bestidx = 1
        for i in range(1, 3):
            if mwn[i] >= 0.0 and mwn[i] < mwn[bestidx]:
                mwn[i], mwn[bestidx] = mwn[bestidx], mwn[i]
                bestidx = i
        if mwn[0] < 0:
            mwn[0], mwn[1] = mwn[1], mwn[0]
        if (mwn[1] < 0 and mwn[2] < 0 and mwn[1] < mwn[2]) or (
            mwn[1] > 0 and mwn[2] < 0.0
        ):
            mwn[1], mwn[2] = mwn[2], mwn[1]
    elif deg == 2:
        for i in range(3):
            if (not np.isnan(mwn[i])) and mwn[i] > 0:
                mwn[i], mwn[0] = mwn[0], mwn[i]
                break
            else:
                mwn[i], mwn[1] = mwn[1], mwn[i]
                break
    elif deg == 1:
        for i in range(3):
            if (not np.isnan(mwn[i])) and mwn[i] >= 0 and i != 0:
                mwn[i], mwn[0] = mwn[0], mwn[i]
            elif (not np.isnan(mwn[i])) and mwn[i] <= 0.0 and i != 2:
                mwn[i], mwn[1] = mwn[1], mwn[i]
    for i in range(3):
        if (not np.isnan(mwn[i])) and abs(mwn[i]) > 100.0:
            mwn[i] = np.nan
            deg -= 1
    return mwn[::-1], deg


def cal_ky(fu, fv, fqx, fqy, freq, zwn, iz=0):
    """Solve the dispersion relation for real meridional wavenumbers.

    Parameters
    ----------
    fu, fv : ndarray
        Mercator background winds ``u / cos(lat)`` and ``v / cos(lat)``.
    fqx, fqy : ndarray
        Scaled Mercator gradients of absolute vorticity.
    freq : float
        Dimensional angular frequency in rad s-1.
    zwn : float
        Dimensionless initial zonal wavenumber ``k a``.
    iz : int, optional
        Index of the zonal wavenumber in the output arrays (kept for API
        compatibility).

    Returns
    -------
    mwn_list : ndarray, shape (npoints, 3)
        Real roots in the legacy order; unused slots contain NaN.
    lens : ndarray, shape (npoints,)
        Number of real roots retained at each point.
    """
    mwn_list = np.full((len(fu), 3), np.nan)
    lens = np.zeros(len(fu))
    if zwn != 0:
        # Coefficients are in ascending powers of the dimensionless
        # meridional wavenumber m = l a.  ``np.roots`` expects the reverse.
        ps = freq / zwn * rearth
        coeff_ = np.stack(
            [
                (zwn**3) * (fu - ps - (fqy / zwn**2)),
                (zwn**2) * fv + fqx,
                zwn * (fu - ps),
                fv,
            ],
            axis=-1,
        )
        for i in range(coeff_.shape[0]):
            coeff = coeff_[i, :]
            # Automatically lower the polynomial degree when leading
            # coefficients vanish (for example, when v = 0).
            deg = 3
            while deg > 0 and abs(coeff[deg]) == 0.0:
                deg -= 1
            coeff = coeff[0 : deg + 1]
            if deg < 1:
                mwn_list[i, :] = np.array([undef] * 3)
                lens[i] = 0
            else:
                roots = roots_numba(coeff[::-1] + 0j)
                real_roots = [root.real for root in roots if abs(root.imag) < delt]
                roots_num = len(real_roots)
                mwn = np.array(real_roots[:3] + [undef] * (3 - roots_num))
                mwn, roots_num = change_roots_order(mwn, roots_num)
                mwn_list[i, :] = mwn
                lens[i] = roots_num
    return mwn_list, lens
