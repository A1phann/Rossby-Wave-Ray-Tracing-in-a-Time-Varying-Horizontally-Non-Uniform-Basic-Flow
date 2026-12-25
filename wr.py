"""Ray-tracing engine for barotropic Rossby waves on a time-varying background.

The ray state contains the longitude, latitude, two components of the local
wavenumber, a WKB amplitude factor, two group-velocity components, the
cumulative phase change, and the angular frequency.  The time integration is
performed by :meth:`WR.ray_run`.
"""

import sys

import numba as nb
import numpy as np
from netCDF4 import Dataset

from bs import BS, cal_ky
from constants import day, deg2rad, hour, pi, rad2deg, rearth, undef


# Numba compiles the kernels for the actual array dtypes.  Only float64 is
# supported for the calculation arrays; see WR.__init__.
nb_para_dic = {
    "nopython": True,
    "cache": True,
}

_RETURN_SIGNATURE = "Tuple((" + "f8[:,:,:]," * 9 + "))"
_ARGUMENT_SIGNATURE = "(" + "f8[:,:,:]," * 20 + "f8[:,:,:])"
_SIGNATURE = _RETURN_SIGNATURE + _ARGUMENT_SIGNATURE
# The kernel returns nine 3-D arrays and accepts twenty-one 3-D arrays.  The
# explicit signature keeps the hot loop monomorphic and compatible with
# Numba's on-disk cache.  It must be updated if the kernel signature changes.


def progress_bar(current, total, bar_length=50):
    """Print a simple in-place progress bar."""
    percent = float(current) / total
    arrow = "=" * int(round(percent * bar_length) - 1) + ">"
    spaces = " " * (bar_length - len(arrow))

    sys.stdout.write(f"\rprocess: [{arrow + spaces}] {int(round(percent * 100))}%")
    sys.stdout.flush()


@nb.jit([_SIGNATURE], **nb_para_dic)
def core_diffun(
    kx,
    ky,
    amp,
    freq,
    fmu,
    fmv,
    fmut,
    fmvt,
    fmux,
    fmuy,
    fmvx,
    fmvy,
    ug,
    vg,
    fmqxt,
    fmqyt,
    fmqxx,
    fmqxy,
    fmqyx,
    fmqyy,
    lat,
):
    """Evaluate the right-hand side of the ray equations.

    All array arguments have shape ``(root, source, zonal_wavenumber)``.
    Lengths are normalized by the Earth radius.  The basic-state variables
    are the a-scaled, Mercator-frame quantities supplied by
    :meth:`bs.BS.cal_bs_mercator_point`.  The returned derivatives are

    ``(dlon, dlat, dkx, dky, damp, dug, dvg, dphase, dfreq)``

    with respect to time.  They include the ``1 / a`` factor for the angular
    coordinates and wavenumbers.
    """
    kap = ky / kx
    kap2 = kap * kap
    kap1 = 1.0 + kap2
    kk = kx * kx * kap1
    # d(k a)/dt: zonal wavenumber equation in Mercator coordinates.
    dzwn = -kx * ((fmux + kap * fmvx) + (kap * fmqxx - fmqyx) / kk)
    # d(l a)/dt: meridional wavenumber equation.
    dmwn = -kx * ((fmuy + kap * fmvy) + (kap * fmqxy - fmqyy) / kk)
    # d(ln A)/dt: WKB amplitude equation (A is the state variable `amp`).
    damp1 = 2.0 * (fmux + fmvy + kap * (fmvx + fmuy)) / kap1
    damp2 = 2.0 * (kap * (fmqxx - fmqyy) + (kap2 - 1.0) * fmqxy) / (kk * kap1)
    damp3 = -2.0 * np.sin(lat) * fmv
    damp = damp1 + damp2 + damp3
    # d(omega)/dt: explicit time dependence of the background flow.
    # The vorticity terms follow (q_xt * l - q_yt * k) / K**2.
    dfreq = kx * ((fmut + kap * fmvt) + (kap * fmqxt - fmqyt) / kk)
    # d(Theta)/dt = 2 (k u_M + l v_M) - 2 omega.  The state stores
    # dimensionless K = k a and L = l a, hence the 1 / a factor below.
    dphase = 2.0 * (kx * fmu + ky * fmv) / rearth - 2.0 * freq
    # Mercator group velocities and the remaining state derivatives.
    dlon = ug / rearth
    dlat = vg * np.cos(lat) / rearth
    dkx = dzwn / rearth
    dky = dmwn / rearth
    damp_dt = damp * amp / rearth
    dfreq /= rearth
    # The two group-velocity entries are diagnostic states.  Their time
    # derivatives equal the velocities themselves in this scaling, which
    # lets the RK4 update return the stage-averaged group velocity.
    dug = ug
    dvg = vg
    return dlon, dlat, dkx, dky, damp_dt, dug, dvg, dphase, dfreq


@nb.jit(**nb_para_dic)
def core_rk4_step(y, k1, k2, k3, k4, dt):
    """Advance one RK4 step and return a new state without modifying ``y``."""
    temp = y.copy()
    ks = (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    temp[0:5] = y[0:5] + ks[0:5]
    # Store the RK4-weighted group velocity instead of integrating it.
    temp[5, 6] = ks[5, 6] / dt
    # The phase (index 7) and frequency (index 8) are integrated normally.
    temp[7:] = y[7:] + ks[7:]
    return temp


@nb.jit(nopython=True, cache=True)
def cal_dis(lon_curr, lat_curr, lon_prev, lat_prev):
    """Return the great-circle angular distance between two positions (rad)."""
    dlon = lon_curr - lon_prev
    dlat = lat_curr - lat_prev
    # Haversine formula; atan2 is more stable than arccos for small angles.
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat_prev) * np.cos(lat_curr) * np.sin(dlon / 2.0) ** 2
    )
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    return np.abs(c)


@nb.jit(nopython=True, cache=True)
def cal_ugvg_extent(fu, fv, fqx, fqy, zwn, mwn):
    """Compute Mercator group velocities from the Rossby dispersion relation.

    ``fu`` and ``fv`` are ``u / cos(lat)`` and ``v / cos(lat)``; ``fqx`` and
    ``fqy`` are the scaled absolute-vorticity gradients; ``zwn`` and ``mwn``
    are the dimensionless zonal and meridional wavenumbers ``k a`` and ``l a``.
    """
    kap = mwn / zwn
    kap2 = kap * kap
    kap1 = 1.0 + kap2
    kk = zwn * zwn * kap1  # zwn**2 + mwn**2
    denom = kk * kap1
    # Group velocity is the derivative of the dispersion relation with
    # respect to the zonal and meridional wavenumbers.
    ug = fu + (((1.0 - kap2) * fqy) - (2.0 * kap * fqx)) / denom
    vg = fv + ((2.0 * kap * fqy) + ((1.0 - kap2) * fqx)) / denom
    return ug, vg


class WR:
    """Barotropic Rossby-wave ray tracing on a time-varying basic state.

    Attributes
    ----------
    bs : bs.BS
        Background-flow object containing the wind, vorticity, and coordinates.
    nzwn : int
        Number of initial zonal wavenumbers.
    zwn : ndarray, shape (nzwn,)
        Initial dimensionless zonal wavenumbers ``k a``.
    nsource : int
        Number of source locations.
    source_lon, source_lat : ndarray, shape (nsource,)
        Source coordinates in radians; latitude has the outer loop.
    tstep : ndarray, shape (1,)
        Integration time step in seconds.
    ttotal : float
        Requested integration duration in seconds.
    nt : int
        Number of stored time levels, ``int(ttotal / tstep) + 1``.
    rlon, rlat : ndarray, shape (nt, 3, nsource, nzwn)
        Ray longitude and latitude in radians.
    rzwn, rmwn : ndarray
        Dimensionless local zonal and meridional wavenumbers ``k a`` and ``l a``.
    ramp : ndarray
        WKB amplitude factor; its initial value is one.
    rug, rvg : ndarray
        Mercator-frame group velocities ``a d(lambda)/dt`` and
        ``a d(phi)/dt / cos(phi)`` in m s-1.
    rphase : ndarray
        Cumulative, unwrapped wave-phase change in radians, with
        ``d(rphase)/dt = 2 (K u_M + L v_M) / a - 2 omega``, where
        ``K = k a`` and ``L = l a``.  Valid initial roots start from zero.
    rfreq : ndarray
        Angular frequency of the wave along the ray in rad s-1.

    The second array axis has three slots for the up to three real
    meridional-wavenumber roots.  Unused roots and terminated rays are NaN.
    """

    def __init__(
        self,
        zwn,
        lon_list,
        lat_list,
        dt,
        tstep=1.0 * hour,
        ttotal=20.0 * day,
        freq=0,
        cal_dtype="float64",
        read_dtype="float32",
        cut_off=0.1,
        tstart=0,
        tstart_YYYYmmddHHMM=None,
        inputfile=None,
    ):
        """Initialize the background-flow container and the ray arrays.

        Parameters follow the names in the module-level example.  All time
        arguments are in seconds; ``zwn`` is dimensionless ``k a``.
        """
        if cal_dtype != "float64":
            raise ValueError(
                "cal_dtype='float64' is currently the only supported "
                "calculation precision."
            )
        if tstep <= 0.0:
            raise ValueError("tstep must be positive.")
        if dt <= 0.0:
            raise ValueError("dt must be positive.")
        if ttotal < 0.0:
            raise ValueError("ttotal must be non-negative.")

        self.all_dtype = cal_dtype
        ny, nx, nt = self.get_default_nlon_and_nlat_and_nt(inputfile)
        self.bs = BS(nx, ny, nt, dt, read_dtype=read_dtype, cal_dtype=cal_dtype)

        # Store the step as a one-element array for compatibility with the
        # original API, where a time step could be passed as an array.
        self.tstep = np.array([tstep], dtype=self.all_dtype)
        self.ttotal = ttotal
        self.freq = np.array([freq], dtype=self.all_dtype)
        self.nzwn = len(zwn)
        self.zwn = np.array(zwn, dtype=self.all_dtype)

        nnx = len(lon_list)
        nny = len(lat_list)
        self.nsource = nnx * nny
        self.source_lon = np.zeros(self.nsource, dtype=self.all_dtype)
        self.source_lat = np.zeros(self.nsource, dtype=self.all_dtype)

        self.nt = int(self.ttotal / self.tstep[0]) + 1
        self.tstart = tstart
        self.tstart_YYYYmmddHHMM = tstart_YYYYmmddHHMM

        # Shape: (time, root, source, initial zonal wavenumber).
        shape = (self.nt, 3, self.nsource, self.nzwn)
        self.rphase = np.full(shape, undef, dtype=self.all_dtype)
        self.rfreq = np.full(shape, undef, dtype=self.all_dtype)
        self.rlon = np.full(shape, undef, dtype=self.all_dtype)
        self.rlat = np.full(shape, undef, dtype=self.all_dtype)
        self.rzwn = np.full(shape, undef, dtype=self.all_dtype)
        self.rmwn = np.full(shape, undef, dtype=self.all_dtype)
        self.ramp = np.full(shape, undef, dtype=self.all_dtype)
        self.rug = np.full(shape, undef, dtype=self.all_dtype)
        self.rvg = np.full(shape, undef, dtype=self.all_dtype)

        # A great-circle displacement guard in radians.  The default cut-off
        # is 0.1 rad per 1-hour step, scaled linearly with the time step.
        self.cut_off = cut_off * float(self.tstep[0]) / 3600.0

    def get_default_nlon_and_nlat_and_nt(self, ncfile):
        """Read grid dimensions from an input NetCDF file.

        Coordinate variables are preferred when present.  If either
        longitude or latitude is absent, the last two dimensions of the
        zonal wind are used as ``(lat, lon)``.  The first dimension of the
        wind is always interpreted as time.
        """
        import netCDF4 as nc

        with nc.Dataset(ncfile) as ds:
            u_candidates = ["u", "uwnd", "u-wind", "U"]
            u_var = next(
                (ds.variables[name] for name in u_candidates if name in ds.variables),
                None,
            )
            if u_var is None:
                raise ValueError(
                    "The input file does not contain a zonal wind variable "
                    f"(candidates: {u_candidates})."
                )

            nt = u_var.shape[0]
            lat_candidates = ["lat", "latitude", "Lat", "Latitude"]
            lon_candidates = ["lon", "longitude", "Lon", "Longitude"]
            lat_var = next(
                (ds.variables[name] for name in lat_candidates if name in ds.variables),
                None,
            )
            lon_var = next(
                (ds.variables[name] for name in lon_candidates if name in ds.variables),
                None,
            )

            if lat_var is None or lon_var is None:
                nlat, nlon = u_var.shape[-2], u_var.shape[-1]
                print(
                    "WARNING: longitude/latitude variables are missing; "
                    "using the last two dimensions of u as (lat, lon)."
                )
            else:
                nlat, nlon = lat_var.shape[0], lon_var.shape[0]
            return nlat, nlon, nt

    def get_defualt_nlon_and_nlat_and_nnt(self, ncfile):
        """Deprecated spelling of :meth:`get_default_nlon_and_nlat_and_nt`."""
        return self.get_default_nlon_and_nlat_and_nt(ncfile)

    def check_time_broad(self):
        """Check that the complete integration interval lies in the data.

        One central time difference at ``tstart`` needs the preceding record,
        and the last RK4 stage needs the record at ``tstart + ttotal``.  Hence
        ``dt <= tstart`` and ``tstart + ttotal <= (nt - 1) * dt``.
        """
        start_time = float(self.tstart)
        end_time = start_time + float(self.ttotal)
        data_end_time = (self.bs.nt - 1) * self.bs.dt

        if start_time < self.bs.dt:
            raise ValueError(
                "The integration start time must be at least one background "
                "time interval after the first record (tstart >= dt)."
            )
        if end_time > data_end_time + 1.0e-9 * max(1.0, self.bs.dt):
            raise ValueError(
                "The integration end time exceeds the last background record "
                "(tstart + ttotal must be <= (nt - 1) * dt)."
            )

    def set_source_array(self, lon_list, lat_list):
        """Populate source arrays from longitude and latitude lists in degrees.

        Longitudes are wrapped to [0, 360).  The source index runs with
        latitude as the outer loop and longitude as the inner loop.
        """
        lat_values = np.asarray(lat_list, dtype=float)
        if np.any(lat_values > 89.0) or np.any(lat_values < -89.0):
            raise ValueError("Source latitude must lie within [-89, 89] degrees.")

        idx = 0
        for lat_deg in lat_values:
            for lon_deg in lon_list:
                self.source_lon[idx] = (lon_deg % 360.0) * deg2rad
                self.source_lat[idx] = lat_deg * deg2rad
                idx += 1

    def ray_info(self):
        """Print a summary of the source points, steps, and wavenumbers."""
        print("=" * 78)
        print("RWRT_ns: Barotropic Rossby Wave Ray Tracing")
        print("Time-varying, horizontally non-uniform basic flow")
        print(f"Basic-state grid (nlon x nlat): {self.bs.nlon} x {self.bs.nlat}")
        print(f"Initial zonal wavenumbers (nzwn={self.nzwn}):")
        print(" " * 15 + " ".join(f"{z:.1f}" for z in self.zwn))
        print(f"Source locations (total {self.nsource} points):")
        for i in range(self.nsource):
            lon_deg = self.source_lon[i] * rad2deg
            lat_deg = self.source_lat[i] * rad2deg
            print(" " * 15 + f"{lon_deg:7.2f}, {lat_deg:7.2f}")
        print(f"Time step (s): {self.tstep[0]:.1f}")
        print(f"Total integration time (days): {self.ttotal / day:.2f}")
        print(f"Total stored time levels (nt): {self.nt}")
        print("=" * 78)

    def cal_ugvg(self, fu, fv, fqx, fqy, zwn, mwn):
        """Compute group velocity for one or more meridional-wavenumber roots.

        This is a thin compatibility wrapper around :func:`cal_ugvg_extent`.
        """
        return cal_ugvg_extent(fu, fv, fqx, fqy, zwn, mwn)

    def ray_initial(self):
        """Set the initial position, wavenumbers, amplitude, phase, and frequency.

        At each source and each initial zonal wavenumber, the dispersion
        relation is solved for real meridional wavenumbers.  Up to three
        roots populate the ``root`` axis; missing roots remain NaN.
        """
        idx0 = 0
        self.rlon[idx0, :, :, :] = self.source_lon[None, None, :, None]
        self.rlat[idx0, :, :, :] = self.source_lat[None, None, :, None]
        lon0 = self.source_lon[:]
        lat0 = self.source_lat[:]
        t0 = self.tstart
        res = self.bs.cal_bs_mercator_point(lon0, lat0, t0)
        (
            fmu,
            fmv,
            fmux,
            fmuy,
            fmut,
            fmvt,
            fmvx,
            fmvy,
            fmqx,
            fmqy,
            fmqxt,
            fmqyt,
            fmqxx,
            fmqxy,
            fmqyx,
            fmqyy,
        ) = res

        self.rzwn[idx0, :, :, :] = self.zwn[None, None, :]
        for iz in range(self.nzwn):
            kx = self.zwn[iz]
            m_list, _ = cal_ky(fmu, fmv, fmqx, fmqy, self.freq, kx)
            m_val = np.transpose(m_list, (1, 0))
            self.rmwn[idx0, :, :, iz] = m_val
            self.ramp[idx0, :, :, iz] = 1.0
            valid_root = np.isfinite(m_val)
            self.rphase[idx0, :, :, iz] = np.where(valid_root, 0.0, undef)
            ug0, vg0 = self.cal_ugvg(fmu, fmv, fmqx, fmqy, kx, m_val)
            self.rug[idx0, :, :, iz] = ug0
            self.rvg[idx0, :, :, iz] = vg0
            self.rfreq[idx0, :, :, iz] = self.freq

    def diffun(self, y, t):
        """Return the time derivative of the nine-component ray state.

        The state is ordered as ``[lon, lat, k a, l a, amplitude,
        ug, vg, phase, frequency]``.  ``lon``, ``lat``, and the cumulative
        phase are in radians; time is in seconds; the wavenumbers are
        dimensionless.  The returned array has the same shape as ``y``.  If
        all wavenumbers exceed the guard value or all latitudes leave the
        sphere, the second return value is one and the caller stops the
        integration.
        """
        lon, lat, kx, ky, amp, freq = (
            y[0],
            y[1],
            y[2],
            y[3],
            y[4],
            y[-1],
        )
        error_num = 0
        if (np.abs(lat) >= 0.5 * pi).all():
            error_num = 1

        # cal_bs_mercator_point makes a local copy of latitude, so in-place
        # masking of out-of-domain points does not modify the RK4 stage.
        res = self.bs.cal_bs_mercator_point(lon.reshape(-1), lat.reshape(-1), t)
        (
            fmu,
            fmv,
            fmux,
            fmuy,
            fmut,
            fmvt,
            fmvx,
            fmvy,
            fmqx,
            fmqy,
            fmqxt,
            fmqyt,
            fmqxx,
            fmqxy,
            fmqyx,
            fmqyy,
        ) = res
        shape = lon.shape
        (
            fmu,
            fmv,
            fmux,
            fmuy,
            fmut,
            fmvt,
            fmvx,
            fmvy,
            fmqx,
            fmqy,
            fmqxt,
            fmqyt,
            fmqxx,
            fmqxy,
            fmqyx,
            fmqyy,
        ) = (
            fmu.reshape(shape),
            fmv.reshape(shape),
            fmux.reshape(shape),
            fmuy.reshape(shape),
            fmut.reshape(shape),
            fmvt.reshape(shape),
            fmvx.reshape(shape),
            fmvy.reshape(shape),
            fmqx.reshape(shape),
            fmqy.reshape(shape),
            fmqxt.reshape(shape),
            fmqyt.reshape(shape),
            fmqxx.reshape(shape),
            fmqxy.reshape(shape),
            fmqyx.reshape(shape),
            fmqyy.reshape(shape),
        )

        # Work on a copy: the RK4 stages must not modify their input state.
        ky = y[3].copy()
        if (np.abs(ky) >= 100.0).all():
            error_num = 1
        invalid = np.abs(ky) >= 100.0
        ky[invalid] = np.nan

        ug, vg = cal_ugvg_extent(fmu, fmv, fmqx, fmqy, kx, ky)
        (
            dlon,
            dlat,
            dkx,
            dky,
            damp_dt,
            dug,
            dvg,
            dphase,
            dfreq,
        ) = core_diffun(
            kx,
            ky,
            amp,
            freq,
            fmu,
            fmv,
            fmut,
            fmvt,
            fmux,
            fmuy,
            fmvx,
            fmvy,
            ug,
            vg,
            fmqxt,
            fmqyt,
            fmqxx,
            fmqxy,
            fmqyx,
            fmqyy,
            lat,
        )
        dlon[invalid] = np.nan
        dlat[invalid] = np.nan
        dkx[invalid] = np.nan
        dky[invalid] = np.nan
        damp_dt[invalid] = np.nan
        dug[invalid] = np.nan
        dvg[invalid] = np.nan
        dphase[invalid] = np.nan
        dfreq[invalid] = np.nan
        return (
            np.array(
                [dlon, dlat, dkx, dky, damp_dt, dug, dvg, dphase, dfreq],
                dtype=self.all_dtype,
            ),
            error_num,
        )

    def rk4_step(self, y, t):
        """Advance one step with the classical fourth-order Runge-Kutta method.

        The three intermediate stages are evaluated at ``t + dt/2``,
        ``t + dt/2``, and ``t + dt``.  This is essential when the basic state
        changes in time.  On a terminal guard the previous state is returned
        unchanged together with ``err == 1``.
        """
        dt = float(self.tstep[0])
        k1, err = self.diffun(y, t)
        if err == 1:
            return y, err
        k2, err = self.diffun(y + 0.5 * dt * k1, t + 0.5 * dt)
        if err == 1:
            return y, err
        k3, err = self.diffun(y + 0.5 * dt * k2, t + 0.5 * dt)
        if err == 1:
            return y, err
        k4, err = self.diffun(y + dt * k3, t + dt)
        if err == 1:
            return y, err
        return core_rk4_step(y, k1, k2, k3, k4, dt), err

    def ray_run(self):
        """Integrate all rays in time and fill the output arrays in place."""
        self.ray_initial()
        y = np.array(
            [
                self.rlon[0, :, :, :],
                self.rlat[0, :, :, :],
                self.rzwn[0, :, :, :],
                self.rmwn[0, :, :, :],
                self.ramp[0, :, :, :],
                self.rug[0, :, :, :],
                self.rvg[0, :, :, :],
                self.rphase[0, :, :, :],
                self.rfreq[0, :, :, :],
            ],
            dtype=self.all_dtype,
        )

        step = float(self.tstep[0])
        for it in range(self.nt - 1):
            t = it * step + self.tstart
            progress_bar(it, self.nt, bar_length=50)
            result, err = self.rk4_step(y, t)
            if err == 1:
                break

            lon_new = result[0]
            lat_new = result[1]
            kx_new = result[2]
            ky_new = result[3]
            amp_new = result[4]
            phase_new = result[7]
            freq_new = result[-1]

            # Stop rays that leave the sphere.
            invalid = np.abs(lat_new) >= 0.5 * pi
            lon_new[invalid] = np.nan
            lat_new[invalid] = np.nan
            kx_new[invalid] = np.nan
            ky_new[invalid] = np.nan
            amp_new[invalid] = np.nan
            phase_new[invalid] = np.nan
            freq_new[invalid] = np.nan

            # Stop rays whose step exceeds the great-circle displacement guard.
            ddis = cal_dis(lon_new, lat_new, self.rlon[it], self.rlat[it])
            invalid = np.abs(ddis) >= self.cut_off
            lon_new[invalid] = np.nan
            lat_new[invalid] = np.nan
            kx_new[invalid] = np.nan
            ky_new[invalid] = np.nan
            amp_new[invalid] = np.nan
            phase_new[invalid] = np.nan
            freq_new[invalid] = np.nan

            if np.isnan(lon_new).all():
                break

            # Evaluate the group velocity at the new time level, not at the
            # beginning of the step.  This keeps the diagnostic consistent
            # with the time-dependent basic state.
            t_new = t + step
            res = self.bs.cal_bs_mercator_point(
                lon_new.reshape(-1), lat_new.reshape(-1), t_new
            )
            (
                fmu,
                fmv,
                fmux,
                fmuy,
                fmut,
                fmvt,
                fmvx,
                fmvy,
                fmqx,
                fmqy,
                fmqxt,
                fmqyt,
                fmqxx,
                fmqxy,
                fmqyx,
                fmqyy,
            ) = res
            shape = result[0].shape
            ug_new, vg_new = cal_ugvg_extent(
                fmu.reshape(shape),
                fmv.reshape(shape),
                fmqx.reshape(shape),
                fmqy.reshape(shape),
                kx_new,
                ky_new,
            )

            self.rlon[it + 1, :, :, :] = lon_new
            self.rlat[it + 1, :, :, :] = lat_new
            self.rzwn[it + 1, :, :, :] = kx_new
            self.rmwn[it + 1, :, :, :] = ky_new
            self.ramp[it + 1, :, :, :] = amp_new
            self.rug[it + 1, :, :, :] = ug_new
            self.rvg[it + 1, :, :, :] = vg_new
            self.rphase[it + 1, :, :, :] = phase_new
            self.rfreq[it + 1, :, :, :] = freq_new

            y = np.array(
                [
                    self.rlon[it + 1, :, :, :],
                    self.rlat[it + 1, :, :, :],
                    self.rzwn[it + 1, :, :, :],
                    self.rmwn[it + 1, :, :, :],
                    self.ramp[it + 1, :, :, :],
                    self.rug[it + 1, :, :, :],
                    self.rvg[it + 1, :, :, :],
                    self.rphase[it + 1, :, :, :],
                    self.rfreq[it + 1, :, :, :],
                ],
                dtype=self.all_dtype,
            )

        # Remaining time levels stay NaN because the arrays were prefilled
        # with `undef` at initialization.

    def output(self, wrfile):
        """Write ray-tracing results to a NetCDF4 file."""
        from datetime import datetime

        print("\nWriting ray tracing results to file...")
        out_type = self.all_dtype
        with Dataset(wrfile, "w", format="NETCDF4") as ds:
            global_attrs = {
                "Title": "Rossby Wave Ray Tracing in a Time-Varying Flow (RWRT_ns)",
                "Author": (
                    "Dr. Candidate LIU Yifan, Prof. LI Jianping, " "Ms. YANG Yinan"
                ),
                "Version": "2026-04-11 Ver.",
                "Institution": ("COAS/AFO/POL/DOMES/COCN, OUC, Qingdao, China"),
                "History": (
                    f"Created on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
                ),
                "tstart": self.tstart_YYYYmmddHHMM or "",
                "tstart_format": "YYYYmmddHHMM",
            }
            for name, value in global_attrs.items():
                ds.setncattr(name, value)

            ds.createDimension("zwn", self.nzwn)
            ds.createDimension("source", self.nsource)
            ds.createDimension("root", 3)
            ds.createDimension("time", self.nt)

            tstart_var = ds.createVariable("tstart", out_type)
            tstart_var.assignValue(self.tstart)
            tstart_var.units = "seconds"
            tstart_var.long_name = (
                "Integration start time from the first background record"
            )
            tstep_var = ds.createVariable("tstep", out_type)
            tstep_var.assignValue(float(self.tstep[0]))
            tstep_var.units = "seconds"
            tstep_var.long_name = "Integration time step"

            zwn_var = ds.createVariable("zwn", out_type, ("zwn",))
            zwn_var[:] = self.zwn
            zwn_var.units = "1"
            zwn_var.long_name = "Initial dimensionless zonal wavenumber k*a"

            source_index = ds.createVariable("source_index", "i4", ("source",))
            source_index[:] = np.arange(self.nsource)
            source_index.long_name = (
                "Source index (latitude-outer, longitude-inner ordering)"
            )
            source_lon_var = ds.createVariable("source_lon", out_type, ("source",))
            source_lon_var[:] = self.source_lon * rad2deg
            source_lon_var.units = "degrees_east"
            source_lon_var.long_name = "Source longitude"
            source_lat_var = ds.createVariable("source_lat", out_type, ("source",))
            source_lat_var[:] = self.source_lat * rad2deg
            source_lat_var.units = "degrees_north"
            source_lat_var.long_name = "Source latitude"

            time_index = ds.createVariable("time_index", "i4", ("time",))
            time_index[:] = np.arange(self.nt)
            time_index.long_name = "Integration time-level index"
            time_var = ds.createVariable("time", out_type, ("time",))
            time_var[:] = self.tstart + np.arange(self.nt) * float(self.tstep[0])
            time_var.units = "seconds"
            time_var.long_name = (
                "Time from the first background record (tstart + index*tstep)"
            )

            dims = ("time", "root", "source", "zwn")
            rlon_var = ds.createVariable("rlon", out_type, dims)
            rlat_var = ds.createVariable("rlat", out_type, dims)
            rzwn_var = ds.createVariable("rzwn", out_type, dims)
            rmwn_var = ds.createVariable("rmwn", out_type, dims)
            ramp_var = ds.createVariable("ramp", out_type, dims)
            rug_var = ds.createVariable("rug", out_type, dims)
            rvg_var = ds.createVariable("rvg", out_type, dims)
            rphase_var = ds.createVariable("rphase", out_type, dims)
            rfreq_var = ds.createVariable("rfreq", out_type, dims)
            # Keep the historical variable name for compatibility.  Use
            # `rpreiod` as the name when reading the file.
            rpreiod_var = ds.createVariable("rpreiod", out_type, dims)

            rlon_var[:] = self.rlon * rad2deg
            rlat_var[:] = self.rlat * rad2deg
            rzwn_var[:] = self.rzwn
            rmwn_var[:] = self.rmwn
            ramp_var[:] = self.ramp
            rug_var[:] = self.rug
            rvg_var[:] = self.rvg
            rphase_var[:] = self.rphase
            rfreq_var[:] = self.rfreq
            rpreiod_var[:] = 2.0 * np.pi / self.rfreq / 86400.0

            rlon_var.units = "degrees_east"
            rlon_var.long_name = "Ray longitude (continuous, not wrapped)"
            rlat_var.units = "degrees_north"
            rlat_var.long_name = "Ray latitude"
            rzwn_var.units = "1"
            rzwn_var.long_name = "Dimensionless zonal wavenumber k*a"
            rmwn_var.units = "1"
            rmwn_var.long_name = "Dimensionless meridional wavenumber l*a"
            ramp_var.units = "1"
            ramp_var.long_name = "WKB amplitude factor (initial value 1)"
            rug_var.units = "m s-1"
            rug_var.long_name = "Zonal Mercator group velocity a*d(lon)/dt"
            rvg_var.units = "m s-1"
            rvg_var.long_name = (
                "Meridional Mercator group velocity a*d(lat)/dt/cos(lat)"
            )
            rphase_var.units = "rad"
            rphase_var.long_name = "Cumulative wave-phase change along the ray"
            rphase_var.initial_phase = "0 rad for every valid initial root"
            rphase_var.evolution_equation = "dTheta/dt = 2*(K*u_M + L*v_M)/a - 2*omega"
            rfreq_var.units = "rad s-1"
            rfreq_var.long_name = "Angular frequency along the ray"
            rpreiod_var.units = "days"
            rpreiod_var.long_name = (
                "Signed wave period 2*pi/rfreq/86400 "
                "(legacy misspelled variable name)"
            )

        print(f"\nRay-tracing output was written successfully: {wrfile}")

    def clean(self):
        """Release the large ray arrays held by this object."""
        self.bs.clean()
        attrs = [
            "rlon",
            "rlat",
            "rzwn",
            "rmwn",
            "ramp",
            "rug",
            "rvg",
            "rphase",
            "rfreq",
            "source_lon",
            "source_lat",
            "zwn",
        ]
        for attr in attrs:
            if hasattr(self, attr):
                delattr(self, attr)
