"""Reproducible idealised example for RWRT_ns with a time-varying flow.

Run from the repository root::

    python examples/ideal_time_varying.py

The script generates a solid-body zonal flow whose angular speed is modulated
with a 15-day period, runs a 12-day ensemble of Rossby-wave rays, and saves a
two-panel summary figure.  The ray output also contains the cumulative phase
change ``rphase``.  Generated files go to ``examples/output/``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from constants import day, hour, omega, rearth  # noqa: E402
from main_RWRT import RWRT_ns  # noqa: E402


BACKGROUND_FILE = "ideal_time_varying_background.nc"
RESULT_FILE = "ideal_time_varying_rays.nc"
FIGURE_FILE = "ideal_time_varying_rays.png"


def write_background(path: Path) -> None:
    """Write an analytic, time-varying solid-body zonal flow to NetCDF."""
    lon = np.arange(0.0, 360.0, 2.5)
    lat = np.arange(-80.0, 80.0 + 0.0001, 2.5)
    dt = 6.0 * hour
    nt = 181  # 45 days at a six-hour spacing.
    time = np.arange(nt) * dt

    # Relative angular speed: 15% of Earth's rate plus a 20% modulation
    # with a 15-day period.  The flow is purely zonal and v == 0.
    modulation = np.sin(2.0 * np.pi * time / (15.0 * day))
    angular_rate = omega * (0.15 + 0.03 * modulation)
    cos_lat = np.cos(np.deg2rad(lat))[None, :, None]
    u = (rearth * angular_rate)[:, None, None] * cos_lat * np.ones(lon.size)
    v = np.zeros_like(u)

    with Dataset(path, "w") as ds:
        ds.createDimension("time", nt)
        ds.createDimension("lat", lat.size)
        ds.createDimension("lon", lon.size)

        time_var = ds.createVariable("time", "f8", ("time",))
        time_var[:] = time
        time_var.units = "seconds"
        lat_var = ds.createVariable("lat", "f8", ("lat",))
        lat_var[:] = lat
        lat_var.units = "degrees_north"
        lon_var = ds.createVariable("lon", "f8", ("lon",))
        lon_var[:] = lon
        lon_var.units = "degrees_east"

        u_var = ds.createVariable("u", "f4", ("time", "lat", "lon"))
        u_var[:] = u.astype("f4")
        u_var.units = "m s-1"
        u_var.long_name = "Zonal wind"
        v_var = ds.createVariable("v", "f4", ("time", "lat", "lon"))
        v_var[:] = v.astype("f4")
        v_var.units = "m s-1"
        v_var.long_name = "Meridional wind"


def run_case(background: Path, result: Path) -> None:
    """Run the example sources with two initial zonal wavenumbers."""
    RWRT_ns(
        zwn=np.array([2.0, 3.0]),
        lon_list=np.array([0.0]),
        lat_list=np.array([0.0, 10.0, 20.0, 30.0]),
        freq=2.0 * np.pi / (14.0 * day),
        dt=6.0 * hour,
        tstart=6.0 * hour,
        tstart_YYYYmmddHHMM="202601010000",
        tstep=1.0 * hour,
        ttotal=12.0 * day,
        xcyclic=True,
        cal_dtype="float64",
        read_dtype="float32",
        inputuv=str(background),
        wrfile=str(result),
    )


def plot_result(result: Path, figure: Path) -> None:
    """Plot selected ray paths and their evolving angular frequency."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with Dataset(result) as ds:
        rlon = np.asarray(ds["rlon"][:])
        rlat = np.asarray(ds["rlat"][:])
        rzwn = np.asarray(ds["zwn"][:])
        rfreq = np.asarray(ds["rfreq"][:])
        time = np.asarray(ds["time"][:])
        source_lat = np.asarray(ds["source_lat"][:])
        source_lon = np.asarray(ds["source_lon"][:])

    # Select the initial zonal wavenumber k*a = 3.
    iz = int(np.where(np.isclose(rzwn, 3.0))[0][0])
    colors = ["#1f6fb2", "#e07a36", "#2c9c8f", "#8a5ca8"]
    time_day = (time - time[0]) / day

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(8.2, 8.1),
        gridspec_kw={"height_ratios": [1.45, 1.0]},
        constrained_layout=True,
    )

    # (a) Both meridional roots at each source latitude.  The two root
    # signs are drawn solid (northward at the source) and dashed (southward).
    for isrc, (lat0, color) in enumerate(zip(source_lat, colors)):
        for root, linestyle in ((1, "--"), (2, "-")):
            lon = rlon[:, root, isrc, iz]
            lat = rlat[:, root, isrc, iz]
            ax1.plot(lon, lat, color=color, linestyle=linestyle, lw=1.15)
        ax1.scatter(
            source_lon[isrc],
            lat0,
            s=26,
            color=color,
            edgecolor="white",
            linewidth=0.6,
            zorder=5,
        )
    ax1.set_xlim(0.0, 960.0)
    ax1.set_ylim(-75.0, 75.0)
    ax1.set_xticks(np.arange(0.0, 961.0, 180.0))
    ax1.set_yticks(np.arange(-60.0, 61.0, 30.0))
    ax1.set_xlabel("Longitude (degrees; continuous, not wrapped)")
    ax1.set_ylabel("Latitude (degrees)")
    ax1.set_title("(a) Ray paths for initial k a = 3", loc="left", fontsize=11)
    ax1.grid(alpha=0.22, lw=0.6)
    ax1.text(
        0.99,
        0.04,
        "solid: l a > 0 at source; dashed: l a < 0",
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.0,
        color="#555555",
    )

    # (b) Frequency evolution for the northward root (root slot 2).  Frequency
    # is no longer constant because the basic state changes in time and the
    # rays also sample latitude-dependent absolute vorticity gradients.
    initial_frequency = 2.0 * np.pi / (14.0 * day)
    for isrc, (lat0, color) in enumerate(zip(source_lat, colors)):
        ax2.plot(
            time_day,
            rfreq[:, 2, isrc, iz] * 1.0e6,
            color=color,
            lw=1.35,
            label=f"{lat0:.0f}N",
        )
    ax2.axhline(
        initial_frequency * 1.0e6,
        color="#666666",
        lw=0.9,
        ls=":",
        label="initial frequency",
    )
    ax2.set_xlim(0.0, float(time_day[-1]))
    ax2.set_xlabel("Days since integration start")
    ax2.set_ylabel("Angular frequency (10$^{-6}$ rad s$^{-1}$)")
    ax2.set_title(
        "(b) Frequency along the northward rays, initial k a = 3",
        loc="left",
        fontsize=11,
    )
    ax2.grid(alpha=0.22, lw=0.6)
    ax2.legend(
        title="Source latitude",
        ncol=5,
        loc="lower left",
        frameon=False,
        fontsize=8.5,
        title_fontsize=8.5,
    )

    fig.savefig(figure, dpi=220, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "examples" / "output",
        help="Directory for the generated background, result, and figure.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip the matplotlib summary figure.",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    background = args.output_dir / BACKGROUND_FILE
    result = args.output_dir / RESULT_FILE

    write_background(background)
    run_case(background, result)
    if not args.no_plot:
        plot_result(result, args.output_dir / FIGURE_FILE)
        print(f"Figure written to {args.output_dir / FIGURE_FILE}")


if __name__ == "__main__":
    main()
