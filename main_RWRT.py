"""Command-line entry point for RWRT_ns.

Edit the ``parameters`` dictionary at the bottom of this file and run::

    python main_RWRT.py

The helper :func:`RWRT_ns` can also be imported and called directly.
"""


def RWRT_ns(
    zwn,
    lon_list,
    lat_list,
    freq,
    dt,
    tstart,
    tstart_YYYYmmddHHMM,
    tstep,
    ttotal,
    xcyclic,
    read_dtype,
    cal_dtype,
    inputuv,
    wrfile,
):
    """Run the complete Rossby-wave ray-tracing workflow.

    Parameters are documented in the program manual and in ``README.md``.
    The integration starts at ``tstart`` seconds after the first background
    record, uses a fixed RK4 step ``tstep``, and covers ``ttotal`` seconds.
    The result is written to ``wrfile`` and the populated :class:`wr.WR`
    object is returned for optional inspection in an interactive session.
    """
    from wr import WR

    print("Initializing the RWRT WR class ...")
    wr1 = WR(
        zwn,
        lon_list,
        lat_list,
        dt,
        tstep,
        ttotal,
        freq,
        tstart=tstart,
        tstart_YYYYmmddHHMM=tstart_YYYYmmddHHMM,
        read_dtype=read_dtype,
        cal_dtype=cal_dtype,
        inputfile=inputuv,
    )
    wr1.check_time_broad()

    print(f"Reading data from: {inputuv} ...")
    wr1.bs.loadbs_ncfile(inputuv)
    wr1.bs.ready(xcyclic=xcyclic)

    wr1.set_source_array(lon_list, lat_list)
    wr1.ray_info()
    wr1.ray_run()
    wr1.output(wrfile)
    return wr1


if __name__ == "__main__":
    import time
    from pathlib import Path

    import numpy as np

    from constants import day, hour

    start = time.perf_counter()
    base_dir = Path(__file__).resolve().parent

    parameters = {
        # Initial dimensionless zonal wavenumbers k*a.
        "zwn": np.array([3.0, 4.0]),
        # Source longitudes and latitudes in degrees.
        "lon_list": np.arange(0.0, 2.5 + 0.0001, 2.5),
        "lat_list": np.arange(0.0, 40.0 + 0.0001, 10.0),
        # Angular frequency in rad/s: period = 14 days.
        "freq": 2.0 * np.pi / (14.0 * day),
        # Time spacing of the background records in seconds.
        "dt": 86400,
        # Integration start time in seconds from the first background record.
        "tstart": 86400,
        # Human-readable start label (Beijing time); stored as metadata only.
        "tstart_YYYYmmddHHMM": "202603300300",
        # Integration time step and total duration in seconds.
        "tstep": 1.0 * hour,
        "ttotal": 30.0 * day,
        "xcyclic": True,
        # Calculation arrays are currently compiled for float64 only.
        "cal_dtype": "float64",
        "read_dtype": "float32",
        # Background field and output path relative to this script.
        "inputuv": str(base_dir / "data" / "velocity_field.nc"),
        "wrfile": str(base_dir / "data" / "wr_n.nc"),
    }
    RWRT_ns(**parameters)

    end = time.perf_counter()
    print(f"Running time: {end - start:.3f} s")
