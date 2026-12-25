# RWRT_ns

**Rossby-wave ray tracing in a time-varying, horizontally non-uniform barotropic flow**

RWRT_ns integrates the ray equations of barotropic Rossby waves when the background
wind `(u, v)` is a function of longitude, latitude, **and time**. Starting from
prescribed source locations and initial zonal wavenumbers, it propagates the
longitude, latitude, local wavenumbers, WKB amplitude factor, group velocity, and
angular frequency of each wave ray.

> **中文简介**　本程序在随时间变化的水平非均匀正压背景流中追踪 Rossby 波射线。
> 除射线路径和波数外，它还积分频率演化与 WKB 振幅因子。完整的原理、输入输出格式和
> 使用示例见[中文程序说明书（PDF）](docs/RWRT_ns_Program_Manual_ZH.pdf)或
> [中文 Word 版](docs/RWRT_ns_Program_Manual_ZH.docx)。

![Ray paths and evolving frequency for the idealised time-varying example](docs/figures/ideal_time_varying_rays.png)

*Twelve-day ray integration for a periodically modulated solid-body zonal flow.
Panel (a) shows ray paths (continuous longitude, not wrapped); panel (b) shows
that frequency is no longer constant along a ray in a time-dependent basic state.
The example is fully reproducible with [`examples/ideal_time_varying.py`](examples/ideal_time_varying.py).*

---

## Documentation

| Document | PDF | Word |
| --- | --- | --- |
| Program manual (English) | [PDF](docs/RWRT_ns_Program_Manual_EN.pdf) | [DOCX](docs/RWRT_ns_Program_Manual_EN.docx) |
| 程序说明书（中文） | [PDF](docs/RWRT_ns_Program_Manual_ZH.pdf) | [DOCX](docs/RWRT_ns_Program_Manual_ZH.docx) |

Both manuals contain the theory, data format, parameter and output reference,
numerical implementation notes, the worked example, and references.

## Requirements

- Python 3.10 or newer (tested with Python 3.12.9)
- `numpy`, `scipy`, `netCDF4`, and `numba`
- `matplotlib` only for the supplied example figure

The version used for the checks reported here was NumPy 2.3.1, SciPy 1.15.2,
netCDF4 1.7.2, and Numba 0.64.0. The calculation arrays are compiled for
`float64`; `cal_dtype='float64'` is the only supported choice.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS:        source .venv/bin/activate
pip install -r requirements.txt
# Only needed to run the plotting part of the example:
pip install -r requirements-example.txt
```

Numba compiles the kernels on first use, so the first run also spends a few
seconds to tens of seconds on compilation.

## Quick start

### Reproducible idealised example

Run from the repository root:

```bash
python examples/ideal_time_varying.py
```

This writes a synthetic background field, runs 16 rays for 12 days, and creates
a two-panel figure in `examples/output/`. The background is a solid-body zonal
flow whose angular speed varies periodically with a 15-day period. The example
is regenerated entirely by the script; no external data are needed.

### Your own background field

Edit the `parameters` dictionary at the bottom of [`main_RWRT.py`](main_RWRT.py)
and run:

```bash
python main_RWRT.py
```

The default paths point to `data/velocity_field.nc` and `data/wr_n.nc` beside
the script. Alternatively, import and call `RWRT_ns` directly:

```python
import numpy as np
from constants import day, hour
from main_RWRT import RWRT_ns

wr = RWRT_ns(
    zwn=np.array([3.0, 4.0]),
    lon_list=np.arange(0.0, 2.5 + 1e-4, 2.5),
    lat_list=np.arange(0.0, 40.0 + 1e-4, 10.0),
    freq=2.0 * np.pi / (14.0 * day),
    dt=6.0 * hour,
    tstart=6.0 * hour,
    tstart_YYYYmmddHHMM="202603300300",
    tstep=1.0 * hour,
    ttotal=12.0 * day,
    xcyclic=True,
    read_dtype="float32",
    cal_dtype="float64",
    inputuv="data/velocity_field.nc",
    wrfile="data/wr_n.nc",
)
```

The returned `WR` object also gives access to the in-memory arrays (`rlon`,
`rlat`, `rfreq`, ...) before or after it goes out of scope.

## Input data

The input is one NetCDF file (the path is `inputuv`) with zonal and meridional
wind on a regular longitude-latitude grid and a time dimension:

| Role | Accepted variable names | Shape |
| --- | --- | --- |
| Zonal wind | `u`, `uwnd`, `u-wind`, `U` | `(time, lat, lon)` |
| Meridional wind | `v`, `vwnd`, `v-wind`, `V` | `(time, lat, lon)` |
| Longitude (optional) | `lon`, `longitude`, `Lon`, `Longitude` | `(lon,)` |
| Latitude (optional) | `lat`, `latitude`, `Lat`, `Latitude` | `(lat,)` |

Wind is read in m/s. Coordinates are in degrees and may be increasing or
decreasing. They are converted to radians and sorted to increasing order,
together with the corresponding data axes. Missing coordinate variables are
replaced by a regular global grid.

Important conventions:

- **Uniform grid only.** The interpolation uses regular spacing; Gaussian or
  curvilinear grids must be regridded first. Non-monotonic or non-uniform
  coordinates raise an error.
- **Time comes from `dt`, not from the file.** The program builds
  `t = arange(nt) * dt` from the wind's time dimension. Any `time` variable in
  the input file is ignored; `dt` must equal the actual record spacing.
- **Longitude periodicity.** With `xcyclic=True`, longitude must cover one full
  circle uniformly: `nlon * delta_lon = 360°`. A duplicated 360° endpoint is
  removed with a warning. For a regional grid use `xcyclic=False`; a ray that
  leaves the longitude range then terminates.
- **Time coverage.** The half-open stencil used for the time derivative needs
  `tstart >= dt`, and the last RK4 stage needs
  `tstart + ttotal <= (nt - 1) * dt`. The program raises `ValueError` otherwise.
- **Source latitudes** must satisfy `|lat_list| <= 89°`. Source longitudes are
  wrapped to `[0, 360)`. Poles are masked internally (`|cos(lat)| <= 0.0175`).
- `ttotal / tstep` should be an integer. The stored number of time levels is
  `nt_out = int(ttotal / tstep) + 1`.

## Parameters

| Parameter | Unit | Meaning |
| --- | --- | --- |
| `zwn` | 1 | Initial dimensionless zonal wavenumbers `k a`, where `a` is the Earth radius |
| `lon_list` | degree | Source longitudes |
| `lat_list` | degree | Source latitudes |
| `freq` | rad/s | Initial angular frequency, `2*pi/T` |
| `dt` | s | Spacing of background records; must match the data |
| `tstart` | s | Integration start time from the first background record |
| `tstart_YYYYmmddHHMM` | text | Start-time label written to output metadata only |
| `tstep` | s | Fixed RK4 integration step |
| `ttotal` | s | Total requested integration duration |
| `xcyclic` | bool | Periodic (`True`) or regional (`False`) longitude |
| `read_dtype` | text | Storage dtype used when reading `u` and `v` (`float32` recommended) |
| `cal_dtype` | text | Calculation precision; only `float64` is supported |
| `inputuv` | path | Input background NetCDF file |
| `wrfile` | path | Output ray NetCDF file |

`RWRT_ns` returns the populated `WR` object. The lower-level `WR` class also has
a `cut_off` argument (default 0.1 rad per 3600 s, scaled linearly with `tstep`)
that sets the single-step great-circle displacement guard.

## Output

The output is NetCDF4. Ray diagnostics have dimensions

```text
(time, root, source, zwn)
```

`root` has length 3 (up to three real meridional-wavenumber roots per source and
initial zonal wavenumber). `source` runs with latitude as the outer loop and
longitude as the inner loop; the ordering is also recorded by `source_index`,
`source_lon`, and `source_lat`. `zwn` is the initial zonal-wavenumber axis.

| Variable | Shape | Units | Description |
| --- | --- | --- | --- |
| `rlon`, `rlat` | 4-D | degrees | Ray longitude and latitude |
| `rzwn`, `rmwn` | 4-D | 1 | Local dimensionless wavenumbers `k a`, `l a` |
| `ramp` | 4-D | 1 | WKB amplitude factor, initially 1 |
| `rug`, `rvg` | 4-D | m/s | Mercator group-velocity components (`dx/dt`, `dy/dt`) |
| `rfreq` | 4-D | rad/s | Angular frequency along the ray |
| `rpreiod` | 4-D | days | Signed period `2*pi/rfreq/86400` |
| `tstart`, `tstep` | scalar | s | Integration start and step |
| `zwn` | `(zwn,)` | 1 | Initial zonal wavenumbers |
| `source_index` | `(source,)` | 1 | Source index |
| `source_lon`, `source_lat` | `(source,)` | degrees | Source positions |
| `time_index` | `(time,)` | 1 | Stored time-level index |
| `time` | `(time,)` | s | `tstart + time_index * tstep` |

Notes for users:

- **`rlon` is continuous and is not wrapped.** It can exceed 360° (the example
  reaches about 920°). Use it as an unwrapped coordinate or wrap it explicitly
  when plotting on a map.
- **`rug` and `rvg` are Mercator-plane group velocities**, not the ordinary
  eastward/northward ground-velocity components on the sphere. They equal
  `a*d(lambda)/dt` and `a*d(phi)/dt/cos(phi)`, respectively.
- **`ramp` is a WKB amplitude factor**, not wave energy or variance.
- **`rpreiod` keeps the historical misspelling.** It is the signed period; it
  can be negative or singular where `rfreq` changes sign or vanishes.
- **NaN means unavailable.** An unused root slot, a missing real root, or a ray
  that has terminated is NaN. Reasons for termination include leaving the
  latitude/sphere or a regional longitude domain, falling outside the time
  coverage, `|l a| >= 100`, or exceeding the great-circle step guard. Once a ray
  is terminated, all later time levels remain NaN.

A minimal reader:

```python
import numpy as np
from netCDF4 import Dataset

with Dataset("data/wr_n.nc") as ds:
    lon = ds["rlon"][:]       # continuous degrees; may exceed 360
    lat = ds["rlat"][:]
    freq = ds["rfreq"][:]     # rad/s
    period = ds["rpreiod"][:] # days
    source_lon = ds["source_lon"][:]
```

Plotting all finite rays works directly with the continuous longitude. If a map
needs `[0, 360)`, wrap the coordinate first and split the line at the jumps.

## Numerical notes and corrections in this version

The governing equations, notation, and derivation are given in the manuals. In
brief, the code uses the Mercator-frame Rossby dispersion relation, the ray
equations obtained from it, and a WKB amplitude equation. The three-dimensional
background is interpolated trilinearly; first and second derivatives are
centered finite differences. The ray state is advanced with classical RK4.

This repository version includes the following corrections to the earlier local
implementation. Results for a time-varying basic state can therefore differ
from runs made before these changes.

- **RK4 stage times.** The stages are evaluated at `t`, `t + dt/2`, `t + dt/2`,
  and `t + dt`; previously all four used `t`. The group velocity stored at the
  new level is also evaluated at the new time.
- **Frequency equation.** The explicit time-derivative term now follows the
  dispersion relation: `d(omega)/dt` contains
  `(q_xt * l - q_yt * k) / K^2`. The previous term had the two vorticity
  contributions interchanged.
- **State integrity.** RK4 and the interpolation helpers no longer overwrite the
  stage state through in-place wavenumber or latitude masking.
- **Periodic longitude.** Interpolation and finite differences now wrap over
  the full 360° period, including near the 0°/360° seam. A non-periodic point
  outside the longitude range returns NaN instead of silently using the edge.
- **Time coverage.** `check_time_broad` now checks the last available record
  `(nt - 1) * dt`, which is the time actually needed by the final RK4 stage.
- **Output metadata.** `source_lon`, `source_lat`, and `time` were added, and
  variable long names and units were clarified. The historical variable name
  `rpreiod` was retained for compatibility.
- **Code hygiene.** Comments and docstrings are in English; imports, formatting,
  error messages, and public docstrings were cleaned up. `cal_dtype` is now
  validated when a `WR` object is created.

For the supplied solid-body example, the frequency from the corrected run agrees
with the analytic dispersion relation to a maximum absolute difference of about
`3.5e-8 rad/s` over 12 days, and the stored group velocities agree with the
analytic values to within `0.084 m/s`. These checks use the fully reproducible
example script and are independent of the regression comparison with the old
code.

## Known limitations

- The model is barotropic, non-divergent, and linearised about a prescribed
  horizontal basic flow. It does not include diabatic heating, topography,
  baroclinic conversion, wave breaking, or wave-mean-flow feedback.
- WKB assumes a background that varies slowly compared with the wave. Near
  turning points, critical layers, or rapidly varying backgrounds the ray
  approximation loses accuracy.
- The background must be supplied on a regular latitude-longitude grid with
  uniform time spacing. The file's time coordinate is not inspected.
- The amplitude factor follows the model's WKB amplitude equation with an
  initial value of one. It is not normalised wave energy and should not be
  interpreted as a forecast of absolute perturbation amplitude.
- Output is diagnostic data; no verification plots other than the example are
  included.

## Repository layout

```text
main_RWRT.py             Entry point and example parameter dictionary
wr.py                    Ray state, RK4 integration, diagnostics, NetCDF output
bs.py                    Background reading, absolute vorticity, derivative fields, wavenumber roots
interpolation.py         Trilinear interpolation and finite-difference derivatives
constants.py             Physical, numerical, and time constants
examples/                Reproducible idealised time-varying example
docs/                    English and Chinese program manuals (PDF and DOCX) and figure
requirements.txt         Core dependencies
requirements-example.txt Core dependencies plus matplotlib
```

## References

The formulation builds on the Rossby-wave ray-tracing literature for
horizontally non-uniform basic flows:

- Li, Y. J., and J. P. Li, 2012: Propagation of planetary waves in the horizontal non-uniform basic flow. *Chin. J. Geophys.*, **55**, 361–371 (in Chinese).
- Li, Y. J., J. P. Li, F.-F. Jin, and S. Zhao, 2015: Interhemispheric propagation of stationary Rossby waves in a horizontally nonuniform background flow. *J. Atmos. Sci.*, **72**, 3233–3256. https://doi.org/10.1175/JAS-D-14-0239.1
- Li, Y. J., J. Feng, J. P. Li, and A. Hu, 2019: Equatorial windows and barriers for stationary Rossby wave propagation. *J. Clim.*, **32**, 6117–6135. https://doi.org/10.1175/JCLI-D-18-0722.1
- Zhao, S., J. P. Li, and Y. J. Li, 2015: Dynamics of an interhemispheric teleconnection across the critical latitude through a southerly duct during boreal winter. *J. Clim.*, **28**, 7437–7456. https://doi.org/10.1175/JCLI-D-14-00425.1
- Zhao, S., J. P. Li, Y. J. Li, F.-F. Jin, and J. Zheng, 2019: Interhemispheric influence of Indo-Pacific convection oscillation on southern hemisphere rainfall through southward propagation of Rossby waves. *Clim. Dyn.*, **52**, 3203–3221. https://doi.org/10.1007/s00382-018-4324-y
- Yang, Y. N., and J. P. Li, 2025: Novel monsoon indices based on vector projection and directed angle for measuring the East Asian summer monsoon. *Clim. Dyn.*, **63**, 210. https://doi.org/10.1007/s00382-025-07696-7
- Hoskins, B. J., and D. J. Karoly, 1981: The steady linear response of a spherical atmosphere to thermal and orographic forcing. *J. Atmos. Sci.*, **38**, 1179–1196.
- Hoskins, B. J., and T. Ambrizzi, 1993: Rossby wave propagation on a realistic longitudinally varying flow. *J. Atmos. Sci.*, **50**, 1661–1671.
- Karoly, D. J., 1983: Rossby wave propagation in a barotropic atmosphere. *Dyn. Atmos. Oceans*, **7**, 111–125. https://doi.org/10.1016/0377-0265(83)90013-1
- Yang, G. Y., and B. J. Hoskins, 1996: Propagation of Rossby waves of nonzero frequency. *J. Atmos. Sci.*, **53**, 2365–2378.

## Acknowledgements

The formulation and implementation build on the Li–Yang Rossby-wave ray
tracing and wave-ray-flux work. The program authors credited in the output
metadata are Yifan Liu, Jianping Li, and Yinan Yang. Please retain appropriate
attribution when reusing or adapting this code.
