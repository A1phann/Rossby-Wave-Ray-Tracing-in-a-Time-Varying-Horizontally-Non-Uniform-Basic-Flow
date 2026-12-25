"""Physical, numerical, and time constants used throughout RWRT_ns."""

import numpy as np

# Mathematical and physical constants.
pi = np.pi
deg2rad = pi / 180.0
rad2deg = 1.0 / deg2rad
rearth = 6.3712e6  # Earth radius [m].
omega = 7.2921e-5  # Earth's rotation rate [s-1].

# Numerical helpers.
one = 1.0
zero = 0.0

# Time conversions [s].
hour = 3600.0
day = 24.0 * hour

# Floating-point tolerance and the missing-value marker.
delt = 1.0e-8
undef = np.nan
