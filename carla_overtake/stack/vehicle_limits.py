"""Conservative operating envelope for CARLA 0.9.16 Lincoln MKZ 2020.

See lincoln_physics.json and lincoln_response.json for actual measurements.
These limits include engineering margins; 25 m/s is an operating ceiling,
not a measured top speed. Tire/cornering performance is not yet identified.
"""
import numpy as np
MAX_PREDICTED_SPEED = 25.0
MAX_ACCELERATION = 2.5
MIN_ACCELERATION = -5.0
MAX_LATERAL_ACCELERATION = 5.0
WHEELBASE = 2.8605

def acceleration_limit(speed):
    """Net acceleration budget; conservative relative to straight-line probes."""
    return np.interp(np.abs(speed), [0., 10., 15., 20., 25.], [2.5, 2.5, 2., 1.5, 1.5])
