"""Solar terrain lighting and hardware shadow-map configuration."""
import numpy as np
import pyvista as pv


SHADOW_MAP_RESOLUTION = 2048


def setup_solar_lighting(plotter, direction, shadow_resolution=SHADOW_MAP_RESOLUTION,
                         intensity=1.0):
    """Add a directional Sun light and enable VTK's hardware shadow mapping."""
    sun = np.array(direction, dtype=float, copy=True)
    if sun.shape != (3,) or not np.isfinite(sun).all():
        raise ValueError('Sun direction must contain three finite coordinates')
    length = float(np.linalg.norm(sun))
    if length <= 0.0:
        raise ValueError('Sun direction must not be a zero vector')
    if (isinstance(shadow_resolution, bool) or
            not isinstance(shadow_resolution, int) or shadow_resolution <= 0):
        raise ValueError('Shadow map resolution must be a positive integer')
    if not np.isfinite(intensity) or intensity < 0.0:
        raise ValueError('Solar light intensity must be finite and non-negative')
    sun /= length

    plotter.add_light(pv.Light(
        position=tuple(sun),
        focal_point=(0.0, 0.0, 0.0),
        light_type='scene light',
        positional=False,
        intensity=float(intensity),
    ))
    shadow_pass = plotter.renderer._render_passes.enable_shadow_pass()
    if shadow_pass is None:
        raise RuntimeError('VTK shadow pass was already enabled before lunar lighting setup')
    shadow_pass.GetShadowMapBakerPass().SetResolution(shadow_resolution)
