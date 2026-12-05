"""Low-cost, camera-scaled Sun visuals separate from the scene's light source."""
from datetime import datetime, timezone

import numpy as np
import pyvista as pv

from globe import R_MOON

SUN_DIRECTION = np.array([0.70, -0.40, 0.80], dtype=float)
SUN_DIRECTION /= np.linalg.norm(SUN_DIRECTION)

SUN_ANGULAR_RADIUS = np.radians(0.265)
CORONA_ANGULAR_RADIUS = np.radians(8.0)
AU_KM = 149_597_870.7


def normalize_sun_direction(direction):
    vector = np.asarray(direction, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError('Sun direction must contain three finite coordinates')
    length = float(np.linalg.norm(vector))
    if length <= 0.0:
        raise ValueError('Sun direction must not be a zero vector')
    return vector / length


def sun_direction_at(moment):
    """Approximate the Sun direction in the Moon's mean body-fixed frame."""
    if not isinstance(moment, datetime):
        raise TypeError('moment must be a datetime')
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    days = moment.astimezone(timezone.utc).timestamp() / 86400.0 + 2440587.5 - 2451545.0
    radians = np.radians
    sin = np.sin
    cos = np.cos

    solar_anomaly = radians(357.52911 + 0.98560028 * days)
    solar_longitude = radians(
        280.46646 + 0.98564736 * days
        + 1.914602 * sin(solar_anomaly)
        + 0.019993 * sin(2.0 * solar_anomaly)
        + 0.000289 * sin(3.0 * solar_anomaly)
    )
    moon_anomaly = radians(134.9633964 + 13.06499295 * days)
    elongation = radians(297.8501921 + 12.19074912 * days)
    latitude_argument = radians(93.2720950 + 13.22935024 * days)
    moon_longitude = radians(218.3164477 + 13.17639648 * days)
    moon_longitude += radians(
        6.289 * sin(moon_anomaly)
        + 1.274 * sin(2.0 * elongation - moon_anomaly)
        + 0.658 * sin(2.0 * elongation)
        + 0.214 * sin(2.0 * moon_anomaly)
        - 0.186 * sin(solar_anomaly)
    )
    moon_latitude = radians(
        5.128 * sin(latitude_argument)
        + 0.280 * sin(moon_anomaly + latitude_argument)
        + 0.277 * sin(moon_anomaly - latitude_argument)
        + 0.173 * sin(2.0 * elongation - latitude_argument)
        + 0.055 * sin(2.0 * elongation + latitude_argument - moon_anomaly)
        + 0.046 * sin(2.0 * elongation - latitude_argument - moon_anomaly)
        + 0.033 * sin(2.0 * elongation + latitude_argument)
        + 0.017 * sin(2.0 * moon_anomaly + latitude_argument)
    )
    moon_distance = (
        385000.56 - 20905.0 * cos(moon_anomaly)
        - 3699.0 * cos(2.0 * elongation - moon_anomaly)
        - 2956.0 * cos(2.0 * elongation)
        - 570.0 * cos(2.0 * moon_anomaly)
    )

    sun_position = AU_KM * np.array([
        cos(solar_longitude), sin(solar_longitude), 0.0,
    ])
    moon_position = moon_distance * np.array([
        cos(moon_latitude) * cos(moon_longitude),
        cos(moon_latitude) * sin(moon_longitude),
        sin(moon_latitude),
    ])
    sun_from_moon = sun_position - moon_position

    # The mean lunar x-axis points toward Earth; y follows the Moon's orbit.
    body_x = -moon_position / np.linalg.norm(moon_position)
    body_y = np.cross((0.0, 0.0, 1.0), body_x)
    body_y /= np.linalg.norm(body_y)
    body_z = np.cross(body_x, body_y)
    return normalize_sun_direction((
        np.dot(sun_from_moon, body_x),
        np.dot(sun_from_moon, body_y),
        np.dot(sun_from_moon, body_z),
    ))


def _surface_texture():
    height, width = 256, 512
    u = np.linspace(0.0, 2.0 * np.pi, width, endpoint=False)[None, :]
    v = np.linspace(-np.pi / 2.0, np.pi / 2.0, height)[:, None]
    granulation = (
        0.55 * np.sin(19.0 * u + 2.7 * np.sin(5.0 * v))
        + 0.30 * np.sin(31.0 * v - 7.0 * u)
        + 0.15 * np.cos(43.0 * u + 11.0 * v)
    )
    warm = np.clip(0.20 + 0.08 * granulation, 0.08, 0.34)
    pale = np.array([255.0, 253.0, 231.0])
    gold = np.array([255.0, 184.0, 82.0])
    rgb = pale + warm[..., None] * (gold - pale)
    rgb *= (1.0 + 0.025 * granulation[..., None])
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _corona_texture():
    size = 256
    axis = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    x, y = np.meshgrid(axis, axis)
    radius = np.sqrt(x * x + y * y)
    angle = np.arctan2(y, x)
    irregularity = 1.0 + 0.025 * np.sin(9.0 * angle) + 0.018 * np.sin(17.0 * angle + 1.1)
    r = radius / irregularity

    broad = 0.075 * np.exp(-3.1 * r)
    inner = 0.20 * np.exp(-np.maximum(r - 0.035, 0.0) * 15.0)
    rays = np.maximum(0.0, np.sin(13.0 * angle + 1.4 * np.sin(4.0 * angle))) ** 8
    streamers = 0.16 * rays * np.exp(-2.2 * r)
    alpha = np.clip(broad + inner + streamers, 0.0, 0.38)
    alpha[radius < 0.034] = 0.0
    alpha[radius > 1.0] = 0.0

    gold = np.clip(radius[..., None], 0.0, 1.0)
    near = np.array([255.0, 247.0, 211.0])
    far = np.array([255.0, 166.0, 66.0])
    rgb = near + gold * (far - near)
    rgba = np.empty((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    rgba[..., 3] = np.round(alpha * 255.0).astype(np.uint8)
    return rgba


class SunVisual:
    """A textured solar sphere and a soft, camera-facing corona billboard."""

    def __init__(self, plotter, position, name='sun', visual_distance=R_MOON * 20.0,
                 occluder_radius=None):
        self.camera = plotter.camera
        self.position = np.asarray(position, dtype=float)
        self.visual_distance = float(visual_distance)
        self.occluder_radius = occluder_radius
        self.surface = pv.Sphere(
            radius=1.0, theta_resolution=64, phi_resolution=32,
            texture_coordinates=True,
        )
        self.surface_actor = plotter.add_mesh(
            self.surface, texture=pv.Texture(_surface_texture()),
            lighting=True, ambient=1.0, diffuse=0.0, specular=0.0,
            smooth_shading=True, show_scalar_bar=False, pickable=False,
            name=f'{name}_surface', reset_camera=False,
        )

        self.corona_mesh = pv.Plane(
            center=(0.0, 0.0, 0.0), direction=(0.0, 0.0, 1.0),
            i_size=2.0, j_size=2.0, i_resolution=1, j_resolution=1,
        )
        self.corona_actor = plotter.add_mesh(
            self.corona_mesh, texture=pv.Texture(_corona_texture()),
            lighting=True, ambient=1.0, diffuse=0.0, specular=0.0,
            show_scalar_bar=False, pickable=False,
            name=f'{name}_corona', reset_camera=False,
        )
        self._observer = self.camera.AddObserver('ModifiedEvent', self._update)
        self._update()

    def set_position(self, position):
        self.position = np.asarray(position, dtype=float)
        self._update()

    def _update(self, *_):
        camera_position = np.asarray(self.camera.GetPosition(), dtype=float)
        to_sun = self.position - camera_position
        source_distance = float(np.linalg.norm(to_sun))
        if not np.isfinite(source_distance) or source_distance <= 0.0:
            return
        direction = to_sun / source_distance
        distance = min(self.visual_distance, source_distance)

        if self.occluder_radius is not None:
            along = -float(np.dot(camera_position, direction))
            closest = camera_position + direction * along
            impact = float(np.linalg.norm(closest))
            if along > 0.0 and impact < self.occluder_radius:
                moon_exit = along + np.sqrt(self.occluder_radius ** 2 - impact ** 2)
                distance = min(source_distance, max(distance, moon_exit + 0.05 * self.occluder_radius))

        visual_position = camera_position + direction * distance
        self.surface_actor.SetPosition(*visual_position)
        self.surface_actor.SetScale(distance * np.tan(SUN_ANGULAR_RADIUS))

        forward = np.asarray(self.camera.GetFocalPoint(), dtype=float) - camera_position
        forward_length = float(np.linalg.norm(forward))
        if forward_length <= 0.0:
            return
        forward /= forward_length
        view_up = np.asarray(self.camera.GetViewUp(), dtype=float)
        right = np.cross(forward, view_up)
        right_length = float(np.linalg.norm(right))
        if right_length <= 1e-12:
            return
        right /= right_length
        up = np.cross(right, forward)

        half_size = distance * np.tan(CORONA_ANGULAR_RADIUS)
        center = visual_position - forward * (1.2 * distance * np.tan(SUN_ANGULAR_RADIUS))
        self.corona_mesh.points = np.asarray([
            center - right * half_size - up * half_size,
            center + right * half_size - up * half_size,
            center - right * half_size + up * half_size,
            center + right * half_size + up * half_size,
        ])


def add_sun(plotter, position, name='sun', visual_distance=R_MOON * 20.0,
            occluder_radius=None):
    """Add the visual Sun; does not create or modify any physical light."""
    return SunVisual(plotter, position, name, visual_distance, occluder_radius)
