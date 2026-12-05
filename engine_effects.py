"""GPU-backed 3D exhaust clouds and pooled particles for the SpaceShip view."""
from dataclasses import dataclass

import numpy as np
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkImageData, vtkPolyData
from vtkmodules.vtkCommonDataModel import vtkPiecewiseFunction
from vtkmodules.vtkCommonMath import vtkMatrix4x4
from vtkmodules.vtkFiltersSources import vtkSphereSource
from vtkmodules.vtkRenderingCore import (
    vtkActor, vtkColorTransferFunction, vtkGlyph3DMapper, vtkVolume,
    vtkVolumeProperty,
)
from vtkmodules.vtkRenderingVolumeOpenGL2 import vtkOpenGLGPUVolumeRayCastMapper


@dataclass(frozen=True)
class PlumeLayer:
    alpha: float
    near_color: tuple
    far_color: tuple


@dataclass(frozen=True)
class EngineProfile:
    length: float
    radius: float
    nozzle_radius: float
    emission_rate: float
    lifetime: float
    exhaust_speed: float
    particle_radius: float
    particle_alpha: float
    particle_near: tuple
    particle_far: tuple
    turbulence: float
    spool_up: float
    spool_down: float
    layers: tuple


SHUTTLE_MAIN = EngineProfile(
    length=0.034,
    radius=0.0044,
    nozzle_radius=0.00055,
    emission_rate=55.0,
    lifetime=0.34,
    exhaust_speed=0.105,
    particle_radius=0.00013,
    particle_alpha=145,
    particle_near=(166, 239, 255),
    particle_far=(64, 139, 255),
    turbulence=0.00045,
    spool_up=0.11,
    spool_down=0.18,
    layers=(
        PlumeLayer(82, (24, 98, 255), (20, 52, 180)),
        PlumeLayer(174, (30, 158, 255), (18, 92, 218)),
        PlumeLayer(250, (210, 248, 255), (74, 176, 255)),
    ),
)

RCS_HYPERGOLIC = EngineProfile(
    length=0.0075,
    radius=0.00115,
    nozzle_radius=0.00016,
    emission_rate=24.0,
    lifetime=0.22,
    exhaust_speed=0.045,
    particle_radius=0.00007,
    particle_alpha=145,
    particle_near=(255, 229, 164),
    particle_far=(255, 124, 58),
    turbulence=0.00012,
    spool_up=0.035,
    spool_down=0.09,
    layers=(
        PlumeLayer(76, (246, 93, 47), (154, 58, 68)),
        PlumeLayer(158, (255, 156, 63), (238, 100, 57)),
        PlumeLayer(250, (255, 232, 175), (255, 162, 77)),
    ),
)

_RCS_NOZZLES = (
    ('reverse', (762.0, -12.5, -62.0), (1.0, 0.0, 0.0)),
    ('reverse', (762.0, 12.5, -62.0), (1.0, 0.0, 0.0)),
    ('left', (650.0, -62.9, -94.2), (0.0, -1.0, 0.0)),
    ('left', (-613.0, -110.0, -109.8), (0.0, -1.0, 0.0)),
    ('right', (650.0, 63.0, -94.2), (0.0, 1.0, 0.0)),
    ('right', (-613.0, 110.0, -109.8), (0.0, 1.0, 0.0)),
    ('up', (600.1, -53.5, -111.8), (0.0, 0.0, -1.0)),
    ('up', (-545.7, 80.0, -121.7), (0.0, 0.0, -1.0)),
    ('down', (650.0, -35.5, 6.2), (0.0, 0.0, 1.0)),
    ('down', (-507.0, -87.4, 139.9), (0.0, 0.0, 1.0)),
)


@dataclass
class _Emitter:
    name: str
    action: str
    nozzle: tuple
    direction: np.ndarray
    basis_u: np.ndarray
    basis_v: np.ndarray
    profile: EngineProfile
    particle_capacity: int
    power: float = 0.0
    plume_visible: bool = False
    accumulator: float = 0.0
    particle_start: int = 0
    particle_cursor: int = 0
    plume: object = None


def _vtk_array(values, name, components=1):
    array = numpy_to_vtk(values, deep=0)
    array.SetName(name)
    array.SetNumberOfComponents(components)
    return array


def _packed_cells(rows):
    records = np.asarray(rows, dtype=np.int64)
    sizes = records[:, 0]
    offsets = np.empty(len(records) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(sizes, out=offsets[1:])
    connectivity = records[:, 1:].reshape(-1)
    result = vtkCellArray()
    result.SetData(
        numpy_to_vtkIdTypeArray(offsets, deep=1),
        numpy_to_vtkIdTypeArray(connectivity, deep=1))
    return result


class EngineEffects:
    """Update fixed 3D plume surfaces and a pooled particle glyph buffer."""

    def __init__(self, plotter, ship_center, ship_scale, main_nozzles):
        self._renderer = plotter.renderer
        self._ship_center = np.asarray(ship_center, dtype=np.float64)
        self._ship_scale = float(ship_scale)
        size = getattr(plotter, 'window_size', (1280, 800))
        quality = float(np.clip(max(size) / 1920.0, 0.45, 0.68))
        self._quality = quality
        self._time = 0.0
        self._rng = np.random.default_rng(202406)

        self._emitters = []
        main_capacity = max(8, round(22 * quality))
        rcs_capacity = max(3, round(8 * quality))
        for index, nozzle in enumerate(main_nozzles):
            direction = np.array((-1.0, 0.0, 0.0))
            basis_u, basis_v = self._local_basis(direction)
            self._emitters.append(_Emitter(
                f'main-{index}', 'main', tuple(nozzle),
                direction, basis_u, basis_v, SHUTTLE_MAIN, main_capacity))
        for index, (action, nozzle, direction) in enumerate(_RCS_NOZZLES):
            direction = np.asarray(direction, dtype=np.float64)
            basis_u, basis_v = self._local_basis(direction)
            self._emitters.append(_Emitter(
                f'rcs-{action}-{index}', action, nozzle,
                direction, basis_u, basis_v, RCS_HYPERGOLIC, rcs_capacity))

        self._volume_properties = {
            'main': self._make_volume_property(SHUTTLE_MAIN),
            'rcs': self._make_volume_property(RCS_HYPERGOLIC),
        }
        self._build_volume_plumes()
        self._build_particles()

    @staticmethod
    def _make_volume_property(profile):
        layers = profile.layers
        colors = vtkColorTransferFunction()
        color_points = (
            (0.04, layers[0].far_color),
            (0.12, layers[0].near_color),
            (0.25, layers[1].far_color),
            (0.43, layers[1].near_color),
            (0.68, layers[2].far_color),
            (0.94, layers[2].near_color),
            (1.0, layers[2].near_color),
        )
        for value, rgb in color_points:
            colors.AddRGBPoint(value, *(component / 255.0 for component in rgb))

        opacity = vtkPiecewiseFunction()
        outer, inner, core = (layer.alpha / 255.0 for layer in layers)
        opacity_points = (
            (0.0, 0.0),
            (0.025, 0.0),
            (0.08, outer * 0.34),
            (0.18, outer * 0.62),
            (0.34, inner * 0.55),
            (0.55, inner * 0.76),
            (0.76, core * 0.68),
            (1.0, core * 0.84),
        )
        for value, alpha in opacity_points:
            opacity.AddPoint(value, alpha)

        prop = vtkVolumeProperty()
        prop.SetInterpolationTypeToLinear()
        prop.ShadeOff()
        prop.SetColor(0, colors)
        prop.SetScalarOpacity(0, opacity)
        prop.SetScalarOpacityUnitDistance(0, profile.radius)
        return prop

    def _build_volume_plumes(self):
        for emitter in self._emitters:
            profile = emitter.profile
            main_engine = emitter.action == 'main'
            axial_count = max(
                20 if main_engine else 14,
                round((38 if main_engine else 24) * self._quality))
            radial_count = max(
                13 if main_engine else 9,
                round((20 if main_engine else 14) * self._quality))
            if radial_count % 2 == 0:
                radial_count += 1
            extent = profile.radius * 2.2
            image = vtkImageData()
            image.SetDimensions(axial_count, radial_count, radial_count)
            image.SetOrigin(0.0, -extent, -extent)
            image.SetSpacing(
                profile.length / (axial_count - 1),
                2.0 * extent / (radial_count - 1),
                2.0 * extent / (radial_count - 1))
            density = np.zeros(
                (radial_count, radial_count, axial_count), dtype=np.float32)
            scalars = numpy_to_vtk(density.reshape(-1), deep=0)
            scalars.SetName('exhaust_density')
            image.GetPointData().SetScalars(scalars)

            mapper = vtkOpenGLGPUVolumeRayCastMapper()
            mapper.SetInputData(image)
            mapper.SetBlendModeToComposite()
            mapper.SetUseJittering(True)
            mapper.SetAutoAdjustSampleDistances(False)
            mapper.SetImageSampleDistance(1.0)
            mapper.SetSampleDistance(max(
                min(image.GetSpacing()), profile.length / 12.0))

            volume = vtkVolume()
            volume.SetMapper(mapper)
            volume.SetProperty(
                self._volume_properties['main' if main_engine else 'rcs'])
            volume.VisibilityOff()
            self._renderer.AddVolume(volume)
            emitter.plume = {
                'volume': volume,
                'image': image,
                'density': density,
                'scalars': scalars,
                'axial': np.linspace(
                    0.0, profile.length, axial_count, dtype=np.float32),
                'cross_u': np.linspace(
                    -extent, extent, radial_count, dtype=np.float32),
                'cross_v': np.linspace(
                    -extent, extent, radial_count, dtype=np.float32),
                'extent': extent,
            }

    def _build_particles(self):
        cursor = 0
        for emitter in self._emitters:
            emitter.particle_start = cursor
            cursor += emitter.particle_capacity
        count = cursor
        self._particle_origins = np.zeros((count, 3), dtype=np.float64)
        self._particle_positions = np.zeros((count, 3), dtype=np.float64)
        self._particle_velocities = np.zeros((count, 3), dtype=np.float64)
        self._particle_axis_u = np.zeros((count, 3), dtype=np.float64)
        self._particle_axis_v = np.zeros((count, 3), dtype=np.float64)
        self._particle_ages = np.zeros(count, dtype=np.float32)
        self._particle_lifetimes = np.ones(count, dtype=np.float32)
        self._particle_radii = np.zeros(count, dtype=np.float32)
        self._particle_base_radii = np.zeros(count, dtype=np.float32)
        self._particle_alpha = np.zeros(count, dtype=np.float32)
        self._particle_phase = np.zeros(count, dtype=np.float32)
        self._particle_active = np.zeros(count, dtype=bool)
        self._particle_colors = np.zeros((count, 4), dtype=np.uint8)
        self._particle_near = np.zeros((count, 3), dtype=np.float32)
        self._particle_far = np.zeros((count, 3), dtype=np.float32)

        data = vtkPolyData()
        points = vtkPoints()
        self._particle_point_array = numpy_to_vtk(
            self._particle_positions, deep=0)
        points.SetData(self._particle_point_array)
        data.SetPoints(points)
        vertex_records = np.column_stack((
            np.ones(count, dtype=np.int64), np.arange(count, dtype=np.int64)))
        data.SetVerts(_packed_cells(vertex_records))
        self._particle_color_array = _vtk_array(
            self._particle_colors, 'rgba', 4)
        self._particle_radius_array = _vtk_array(
            self._particle_radii, 'radius')
        data.GetPointData().SetScalars(self._particle_color_array)
        data.GetPointData().AddArray(self._particle_radius_array)

        source = vtkSphereSource()
        source.SetThetaResolution(max(10, round(14 * self._quality)))
        source.SetPhiResolution(max(8, round(10 * self._quality)))
        source.SetRadius(1.0)
        mapper = vtkGlyph3DMapper()
        mapper.SetInputData(data)
        mapper.SetSourceConnection(source.GetOutputPort())
        mapper.SetScalarModeToUsePointFieldData()
        mapper.SelectColorArray('rgba')
        mapper.SetColorModeToDirectScalars()
        mapper.SetScaleArray('radius')
        mapper.SetScaleModeToScaleByMagnitude()
        self._particle_actor = vtkActor()
        self._particle_actor.SetMapper(mapper)
        self._particle_actor.GetProperty().LightingOff()
        self._renderer.AddActor(self._particle_actor)

        self._particle_data = data
        self._particle_source = source

    @staticmethod
    def _local_basis(direction):
        reference = np.array((0.0, 0.0, 1.0))
        if abs(np.dot(direction, reference)) > 0.9:
            reference = np.array((0.0, 1.0, 0.0))
        u = np.cross(direction, reference)
        u /= np.linalg.norm(u)
        v = np.cross(direction, u)
        return u, v

    def _update_plumes(self, position, axes, speed_scale):
        for index, emitter in enumerate(self._emitters):
            profile = emitter.profile
            power = emitter.power
            plume = emitter.plume
            if power <= 1e-5:
                if emitter.plume_visible:
                    plume['volume'].VisibilityOff()
                    emitter.plume_visible = False
                continue

            axial = plume['axial'][None, None, :]
            cross_u = plume['cross_u'][None, :, None]
            cross_v = plume['cross_v'][:, None, None]
            phase = self._time * (2.1 if emitter.action == 'main' else 3.7) + index
            active_length = profile.length * (
                0.16 + 0.84 * power ** 0.72)
            t = np.clip(axial / active_length, 0.0, 1.0)
            width = (
                profile.nozzle_radius
                + (profile.radius - profile.nozzle_radius) * t ** 0.82
            ) * np.sqrt(power * speed_scale)
            u_norm = cross_u / plume['extent']
            v_norm = cross_v / plume['extent']
            noise = (
                0.12 * np.sin(t * 17.0 + u_norm * 5.3 + v_norm * 7.1 + phase)
                + 0.07 * np.sin(
                    t * 29.0 - u_norm * 9.7 + v_norm * 4.1 - phase * 0.73)
                + 0.04 * np.cos(
                    t * 11.0 + u_norm * 13.0 - v_norm * 10.0 + phase * 1.4)
            )
            warp = np.maximum(0.62, 1.0 + noise)
            center_u = width * t * (
                0.16 * np.sin(t * 13.0 + phase)
                + 0.07 * np.sin(t * 27.0 - phase * 0.8))
            center_v = width * t * (
                0.14 * np.cos(t * 11.0 - phase * 0.7)
                + 0.06 * np.sin(t * 23.0 + phase))
            radial_squared = (
                ((cross_u - center_u) / (width * warp)) ** 2
                + ((cross_v - center_v) / (width * warp)) ** 2
            )
            density = (
                0.46 * np.exp(-3.2 * radial_squared)
                + 0.36 * np.exp(-1.35 * radial_squared)
                + 0.18 * np.exp(-0.55 * radial_squared)
            )
            density *= np.maximum(0.0, 1.0 - t) ** 0.68
            density *= power * np.maximum(0.0, 0.84 + noise * 0.8)
            density *= axial <= active_length
            np.clip(density, 0.0, 1.0, out=density)
            plume['density'][:] = density
            plume['scalars'].Modified()
            plume['image'].Modified()

            local_nozzle = np.asarray(emitter.nozzle, dtype=np.float64) - self._ship_center
            origin = position + self._ship_scale * (
                axes[0] * local_nozzle[0]
                + axes[1] * local_nozzle[1]
                + axes[2] * local_nozzle[2])
            matrix = vtkMatrix4x4()
            for column, local_axis in enumerate(
                    (emitter.direction, emitter.basis_u, emitter.basis_v)):
                world_axis = (
                    axes[0] * local_axis[0]
                    + axes[1] * local_axis[1]
                    + axes[2] * local_axis[2])
                if column == 0:
                    world_axis *= speed_scale
                for row in range(3):
                    matrix.SetElement(row, column, float(world_axis[row]))
            for row in range(3):
                matrix.SetElement(row, 3, float(origin[row]))
            plume['volume'].SetUserMatrix(matrix)
            plume['volume'].VisibilityOn()
            emitter.plume_visible = True

    def _world_frame(self, position, right, view_up, forward):
        position = np.asarray(position, dtype=np.float64)
        axes = (np.asarray(forward), -np.asarray(right), np.asarray(view_up))
        return position, axes

    def _spawn_particle(self, emitter, position, axes, ship_velocity, target):
        profile = emitter.profile
        slot = emitter.particle_start + emitter.particle_cursor
        emitter.particle_cursor = (emitter.particle_cursor + 1) % emitter.particle_capacity
        random_values = self._rng.random(6)

        local_nozzle = np.asarray(emitter.nozzle, dtype=np.float64) - self._ship_center
        nozzle_world = position + self._ship_scale * (
            axes[0] * local_nozzle[0]
            + axes[1] * local_nozzle[1]
            + axes[2] * local_nozzle[2])
        exhaust_world = (
            axes[0] * emitter.direction[0]
            + axes[1] * emitter.direction[1]
            + axes[2] * emitter.direction[2])
        axis_u = (
            axes[0] * emitter.basis_u[0]
            + axes[1] * emitter.basis_u[1]
            + axes[2] * emitter.basis_u[2])
        axis_v = (
            axes[0] * emitter.basis_v[0]
            + axes[1] * emitter.basis_v[1]
            + axes[2] * emitter.basis_v[2])

        self._particle_origins[slot] = nozzle_world
        spread_angle = random_values[4] * 2.0 * np.pi
        spread = np.sqrt(random_values[5]) * 0.12
        lateral_velocity = (
            axis_u * np.cos(spread_angle) + axis_v * np.sin(spread_angle))
        self._particle_velocities[slot] = ship_velocity + profile.exhaust_speed * (
            exhaust_world * (0.78 + 0.44 * random_values[0])
            + lateral_velocity * spread)
        self._particle_axis_u[slot] = axis_u
        self._particle_axis_v[slot] = axis_v
        self._particle_ages[slot] = 0.0
        self._particle_lifetimes[slot] = profile.lifetime * (
            0.72 + 0.56 * random_values[1])
        self._particle_base_radii[slot] = profile.particle_radius * (
            (0.72 + 0.56 * random_values[2]) * np.sqrt(target))
        self._particle_alpha[slot] = profile.particle_alpha * target
        self._particle_phase[slot] = random_values[3] * 2.0 * np.pi
        self._particle_near[slot] = profile.particle_near
        self._particle_far[slot] = profile.particle_far
        self._particle_active[slot] = True

    def _update_particles(self, dt, position, axes, ship_velocity, targets):
        self._particle_ages[self._particle_active] += dt
        expired = self._particle_active & (
            self._particle_ages >= self._particle_lifetimes)
        self._particle_active[expired] = False

        for emitter in self._emitters:
            target = targets.get(emitter.action, 0.0)
            if target <= 0.0 or dt <= 0.0:
                emitter.accumulator = 0.0 if target <= 0.0 else emitter.accumulator
                continue
            emitter.accumulator += (
                target * emitter.profile.emission_rate * self._quality * dt)
            while emitter.accumulator >= 1.0:
                self._spawn_particle(
                    emitter, position, axes, ship_velocity, target)
                emitter.accumulator -= 1.0

        for index, emitter in enumerate(self._emitters):
            start = emitter.particle_start
            end = start + emitter.particle_capacity
            active = np.flatnonzero(self._particle_active[start:end]) + start
            if not len(active):
                continue
            age = self._particle_ages[active]
            fraction = np.clip(age / self._particle_lifetimes[active], 0.0, 1.0)
            phase = self._particle_phase[active] + age * 23.0
            wobble = (
                self._particle_axis_u[active] * np.sin(phase)[:, None]
                + self._particle_axis_v[active] * np.cos(phase * 0.73)[:, None]
            ) * (emitter.profile.turbulence * fraction)[:, None]
            self._particle_positions[active] = (
                self._particle_origins[active]
                + self._particle_velocities[active] * age[:, None] + wobble)
            color = (
                self._particle_near[active]
                + (self._particle_far[active] - self._particle_near[active])
                * fraction[:, None])
            fade = np.power(1.0 - fraction, 1.55)
            self._particle_colors[active, :3] = np.clip(
                color, 0, 255).astype(np.uint8)
            self._particle_colors[active, 3] = np.clip(
                self._particle_alpha[active] * fade, 0, 255).astype(np.uint8)
            self._particle_radii[active] = (
                self._particle_base_radii[active] * (0.35 + 1.5 * fraction))

        inactive = ~self._particle_active
        self._particle_colors[inactive] = 0
        self._particle_radii[inactive] = 0
        self._particle_point_array.Modified()
        self._particle_color_array.Modified()
        self._particle_radius_array.Modified()
        self._particle_data.Modified()

    def update(self, dt, position, right, view_up, forward, ship_velocity,
               targets):
        """Advance engine visuals using held-key throttle and the ship's world frame."""
        dt = float(np.clip(dt, 0.0, 0.1))
        for emitter in self._emitters:
            target = float(np.clip(targets.get(emitter.action, 0.0), 0.0, 1.0))
            profile = emitter.profile
            tau = profile.spool_up if target > emitter.power else profile.spool_down
            if dt > 0.0:
                blend = 1.0 - np.exp(-dt / tau)
                emitter.power += (target - emitter.power) * blend
            if target == 0.0 and emitter.power < 1e-4:
                emitter.power = 0.0

        ship_velocity = np.asarray(ship_velocity, dtype=np.float64)
        speed = float(np.linalg.norm(ship_velocity))
        speed_scale = 0.45 + 1.6 * np.sqrt(speed / (speed + 1.0))
        position, axes = self._world_frame(position, right, view_up, forward)
        self._update_plumes(position, axes, speed_scale)
        self._update_particles(
            dt, position, axes, ship_velocity, targets)

    @property
    def active_particle_count(self):
        return int(np.count_nonzero(self._particle_active))
