import unittest

import numpy as np
from vtkmodules.vtkRenderingCore import vtkRenderer

from engine_effects import EngineEffects
from ship_workshop import RCS_DIRECTIONS


class _Plotter:
    def __init__(self):
        self.renderer = vtkRenderer()
        self.window_size = (640, 480)


class EngineEffectsTests(unittest.TestCase):
    def setUp(self):
        self.plotter = _Plotter()
        self.nozzles = (
            (-516.7, -94.0, 74.5),
            (-515.0, -2.7, -11.8),
            (-516.7, 92.9, 74.5),
        )
        self.rcs_nozzles = [
            (action, (index, 0.0, 0.0), RCS_DIRECTIONS[action])
            for action in RCS_DIRECTIONS
            for index in range(2)
        ]
        self.effects = EngineEffects(
            self.plotter, np.zeros(3), 0.0000254, self.nozzles,
            self.rcs_nozzles)
        self.position = np.array((1737.4, 0.0, 0.0))
        self.forward = np.array((1.0, 0.0, 0.0))
        self.right = np.array((0.0, 1.0, 0.0))
        self.view_up = np.array((0.0, 0.0, 1.0))

    def update(self, dt, targets, ship_velocity=None):
        self.effects.update(
            dt, self.position, self.right, self.view_up, self.forward,
            np.zeros(3) if ship_velocity is None else ship_velocity, targets)

    def test_main_engines_emit_from_nozzles_with_fixed_actor_count(self):
        self.update(0.1, {'main': 1.0})

        self.assertEqual(self.plotter.renderer.GetActors().GetNumberOfItems(), 1)
        self.assertEqual(self.plotter.renderer.GetVolumes().GetNumberOfItems(), 13)
        self.assertTrue(all(emitter.power > 0 for emitter in self.effects._emitters[:3]))
        self.assertTrue(all(emitter.power == 0 for emitter in self.effects._emitters[3:]))
        self.assertGreater(self.effects.active_particle_count, 0)

        first_plume = self.effects._emitters[0].plume
        density_at_full_power = float(first_plume['density'].max())
        self.assertGreater(density_at_full_power, 0.0)
        matrix = first_plume['volume'].GetUserMatrix()
        expected_nozzle = (
            self.position + 0.0000254 * (
                self.forward * self.nozzles[0][0]
                - self.right * self.nozzles[0][1]
                + self.view_up * self.nozzles[0][2]))
        np.testing.assert_allclose(
            [matrix.GetElement(axis, 3) for axis in range(3)],
            expected_nozzle, atol=1e-9)

        self.update(0.05, {})
        density_after_release = float(first_plume['density'].max())
        self.assertGreater(density_after_release, 0.0)
        self.assertLess(density_after_release, density_at_full_power)

    def test_rcs_emission_is_independent_and_particles_coast_after_release(self):
        self.update(0.1, {'left': 1.0})
        left_emitters = [
            emitter for emitter in self.effects._emitters
            if emitter.action == 'left'
        ]
        self.assertEqual(len(left_emitters), 2)
        self.assertTrue(all(emitter.power > 0 for emitter in left_emitters))
        self.assertTrue(all(
            emitter.power == 0 for emitter in self.effects._emitters
            if emitter.action != 'left'))
        self.assertGreater(self.effects.active_particle_count, 0)
        left_volume = left_emitters[0].plume['volume']
        self.assertTrue(left_volume.GetVisibility())
        matrix = left_volume.GetUserMatrix()
        exhaust_axis = np.array([
            matrix.GetElement(axis, 0) for axis in range(3)
        ])
        exhaust_axis /= np.linalg.norm(exhaust_axis)
        np.testing.assert_allclose(exhaust_axis, (0.0, 1.0, 0.0), atol=1e-12)

        self.update(0.05, {})
        self.assertGreater(self.effects.active_particle_count, 0)
        for _ in range(12):
            self.update(0.1, {})
        self.assertEqual(self.effects.active_particle_count, 0)
        self.assertTrue(np.all(self.effects._particle_colors == 0))
        self.assertTrue(np.all(self.effects._particle_radii == 0))
        self.assertFalse(left_volume.GetVisibility())

    def test_plume_transform_follows_ship_orientation(self):
        self.forward = np.array((0.0, 1.0, 0.0))
        self.right = np.array((1.0, 0.0, 0.0))

        self.update(0.1, {'main': 1.0})

        matrix = self.effects._emitters[0].plume['volume'].GetUserMatrix()
        exhaust_axis = np.array([
            matrix.GetElement(axis, 0) for axis in range(3)
        ])
        exhaust_axis /= np.linalg.norm(exhaust_axis)
        np.testing.assert_allclose(exhaust_axis, (0.0, -1.0, 0.0), atol=1e-12)

    def test_plume_scales_with_speed_and_remains_opaque_over_bright_surfaces(self):
        self.update(0.1, {'main': 1.0}, np.zeros(3))
        volume = self.effects._emitters[0].plume['volume']
        slow_length = np.linalg.norm([
            volume.GetUserMatrix().GetElement(axis, 0)
            for axis in range(3)
        ])

        self.update(0.1, {'main': 1.0}, np.array((4.0, 0.0, 0.0)))
        fast_length = np.linalg.norm([
            volume.GetUserMatrix().GetElement(axis, 0)
            for axis in range(3)
        ])
        self.assertGreater(fast_length, slow_length)

        opacity = self.effects._volume_properties['main'].GetScalarOpacity()
        self.assertGreater(opacity.GetValue(0.9), 0.7)


if __name__ == '__main__':
    unittest.main()
