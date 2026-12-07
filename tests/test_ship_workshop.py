from contextlib import contextmanager
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ship_workshop import (
    DEFAULT_SHIP_DESIGN,
    RCS_DIRECTIONS,
    ShipWorkshop,
    build_ship,
    load_ship_design,
    save_ship_design,
    validate_ship_design,
)


class _Interactor:
    def __init__(self, x, y):
        self.position = (x, y)

    def GetEventPosition(self):
        return self.position


class ShipWorkshopTests(unittest.TestCase):
    def test_start_menu_opens_workshop_between_spawn_and_settings(self):
        import preferences

        keys = iter(('down', 'down', 'enter', 'escape'))
        drawn_options = []

        @contextmanager
        def raw_input():
            yield lambda: next(keys)

        with (
            patch.object(preferences.sys, 'stdin', type(
                'Terminal', (), {'isatty': lambda self: True})()),
            patch('preferences._raw_input', raw_input),
            patch('preferences._draw', side_effect=lambda _title, _hint, options, _selected:
                  drawn_options.append(options)),
            patch('preferences._clear'),
            patch('ship_workshop.open_workshop') as open_workshop,
        ):
            result = preferences.choose_start({'language': 'en'})

        self.assertEqual(drawn_options[0], (
            'Open', 'Open and spawn in', 'Workshop', 'Settings'))
        self.assertEqual(result, 'globe')
        open_workshop.assert_called_once_with()

    def test_default_ship_builds_geometry_and_engine_nozzles_from_parts(self):
        parts, center, main_nozzles, rcs_nozzles = build_ship(DEFAULT_SHIP_DESIGN)

        self.assertEqual(len(parts), len(DEFAULT_SHIP_DESIGN['components']))
        self.assertEqual(len(main_nozzles), 2)
        self.assertEqual(len(rcs_nozzles), 4)
        self.assertTrue(np.all(np.isfinite(center)))
        self.assertEqual(
            {action for action, _position, _direction in rcs_nozzles},
            {'left', 'right', 'up', 'down'},
        )
        for action, _position, direction in rcs_nozzles:
            np.testing.assert_array_equal(direction, RCS_DIRECTIONS[action])

    def test_default_ship_is_ten_percent_of_chase_camera_view_height(self):
        import pyvista as pv
        from spaceship import CHASE_DISTANCE, CHASE_HEIGHT, NEAR

        parts, center, _, _ = build_ship(DEFAULT_SHIP_DESIGN)
        plotter = pv.Plotter(off_screen=True, window_size=(1280, 800))
        camera = plotter.camera
        camera.SetPosition(-CHASE_DISTANCE, 0.0, CHASE_HEIGHT)
        camera.SetFocalPoint(0.0, 0.0, 0.0)
        camera.SetViewUp(0.0, 0.0, 1.0)
        camera.SetViewAngle(75.0)
        camera.SetClippingRange(NEAR, 100000.0)
        plotter.render()

        points = np.vstack([
            (mesh.points + np.asarray(position) - center) * 0.001
            for mesh, position, _color in parts
        ])
        projected = []
        for point in points:
            plotter.renderer.SetWorldPoint(*point, 1.0)
            plotter.renderer.WorldToDisplay()
            projected.append(plotter.renderer.GetDisplayPoint()[1])
        plotter.close()

        height_fraction = (max(projected) - min(projected)) / 800
        self.assertAlmostEqual(height_fraction, 0.10, delta=0.005)

    def test_design_validation_rejects_nonfinite_positions_and_missing_engines(self):
        bad_position = {
            'version': 1,
            'components': [
                {'kind': 'hull', 'position': [0, 0, float('nan')]},
                {'kind': 'main_engine', 'position': [0, 0, 0]},
            ],
        }
        with self.assertRaises(ValueError):
            validate_ship_design(bad_position)

        no_engine = {
            'version': 1,
            'components': [{'kind': 'hull', 'position': [0, 0, 0]}],
        }
        with self.assertRaises(ValueError):
            validate_ship_design(no_engine)

    def test_design_saves_and_loads_through_atomic_config_path(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'ship.json'
            with patch('ship_workshop.ship_design_path', return_value=path):
                save_ship_design(DEFAULT_SHIP_DESIGN)
                loaded = load_ship_design()
                self.assertEqual(list(Path(temporary).iterdir()), [path])

        self.assertEqual(loaded, validate_ship_design(DEFAULT_SHIP_DESIGN))

    def test_toolbox_drag_adds_and_persists_a_part(self):
        import pyvista as pv

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'ship.json'
            plotter = pv.Plotter(off_screen=True, window_size=(640, 480))
            with patch('ship_workshop.ship_design_path', return_value=path):
                workshop = ShipWorkshop(plotter=plotter)
                plotter.render()
                workshop._on_left_press(_Interactor(20, 480 - 86), 'LeftButtonPressEvent')
                self.assertEqual(workshop.drag_kind, 'hull')
                workshop._on_mouse_move(_Interactor(420, 240), 'MouseMoveEvent')
                workshop._on_left_release(_Interactor(420, 240), 'LeftButtonReleaseEvent')
                loaded = load_ship_design()
                plotter.close()

        self.assertEqual(len(loaded['components']), len(DEFAULT_SHIP_DESIGN['components']) + 1)
        self.assertEqual(loaded['components'][-1]['kind'], 'hull')


if __name__ == '__main__':
    unittest.main()
