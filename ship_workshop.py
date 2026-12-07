"""Procedural spacecraft parts, saved ship designs, and the drag-and-drop workshop."""
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import pyvista as pv
from vtkmodules.vtkRenderingCore import vtkPropPicker, vtkTextActor


SHIP_SCALE = 0.001
RCS_ACTIONS = ('reverse', 'left', 'right', 'up', 'down')
RCS_DIRECTIONS = {
    'reverse': (1.0, 0.0, 0.0),
    'left': (0.0, -1.0, 0.0),
    'right': (0.0, 1.0, 0.0),
    'up': (0.0, 0.0, -1.0),
    'down': (0.0, 0.0, 1.0),
}
PART_COLORS = {
    'hull': '#9eabbc',
    'wing': '#687d98',
    'cockpit': '#49a7c7',
    'tank': '#c49b63',
    'main_engine': '#d27f55',
    'rcs_thruster': '#d4c779',
}
PART_KINDS = tuple(PART_COLORS)
MAX_COMPONENTS = 48
MAX_MAIN_ENGINES = 4
MAX_RCS_THRUSTERS = 12
DEFAULT_SHIP_DESIGN = {
    'version': 1,
    'components': [
        {'kind': 'hull', 'position': [0.0, 0.0, 0.0]},
        {'kind': 'wing', 'position': [0.0, 0.0, 0.0]},
        {'kind': 'cockpit', 'position': [1.35, 0.0, 0.72]},
        {'kind': 'main_engine', 'position': [-4.3, -0.65, -0.12]},
        {'kind': 'main_engine', 'position': [-4.3, 0.65, -0.12]},
        {'kind': 'rcs_thruster', 'action': 'left', 'position': [1.7, 0.0, -0.45]},
        {'kind': 'rcs_thruster', 'action': 'right', 'position': [-1.6, 0.0, -0.45]},
        {'kind': 'rcs_thruster', 'action': 'up', 'position': [0.0, 0.0, -0.8]},
        {'kind': 'rcs_thruster', 'action': 'down', 'position': [0.0, 0.0, 0.8]},
    ],
}


def ship_design_path():
    root = Path(os.environ.get('XDG_CONFIG_HOME', Path.home() / '.config'))
    return root / 'moon_viewer' / 'ship.json'


def validate_ship_design(design):
    if not isinstance(design, dict) or design.get('version') != 1:
        raise ValueError('Unsupported ship design format')
    components = design.get('components')
    if not isinstance(components, list) or not 1 <= len(components) <= MAX_COMPONENTS:
        raise ValueError(f'Ship design must contain 1 to {MAX_COMPONENTS} components')

    validated = []
    for component in components:
        if not isinstance(component, dict) or component.get('kind') not in PART_KINDS:
            raise ValueError('Ship design contains an unknown component')
        position = component.get('position')
        if (not isinstance(position, list) or len(position) != 3
                or any(isinstance(value, bool) or not isinstance(value, (int, float))
                       or not math.isfinite(value) for value in position)):
            raise ValueError('Ship component positions must contain three finite numbers')
        item = {
            'kind': component['kind'],
            'position': [float(value) for value in position],
        }
        if item['kind'] == 'rcs_thruster':
            action = component.get('action', 'reverse')
            if action not in RCS_ACTIONS:
                raise ValueError(f'Unsupported RCS direction: {action!r}')
            item['action'] = action
        validated.append(item)

    kinds = [component['kind'] for component in validated]
    if 'hull' not in kinds or 'main_engine' not in kinds:
        raise ValueError('A ship design needs at least one hull and one main engine')
    if kinds.count('main_engine') > MAX_MAIN_ENGINES:
        raise ValueError(f'A ship design supports at most {MAX_MAIN_ENGINES} main engines')
    if kinds.count('rcs_thruster') > MAX_RCS_THRUSTERS:
        raise ValueError(f'A ship design supports at most {MAX_RCS_THRUSTERS} maneuvering thrusters')
    return {'version': 1, 'components': validated}


def load_ship_design():
    path = ship_design_path()
    if not path.exists():
        return validate_ship_design(DEFAULT_SHIP_DESIGN)
    with path.open(encoding='utf-8') as file:
        return validate_ship_design(json.load(file))


def save_ship_design(design):
    design = validate_ship_design(design)
    path = ship_design_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
                'w', encoding='utf-8', dir=path.parent, prefix='.ship-',
                suffix='.tmp', delete=False) as file:
            temporary_path = Path(file.name)
            json.dump(design, file, ensure_ascii=False, indent=2)
            file.write('\n')
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _combine(meshes):
    if len(meshes) == 1:
        return meshes[0]
    return pv.MultiBlock(meshes).combine(merge_points=False)


def component_mesh(kind):
    if kind == 'hull':
        return _combine((
            pv.Cylinder(center=(-0.5, 0.0, 0.0), direction=(1.0, 0.0, 0.0),
                        radius=0.68, height=8.0, resolution=24),
            pv.Cone(center=(4.5, 0.0, 0.0), direction=(1.0, 0.0, 0.0),
                    height=2.0, radius=0.68, resolution=24),
        ))
    if kind == 'wing':
        return pv.Box(bounds=(-2.5, 1.6, -4.0, 4.0, -0.14, 0.14))
    if kind == 'cockpit':
        mesh = pv.Sphere(radius=0.72, theta_resolution=20, phi_resolution=14)
        mesh.scale((1.15, 0.82, 0.68), inplace=True)
        return mesh
    if kind == 'tank':
        return _combine((
            pv.Cylinder(center=(0.0, 0.0, 0.0), direction=(1.0, 0.0, 0.0),
                        radius=0.48, height=4.0, resolution=20),
            pv.Sphere(radius=0.48, center=(-2.0, 0.0, 0.0),
                      theta_resolution=16, phi_resolution=12),
            pv.Sphere(radius=0.48, center=(2.0, 0.0, 0.0),
                      theta_resolution=16, phi_resolution=12),
        ))
    if kind == 'main_engine':
        return _combine((
            pv.Cylinder(center=(0.0, 0.0, 0.0), direction=(1.0, 0.0, 0.0),
                        radius=0.45, height=1.5, resolution=20),
            pv.Cone(center=(-1.0, 0.0, 0.0), direction=(-1.0, 0.0, 0.0),
                    height=0.8, radius=0.45, resolution=20),
        ))
    if kind == 'rcs_thruster':
        return pv.Box(bounds=(-0.35, 0.35, -0.3, 0.3, -0.3, 0.3))
    raise ValueError(f'Unknown ship component: {kind!r}')


def build_ship(design):
    design = validate_ship_design(design)
    components = design['components']
    meshes = [component_mesh(component['kind']) for component in components]
    lower = np.min([
        np.array(mesh.bounds)[[0, 2, 4]] + component['position']
        for mesh, component in zip(meshes, components)
    ], axis=0)
    upper = np.max([
        np.array(mesh.bounds)[[1, 3, 5]] + component['position']
        for mesh, component in zip(meshes, components)
    ], axis=0)
    center = (lower + upper) * 0.5

    parts = [
        (mesh, tuple(component['position']), PART_COLORS[component['kind']])
        for mesh, component in zip(meshes, components)
    ]
    main_nozzles = [
        tuple(np.asarray(component['position']) + (-1.15, 0.0, 0.0))
        for component in components if component['kind'] == 'main_engine'
    ]
    rcs_nozzles = [
        (
            component['action'],
            tuple(np.asarray(component['position'])
                  + 0.36 * np.asarray(RCS_DIRECTIONS[component['action']])),
            RCS_DIRECTIONS[component['action']],
        )
        for component in components if component['kind'] == 'rcs_thruster'
    ]
    return parts, center, main_nozzles, rcs_nozzles


class ShipWorkshop:
    """3D drag-and-drop editor that saves directly to the user's config folder."""

    PANEL_WIDTH = 260
    ROW_GAP = 32

    def __init__(self, design=None, plotter=None):
        from i18n import tr

        self.design = validate_ship_design(
            load_ship_design() if design is None else design)
        self.plotter = plotter if plotter is not None else pv.Plotter(
            window_size=(1280, 800), title=tr('workshop_title'), lighting='light kit')
        self.plotter.set_background('#101720')
        self.camera_style = self.plotter.iren.interactor.GetInteractorStyle()
        self.picker = vtkPropPicker()
        self.actors = []
        self.selected = None
        self.drag_kind = None
        self.drag_actor = None
        self.preview_actor = None
        self.saved = True
        self._ui_actors = []
        self._draw_components()
        self._create_toolbox()
        self.plotter.camera_position = [(14.0, -24.0, 18.0), (0.0, 0.0, 0.0), (0, 0, 1)]
        self.plotter.camera.parallel_projection = True
        self.plotter.camera.parallel_scale = 8.5
        self.plotter.add_axes()
        self._install_interaction()

    def _draw_components(self):
        self.actors.clear()
        for index, component in enumerate(self.design['components']):
            actor = self.plotter.add_mesh(
                component_mesh(component['kind']),
                color=PART_COLORS[component['kind']],
                smooth_shading=True,
                ambient=0.22,
                diffuse=0.72,
                specular=0.28,
                name=f'ship-part-{index}',
                reset_camera=False,
            )
            actor.SetPosition(*component['position'])
            self.actors.append(actor)

    def _create_toolbox(self):
        self.title = self._text('Ship Workshop', 16, '#ecf2fa', 18)
        self.help = self._text('', 12, '#aab8c7', 48)
        self.part_labels = [
            self._text('', 14, PART_COLORS[kind], 86 + index * self.ROW_GAP)
            for index, kind in enumerate(PART_KINDS)
        ]
        self.save_label = self._text('', 14, '#7ee0aa', 86 + len(PART_KINDS) * self.ROW_GAP + 12)
        self.delete_label = self._text('', 14, '#e4a0a0', 86 + len(PART_KINDS) * self.ROW_GAP + 44)
        self.status_label = self._text('', 12, '#d4dce6', 86 + len(PART_KINDS) * self.ROW_GAP + 82)
        self._update_toolbox()
        self.plotter.iren.interactor.AddObserver('WindowResizeEvent', self._resize_toolbox)

    def _text(self, content, font_size, color, top_offset):
        actor = vtkTextActor()
        actor.SetInput(content)
        actor.SetDisplayPosition(18, 0)
        prop = actor.GetTextProperty()
        prop.SetFontSize(font_size)
        prop.SetColor(*pv.Color(color).float_rgb)
        prop.SetFontFamilyToArial()
        prop.SetBold(font_size >= 14)
        actor._top_offset = top_offset
        self.plotter.renderer.AddActor(actor)
        self._ui_actors.append(actor)
        return actor

    def _resize_toolbox(self, *_):
        height = self.plotter.window_size[1]
        for actor in self._ui_actors:
            actor.SetDisplayPosition(18, max(8, height - actor._top_offset))

    def _update_toolbox(self):
        from i18n import tr

        self.title.SetInput(tr('workshop_title'))
        self.help.SetInput(tr('workshop_help'))
        for actor, kind in zip(self.part_labels, PART_KINDS):
            actor.SetInput(f'+  {tr(f"ship_part_{kind}")}')
        self.save_label.SetInput(tr('workshop_save'))
        self.delete_label.SetInput(tr('workshop_delete'))
        if (self.selected is not None
                and self.design['components'][self.selected]['kind'] == 'rcs_thruster'):
            action = self.design['components'][self.selected]['action']
            status = tr('workshop_thruster_direction', direction=tr(f'rcs_action_{action}'))
        else:
            status = tr('workshop_saved') if self.saved else tr('workshop_unsaved')
        self.status_label.SetInput(status)
        self._resize_toolbox()

    def _install_interaction(self):
        interactor = self.plotter.iren.interactor
        interactor.AddObserver('LeftButtonPressEvent', self._on_left_press, 1.0)
        interactor.AddObserver('MouseMoveEvent', self._on_mouse_move, 1.0)
        interactor.AddObserver('LeftButtonReleaseEvent', self._on_left_release, 1.0)
        interactor.AddObserver('KeyPressEvent', self._on_key_press, 1.0)

    def _cursor_world(self, x, y):
        renderer = self.plotter.renderer
        renderer.SetWorldPoint(*self.plotter.camera.focal_point, 1.0)
        renderer.WorldToDisplay()
        depth = renderer.GetDisplayPoint()[2]
        renderer.SetDisplayPoint(x, y, depth)
        renderer.DisplayToWorld()
        point = np.asarray(renderer.GetWorldPoint(), dtype=float)
        return point[:3] / point[3]

    def _on_left_press(self, interactor, _event):
        x, y = interactor.GetEventPosition()
        height = self.plotter.window_size[1]
        if x < self.PANEL_WIDTH:
            self.camera_style.SetEnabled(0)
            row = round((height - 86 - y) / self.ROW_GAP)
            if 0 <= row < len(PART_KINDS):
                self.drag_kind = PART_KINDS[row]
                self.preview_actor = self.plotter.add_mesh(
                    component_mesh(self.drag_kind),
                    color=PART_COLORS[self.drag_kind],
                    opacity=0.55,
                    name='ship-part-preview',
                    reset_camera=False,
                )
                self.preview_actor.SetPosition(*self._cursor_world(x, y))
            elif y >= height - self.save_label._top_offset - self.ROW_GAP // 2:
                self.save()
            elif y >= height - self.delete_label._top_offset - self.ROW_GAP // 2:
                self.delete_selected()
            return

        self.picker.Pick(x, y, 0, self.plotter.renderer)
        picked = self.picker.GetActor()
        if picked in self.actors:
            self.camera_style.SetEnabled(0)
            self._restore_selection_color()
            self.drag_actor = picked
            self.selected = self.actors.index(picked)
            picked.GetProperty().SetColor(1.0, 0.91, 0.52)

    def _on_mouse_move(self, interactor, _event):
        x, y = interactor.GetEventPosition()
        if self.preview_actor is not None:
            self.preview_actor.SetPosition(*self._cursor_world(x, y))
            self.plotter.render()
        elif self.drag_actor is not None:
            position = self._cursor_world(x, y)
            self.drag_actor.SetPosition(*position)
            component = self.design['components'][self.selected]
            component['position'] = position.tolist()
            self.saved = False
            self._update_toolbox()
            self.plotter.render()

    def _on_left_release(self, _interactor, _event):
        if self.preview_actor is not None:
            x, y = _interactor.GetEventPosition()
            position = self._cursor_world(x, y)
            self.preview_actor.SetPosition(*position)
            self.plotter.remove_actor(self.preview_actor, render=False)
            self.preview_actor = None
            component = {'kind': self.drag_kind, 'position': position.tolist()}
            if self.drag_kind == 'rcs_thruster':
                component['action'] = 'reverse'
            self._append_component(component)
            self.drag_kind = None
        elif self.drag_actor is not None:
            component = self.design['components'][self.selected]
            component['position'] = list(self.drag_actor.GetPosition())
            self._restore_selection_color()
            self._persist()
        self.drag_actor = None
        self.camera_style.SetEnabled(1)

    def _on_key_press(self, interactor, _event):
        key = interactor.GetKeySym().lower()
        if key == 's':
            self.save()
        elif key in ('delete', 'backspace'):
            self.delete_selected()
        elif key == 't':
            self.cycle_thruster_direction()
        elif key == 'escape':
            self.plotter.close()

    def _append_component(self, component):
        from i18n import tr

        kind = component['kind']
        count = sum(item['kind'] == kind for item in self.design['components'])
        if (len(self.design['components']) >= MAX_COMPONENTS
                or (kind == 'main_engine' and count >= MAX_MAIN_ENGINES)
                or (kind == 'rcs_thruster' and count >= MAX_RCS_THRUSTERS)):
            self.status_label.SetInput(tr('workshop_limit_reached'))
            self.plotter.render()
            return
        self.design['components'].append(component)
        index = len(self.design['components']) - 1
        actor = self.plotter.add_mesh(
            component_mesh(component['kind']),
            color=PART_COLORS[component['kind']],
            smooth_shading=True,
            ambient=0.22,
            diffuse=0.72,
            specular=0.28,
            name=f'ship-part-{index}',
            reset_camera=False,
        )
        actor.SetPosition(*component['position'])
        self.actors.append(actor)
        self.selected = index
        self.saved = False
        self._persist()

    def _restore_selection_color(self):
        if self.selected is not None:
            actor = self.actors[self.selected]
            color = pv.Color(PART_COLORS[self.design['components'][self.selected]['kind']])
            actor.GetProperty().SetColor(*color.float_rgb)

    def delete_selected(self):
        if self.selected is None:
            return
        component = self.design['components'][self.selected]
        if component['kind'] == 'hull' and sum(
                item['kind'] == 'hull' for item in self.design['components']) == 1:
            return
        if component['kind'] == 'main_engine' and sum(
                item['kind'] == 'main_engine' for item in self.design['components']) == 1:
            return
        self.plotter.remove_actor(self.actors.pop(self.selected), render=False)
        self.design['components'].pop(self.selected)
        self.selected = None
        self._persist()
        self.plotter.render()

    def cycle_thruster_direction(self):
        if self.selected is None:
            return
        component = self.design['components'][self.selected]
        if component['kind'] != 'rcs_thruster':
            return
        index = RCS_ACTIONS.index(component['action'])
        component['action'] = RCS_ACTIONS[(index + 1) % len(RCS_ACTIONS)]
        self._persist()

    def save(self):
        self._persist()

    def _persist(self):
        self.design = validate_ship_design(self.design)
        save_ship_design(self.design)
        self.saved = True
        self._update_toolbox()

    def show(self):
        self.plotter.show()


def open_workshop():
    ShipWorkshop().show()
