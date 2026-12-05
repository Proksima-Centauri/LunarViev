"""Labels for selected lunar landmarks."""
import numpy as np
import pyvista as pv
from vtkmodules.vtkCommonCore import vtkStringArray

from globe import R_MOON
from i18n import tr
from terrain import height_at_sources, to_xyz

LUNAR_FEATURES = (
    (32.8, 344.4, 'mare', 'Mare Imbrium'),
    (28.0, 17.5, 'mare', 'Mare Serenitatis'),
    (8.5, 31.4, 'mare', 'Mare Tranquillitatis'),
    (17.0, 59.1, 'mare', 'Mare Crisium'),
    (18.4, 302.6, 'mare', 'Oceanus Procellarum'),
    (-7.8, 51.3, 'mare', 'Mare Fecunditatis'),
    (-15.2, 35.5, 'mare', 'Mare Nectaris'),
    (-21.3, 343.4, 'mare', 'Mare Nubium'),
    (-24.4, 321.4, 'mare', 'Mare Humorum'),
    (56.0, 359.0, 'mare', 'Mare Frigoris'),
    (-43.3, 348.8, 'crater', 'Tycho'),
    (9.7, 339.9, 'crater', 'Copernicus'),
    (23.7, 312.6, 'crater', 'Aristarchus'),
    (51.6, 350.7, 'crater', 'Plato'),
    (-58.4, 345.6, 'crater', 'Clavius'),
    (-17.5, 320.1, 'crater', 'Gassendi'),
    (0.674, 23.473, 'site', 'Apollo 11'),
)


class OcclusionLabels:
    def __init__(self, plotter, points, labels, center, radius, name,
                 font_size=11, text_color='#f8e7b0'):
        self._points = points
        self._labels = labels
        self._center = np.asarray(center, dtype=float)
        self._radius = float(radius)
        self._camera = plotter.camera
        self.mesh = pv.PolyData(np.empty((0, 3), dtype=float))
        self.label_array = vtkStringArray()
        self.label_array.SetName('label')
        self.mesh.GetPointData().AddArray(self.label_array)
        self.actor = plotter.add_point_labels(
            self.mesh, 'label', font_size=font_size, text_color=text_color,
            shape='rounded_rect', shape_color='#11141a', shape_opacity=0.8,
            show_points=False, always_visible=True, pickable=False,
            name=name, render=False,
        )
        self._observer = self._camera.AddObserver('ModifiedEvent', self.update)
        self.update()

    def update(self, *_):
        points = np.asarray(self._points(), dtype=float).reshape(-1, 3)
        camera = np.asarray(self._camera.GetPosition(), dtype=float) - self._center
        radius = min(self._radius, max(0.0, np.linalg.norm(camera) - 1e-3))
        if radius == 0.0 or not len(points):
            visible = np.ones(len(points), dtype=bool)
        else:
            relative_points = points - self._center
            rays = relative_points - camera
            distances = np.linalg.norm(rays, axis=1)
            directions = np.divide(
                rays, distances[:, None], out=np.zeros_like(rays),
                where=distances[:, None] > 0.0)
            closest_t = -(directions @ camera)
            closest = camera + np.maximum(closest_t, 0.0)[:, None] * directions
            blocked = (closest_t > 0.0) & (closest_t < distances - 1e-3)
            blocked &= np.einsum('ij,ij->i', closest, closest) < radius ** 2
            visible = ~blocked

        self.mesh.points = points[visible]
        self.label_array.Initialize()
        for label in np.asarray(self._labels, dtype=object)[visible]:
            self.label_array.InsertNextValue(str(label))
        self.label_array.Modified()
        self.mesh.Modified()

    def remove(self, plotter):
        self._camera.RemoveObserver(self._observer)
        plotter.remove_actor(self.actor, reset_camera=False)


def add_lunar_annotations(plotter, dem, exaggeration=1.0, lola_north=None,
                          region=None, center=None, half=None, lon_half=None,
                          relative_origin=(0.0, 0.0, 0.0), kinds=None,
                          lola_south=None):
    """Add labels for named maria, craters, and the Apollo 11 landing site."""
    points = []
    labels = []
    for latitude, longitude, kind, name in LUNAR_FEATURES:
        if kinds is not None and kind not in kinds:
            continue
        if center is not None:
            delta_lon = (longitude - center[1] + 180.0) % 360.0 - 180.0
            if abs(latitude - center[0]) > half or abs(delta_lon) > lon_half:
                continue

        height = float(height_at_sources(
            dem, region, lola_north, latitude, longitude,
            target_ppd=region[3] if region is not None else None,
            lola_south=lola_south))
        if not np.isfinite(height):
            continue
        point = to_xyz(latitude, longitude, R_MOON + exaggeration * height + 0.2)
        points.append(point - relative_origin)
        labels.append(tr(f'lunar_{kind}_annotation', name=name))

    if not points:
        return None
    relative_origin = np.asarray(relative_origin)
    occlusion_radius = R_MOON + max(
        20.0, float(np.nanmax(dem)) * exaggeration)
    return OcclusionLabels(
        plotter, lambda: np.asarray(points), labels,
        center=-relative_origin, radius=occlusion_radius,
        name='moon_annotations', font_size=11, text_color='#f8e7b0',
    )
