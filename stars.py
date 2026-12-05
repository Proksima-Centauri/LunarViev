"""Tło gwiazd z katalogu HYG v4.1 (rzeczywiste RA/Dec, jasności, typy widmowe)."""
import csv

import numpy as np
import pyvista as pv
from vtkmodules.vtkRenderingCore import vtkRenderer

from annotations import OcclusionLabels
from globe import R_MOON
from i18n import tr

OBLIQUITY = np.radians(23.4393)     # nachylenie ekliptyki: oś Księżyca ≈ biegun ekliptyki (±1,5°)

# Przybliżone kolory klas widmowych (RGB)
SPECT_RGB = {'O': (155, 176, 255), 'B': (170, 191, 255), 'A': (202, 215, 255),
             'F': (248, 247, 255), 'G': (255, 244, 234), 'K': (255, 210, 161),
             'M': (255, 204, 111)}
CI_TO_CLASS = [(-0.2, 'O'), (0.0, 'B'), (0.3, 'A'), (0.58, 'F'), (0.81, 'G'), (1.4, 'K')]
CONSTELLATION_NAMES = {
    'And': 'Andromeda', 'Ant': 'Antlia', 'Aps': 'Apus', 'Aqr': 'Aquarius',
    'Aql': 'Aquila', 'Ara': 'Ara', 'Ari': 'Aries', 'Aur': 'Auriga',
    'Boo': 'Boötes', 'Cae': 'Caelum', 'Cam': 'Camelopardalis', 'Cnc': 'Cancer',
    'CVn': 'Canes Venatici', 'CMa': 'Canis Major', 'CMi': 'Canis Minor',
    'Cap': 'Capricornus', 'Car': 'Carina', 'Cas': 'Cassiopeia',
    'Cen': 'Centaurus', 'Cep': 'Cepheus', 'Cet': 'Cetus', 'Cha': 'Chamaeleon',
    'Cir': 'Circinus', 'Col': 'Columba', 'Com': 'Coma Berenices',
    'CrA': 'Corona Australis', 'CrB': 'Corona Borealis', 'Crv': 'Corvus',
    'Crt': 'Crater', 'Cru': 'Crux', 'Cyg': 'Cygnus', 'Del': 'Delphinus',
    'Dor': 'Dorado', 'Dra': 'Draco', 'Equ': 'Equuleus', 'Eri': 'Eridanus',
    'For': 'Fornax', 'Gem': 'Gemini', 'Gru': 'Grus', 'Her': 'Hercules',
    'Hor': 'Horologium', 'Hya': 'Hydra', 'Hyi': 'Hydrus', 'Ind': 'Indus',
    'Lac': 'Lacerta', 'Leo': 'Leo', 'LMi': 'Leo Minor', 'Lep': 'Lepus',
    'Lib': 'Libra', 'Lup': 'Lupus', 'Lyn': 'Lynx', 'Lyr': 'Lyra',
    'Men': 'Mensa', 'Mic': 'Microscopium', 'Mon': 'Monoceros', 'Mus': 'Musca',
    'Nor': 'Norma', 'Oct': 'Octans', 'Oph': 'Ophiuchus', 'Ori': 'Orion',
    'Pav': 'Pavo', 'Peg': 'Pegasus', 'Per': 'Perseus', 'Phe': 'Phoenix',
    'Pic': 'Pictor', 'Psc': 'Pisces', 'PsA': 'Piscis Austrinus',
    'Pup': 'Puppis', 'Pyx': 'Pyxis', 'Ret': 'Reticulum', 'Sge': 'Sagitta',
    'Sgr': 'Sagittarius', 'Sco': 'Scorpius', 'Scl': 'Sculptor', 'Sct': 'Scutum',
    'Ser': 'Serpens', 'Sex': 'Sextans', 'Tau': 'Taurus', 'Tel': 'Telescopium',
    'Tri': 'Triangulum', 'TrA': 'Triangulum Australe', 'Tuc': 'Tucana',
    'UMa': 'Ursa Major', 'UMi': 'Ursa Minor', 'Vel': 'Vela', 'Vir': 'Virgo',
    'Vol': 'Volans', 'Vul': 'Vulpecula',
}
CONSTELLATION_STICKS = {
    'Andromeda': (('Alpheratz', 'Mirach'), ('Mirach', 'Almach')),
    'Aquila': (('Alshain', 'Altair'), ('Altair', 'Tarazed')),
    'Canis Major': (('Mirzam', 'Sirius'), ('Sirius', 'Muliphein'),
                    ('Muliphein', 'Wezen'), ('Wezen', 'Adhara'), ('Wezen', 'Aludra')),
    'Canis Minor': (('Procyon', 'Gomeisa'),),
    'Cassiopeia': (('Caph', 'Schedar'), ('Schedar', 'Ruchbah'),
                   ('Ruchbah', 'Segin')),
    'Crux': (('Gacrux', 'Acrux'), ('Acrux', 'Mimosa'), ('Mimosa', 'Ginan'),
             ('Ginan', 'Imai'), ('Imai', 'Gacrux')),
    'Cygnus': (('Gienah', 'Sadr'), ('Sadr', 'Deneb'), ('Sadr', 'Fawaris'),
               ('Fawaris', 'Albireo')),
    'Gemini': (('Castor', 'Pollux'), ('Pollux', 'Alhena'), ('Castor', 'Mebsuta'),
               ('Mebsuta', 'Mekbuda'), ('Mekbuda', 'Wasat'), ('Wasat', 'Tejat')),
    'Leo': (('Regulus', 'Algieba'), ('Algieba', 'Adhafera'), ('Algieba', 'Zosma'),
            ('Zosma', 'Chertan'), ('Chertan', 'Denebola'), ('Zosma', 'Denebola')),
    'Lyra': (('Vega', 'Sheliak'), ('Sheliak', 'Sulafat'), ('Sulafat', 'Vega')),
    'Orion': (('Betelgeuse', 'Bellatrix'), ('Betelgeuse', 'Alnitak'),
              ('Bellatrix', 'Mintaka'), ('Alnitak', 'Alnilam'),
              ('Alnilam', 'Mintaka'), ('Alnitak', 'Saiph'),
              ('Mintaka', 'Rigel'), ('Saiph', 'Rigel')),
    'Pegasus': (('Markab', 'Scheat'), ('Scheat', 'Alpheratz'),
                ('Alpheratz', 'Algenib'), ('Algenib', 'Markab'),
                ('Markab', 'Enif')),
    'Perseus': (('Mirfak', 'Algol'), ('Algol', 'Atik')),
    'Sagittarius': (('Kaus Borealis', 'Kaus Media'), ('Kaus Media', 'Kaus Australis'),
                    ('Kaus Media', 'Nunki'), ('Nunki', 'Ascella'), ('Kaus Borealis', 'Alnasl')),
    'Scorpius': (('Acrab', 'Dschubba'), ('Dschubba', 'Antares'),
                 ('Antares', 'Sargas'), ('Sargas', 'Shaula'), ('Shaula', 'Lesath')),
    'Taurus': (('Elnath', 'Aldebaran'), ('Aldebaran', 'Ain')),
    'Ursa Major': (('Dubhe', 'Merak'), ('Merak', 'Phecda'), ('Phecda', 'Megrez'),
                   ('Megrez', 'Dubhe'), ('Megrez', 'Alioth'), ('Alioth', 'Mizar'),
                   ('Mizar', 'Alkaid')),
    'Virgo': (('Vindemiatrix', 'Porrima'), ('Porrima', 'Spica'), ('Porrima', 'Heze')),
}


def _float(s, default=np.nan):
    try:
        return float(s)
    except (TypeError, ValueError):
        return default


def _spect_class(spect, ci):
    c = (spect or '').strip()[:1].upper()
    if c in SPECT_RGB:
        return c
    if not np.isnan(ci):                         # brak typu widmowego -> indeks barwy B-V
        for limit, cls in CI_TO_CLASS:
            if ci < limit:
                return cls
        return 'M'
    return 'F'


def load_stars(path, count=10000, include_annotations=False):
    """Load star directions and colors, optionally including bright-star labels."""
    rows = []
    with open(path, newline='', encoding='utf-8', errors='ignore') as f:
        for r in csv.DictReader(f):
            if r.get('proper') == 'Sol' or _float(r.get('dist'), 0) == 0:
                continue                         # pomijamy Słońce
            mag = _float(r.get('mag'))
            if np.isnan(mag):
                continue
            rows.append((mag, _float(r['ra']), _float(r['dec']),
                         _spect_class(r.get('spect'), _float(r.get('ci'))),
                         (r.get('proper') or '').strip(), (r.get('con') or '').strip()))
    rows.sort(key=lambda t: t[0])
    rows = rows[:count]

    mag = np.array([t[0] for t in rows], np.float32)
    ra = np.radians(np.array([t[1] for t in rows]) * 15.0)    # RA w godzinach
    dec = np.radians(np.array([t[2] for t in rows]))
    x, y, z = np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)
    ce, se = np.cos(OBLIQUITY), np.sin(OBLIQUITY)               # równikowy -> ekliptyczny
    dirs = np.column_stack([x, ce * y + se * z, -se * y + ce * z]).astype(np.float32)
    rgb = np.array([SPECT_RGB[t[3]] for t in rows], np.float32)
    if not include_annotations:
        return dirs, mag, rgb

    star_directions, star_labels = [], []
    constellation_directions, constellation_labels = [], []
    brightest_constellations = {}
    proper_directions = {}
    for index, row in enumerate(rows):
        magnitude, _, _, _, proper_name, constellation = row
        if proper_name:
            proper_directions.setdefault(proper_name, dirs[index])
        if proper_name and magnitude <= 2.0:
            star_directions.append(dirs[index])
            star_labels.append(tr('star_annotation', name=proper_name,
                                  magnitude=magnitude))
        if constellation and magnitude <= 2.0:
            brightest_constellations.setdefault(constellation, index)
    for abbreviation, index in sorted(brightest_constellations.items()):
        name = CONSTELLATION_NAMES.get(abbreviation, abbreviation)
        constellation_directions.append(dirs[index])
        constellation_labels.append(tr('constellation_annotation', name=name))

    line_edges = []
    for constellation, edges in CONSTELLATION_STICKS.items():
        for first, second in edges:
            if first in proper_directions and second in proper_directions:
                line_edges.append((proper_directions[first], proper_directions[second]))
    return (dirs, mag, rgb, np.asarray(star_directions).reshape(-1, 3), star_labels,
            np.asarray(constellation_directions).reshape(-1, 3), constellation_labels,
            np.asarray(line_edges).reshape(-1, 2, 3))


def _display_colors(rgb, mag):
    """Tone-map catalogue colors to subdued sRGB while preserving spectral hue."""
    srgb = np.asarray(rgb, dtype=np.float64) / 255.0
    linear = np.where(srgb <= 0.04045, srgb / 12.92,
                      ((srgb + 0.055) / 1.055) ** 2.4)
    luminance = linear @ np.array([0.2126, 0.7152, 0.0722])
    restrained = luminance[:, None] + 0.25 * (linear - luminance[:, None])

    relative_flux = 10.0 ** (-0.4 * (mag - np.min(mag)))
    exposure = 2.8 * relative_flux ** 0.4
    mapped = restrained * exposure[:, None]
    mapped /= 1.0 + mapped
    display = np.where(mapped <= 0.0031308, mapped * 12.92,
                       1.055 * mapped ** (1.0 / 2.4) - 0.055)
    return np.round(np.clip(display, 0.0, 1.0) * 255.0).astype(np.uint8), relative_flux


def _add_star_overlay(plotter, actor):
    """Draw stars after the scene while reusing its depth buffer."""
    window = plotter.render_window
    overlay = vtkRenderer()
    overlay.SetLayer(window.GetNumberOfLayers())
    overlay.SetViewport(plotter.renderer.GetViewport())
    overlay.SetActiveCamera(plotter.camera)
    overlay.SetBackgroundAlpha(0.0)
    overlay.SetPreserveColorBuffer(True)
    overlay.SetPreserveDepthBuffer(True)
    overlay.SetErase(False)
    overlay.SetInteractive(False)
    window.SetNumberOfLayers(overlay.GetLayer() + 1)
    window.AddRenderer(overlay)
    plotter.renderer.RemoveActor(actor)
    overlay.AddActor(actor)
    return overlay


def add_stars(plotter, path, radius, count=10000, annotate_stars=False,
              annotate_constellations=False, constellation_lines=False,
              moon_center=(0.0, 0.0, 0.0), moon_radius=R_MOON + 20.0):
    """Render the star catalogue as one camera-following Gaussian-splat actor."""
    include_annotations = (annotate_stars or annotate_constellations or constellation_lines)
    try:
        loaded = load_stars(path, count, include_annotations=include_annotations)
    except OSError as e:
        print(tr('stars_missing', error=e))
        return
    if include_annotations:
        (dirs, mag, rgb, star_directions, star_labels,
         constellation_directions, constellation_labels, line_edges) = loaded
    else:
        dirs, mag, rgb = loaded
        star_directions, star_labels = np.empty((0, 3)), []
        constellation_directions, constellation_labels = np.empty((0, 3)), []
        line_edges = np.empty((0, 2, 3))
    if not len(mag):
        print(tr('stars_empty'))
        return
    print(tr('stars_loaded', count=len(mag), low=mag.min(), high=mag.max()))

    colors, relative_flux = _display_colors(rgb, mag)
    diameter_pixels = 0.65 + 4.55 * relative_flux ** 0.30
    mesh = pv.PolyData(dirs * radius)
    mesh.point_data['star_rgb'] = colors
    mesh.point_data['star_radius'] = np.zeros(len(mag), dtype=np.float32)
    actor = plotter.add_mesh(
        mesh, style='points_gaussian', scalars='star_rgb', rgb=True,
        point_size=1.0, emissive=True, lighting=True,
        ambient=1.0, diffuse=0.0, specular=0.0,
        show_scalar_bar=False, reset_camera=False, pickable=False, name='stars',
    )
    actor.mapper.scale_array = 'star_radius'
    overlay = _add_star_overlay(plotter, actor)

    cam = plotter.camera
    state = {'radius': float(radius)}
    label_directions = []
    label_text = []
    if annotate_stars:
        label_directions.extend(star_directions)
        label_text.extend(star_labels)
    if annotate_constellations:
        label_directions.extend(constellation_directions)
        label_text.extend(constellation_labels)
    label_directions = np.asarray(label_directions).reshape(-1, 3)
    label_layer = None
    if len(label_text):
        label_layer = OcclusionLabels(
            plotter, lambda: label_directions * state['radius'] + cam.GetPosition(),
            label_text, center=moon_center, radius=moon_radius,
            name='star_annotations', font_size=12, text_color='#f4edcf',
        )
        plotter.renderer.RemoveActor(label_layer.actor)
        overlay.AddActor(label_layer.actor)
    line_actor = None
    if constellation_lines and len(line_edges):
        line_mesh = pv.PolyData(line_edges.reshape(-1, 3) * radius)
        edge_count = len(line_edges)
        lines = np.column_stack((
            np.full(edge_count, 2, dtype=np.int64),
            np.arange(edge_count, dtype=np.int64) * 2,
            np.arange(edge_count, dtype=np.int64) * 2 + 1,
        ))
        line_mesh.lines = lines.ravel()
        line_actor = plotter.add_mesh(
            line_mesh, color='#a9b5ce', line_width=1.25, opacity=0.65,
            reset_camera=False, render=False, name='constellation_lines',
        )
        plotter.renderer.RemoveActor(line_actor)
        overlay.AddActor(line_actor)

    def follow(*_):
        actor.SetPosition(cam.GetPosition())
        if line_actor is not None:
            line_actor.SetPosition(cam.GetPosition())

    def update_sizes(*_):
        height = max(int(plotter.window_size[1]), 1)
        pixel_world = (
            2.0 * state['radius'] * np.tan(np.radians(cam.GetViewAngle()) / 2.0) / height
        )
        mesh.point_data['star_radius'] = (
            diameter_pixels * pixel_world / 2.0
        ).astype(np.float32)
        actor.mapper.Modified()

    cam.AddObserver('ModifiedEvent', follow)
    plotter.ren_win.AddObserver('WindowResizeEvent', update_sizes)
    follow()
    update_sizes()

    def set_radius(r):
        """Adjust the star sphere radius without changing apparent pixel sizes."""
        state['radius'] = float(r)
        mesh.points = dirs * state['radius']
        follow()
        if label_layer is not None:
            label_layer.update()
        update_sizes()

    return set_radius
