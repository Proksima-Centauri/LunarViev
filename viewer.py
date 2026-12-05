"""Ciemny interfejs 3D: obrót, zoom (mysz i klawisze +/-), gwiazdy w tle."""
import time

import numpy as np
import pyvista as pv

from controls import _closed
from annotations import add_lunar_annotations
from globe import R_MOON, dem_surface, ideal_sphere, polar_caps
from i18n import tr
from lunar_texture import lunar_color_texture
from preferences import VIEW_MODES
from terrain import height_at_sources, surface_patch, to_xyz
from stars import add_stars
from sun import AU_KM, SUN_DIRECTION, add_sun, normalize_sun_direction

HOME_ANGLE = np.radians(25.0)
R_STARS = 20 * R_MOON                 # sfera gwiazd (podąża za kamerą)
ZOOM_MIN, ZOOM_MAX = 1.1 * R_MOON, 10 * R_MOON


def _home_camera(sun_direction):
    side = np.cross(sun_direction, (0.0, 0.0, 1.0))
    if np.linalg.norm(side) < 1e-12:
        side = np.cross(sun_direction, (1.0, 0.0, 0.0))
    side /= np.linalg.norm(side)
    direction = np.cos(HOME_ANGLE) * sun_direction + np.sin(HOME_ANGLE) * side
    return [tuple(direction * 3.2 * R_MOON), (0, 0, 0), (0, 0, 1)]


def _add_lola_polar_cap(plotter, dem, exaggeration, lola, hemisphere, texture=None,
                        cmap=None, clim=None):
    ppd = dem.shape[1] / 360.0
    lat_edge = hemisphere * (60.0 - 0.5 / ppd)
    lat0 = hemisphere * (90.0 + abs(lat_edge)) / 2.0
    half = (90.0 - abs(lat_edge)) / 2.0
    lon0 = 180.0 + 0.5 / ppd
    origin = to_xyz(lat0, lon0, R_MOON)
    mesh = surface_patch(
        dem, lat0, lon0, half, origin, ppd=ppd,
        height_sampler=lambda _dem, lat, lon: height_at_sources(
            dem, None, lola if hemisphere > 0 else None, lat, lon,
            target_ppd=ppd, lola_south=lola if hemisphere < 0 else None),
        lon_half=180.0, longitude_ppd=ppd, exaggeration=exaggeration,
        add_texture_coordinates=True,
    )
    render_options = ({'texture': texture} if texture is not None else
                      {'scalars': 'h', 'cmap': cmap, 'clim': clim})
    actor = plotter.add_mesh(mesh, **render_options, smooth_shading=True,
                             ambient=0.45, diffuse=0.55, specular=0.0,
                             show_scalar_bar=False,
                             name=f'LOLA_{"North" if hemisphere > 0 else "South"}')
    actor.SetPosition(*origin)


def show(dem, exaggeration=3.0, star_catalog=None, lola_north=None,
         sun_direction=None, annotate_stars=False, annotate_constellations=False,
         constellation_lines=False, annotate_maria=False, annotate_craters=False,
         annotate_landing_sites=False, lola_south=None,
         view_mode='texture_terrain'):
    if view_mode not in VIEW_MODES:
        raise ValueError(f'Unsupported lunar view mode: {view_mode}')
    pv.set_plot_theme('dark')
    has_lola = lola_north is not None or lola_south is not None
    title = tr('viewer_title' if has_lola else 'viewer_title_sldem')
    uses_texture = view_mode in ('texture_sphere', 'texture_terrain')
    texture = lunar_color_texture() if uses_texture else None
    p = pv.Plotter(window_size=(1280, 800), title=title, lighting='none')
    p.set_background('#000000')
    p.renderer.SetNearClippingPlaneTolerance(0.0005)

    if view_mode == 'texture_sphere':
        sphere = ideal_sphere()
        p.add_mesh(sphere, texture=texture, smooth_shading=True,
                   ambient=0.45, diffuse=0.55, specular=0.0, show_scalar_bar=False)
        del sphere
    else:
        surf = dem_surface(dem, exaggeration)
        lo, hi = np.percentile(dem, [1, 99])
        scalar_mode = view_mode in ('terrain_color', 'terrain_gray')
        cmap = 'terrain' if view_mode == 'terrain_color' else 'gray'
        if scalar_mode:
            p.add_mesh(
                surf, scalars=tr('height'), cmap=cmap, clim=(lo, hi),
                smooth_shading=True, ambient=0.45, diffuse=0.55, specular=0.0,
                scalar_bar_args=dict(
                    title=tr('height'), color='#9aa0a6', vertical=True,
                    position_x=0.04, position_y=0.25, height=0.5, width=0.04,
                ),
            )
        else:
            p.add_mesh(surf, texture=texture, smooth_shading=True,
                       ambient=0.45, diffuse=0.55, specular=0.0,
                       show_scalar_bar=False)
            p.add_scalar_bar(title=tr('height'), cmap='gray', clim=(lo, hi),
                             color='#9aa0a6', vertical=True,
                             position_x=0.04, position_y=0.25, height=0.5, width=0.04)
        caps = polar_caps()
        for hemisphere, lola in ((1, lola_north), (-1, lola_south)):
            if lola is not None:
                _add_lola_polar_cap(
                    p, dem, exaggeration, lola, hemisphere,
                    texture=texture if uses_texture else None,
                    cmap=cmap if scalar_mode else None,
                    clim=(lo, hi) if scalar_mode else None,
                )
                caps = caps[1:] if hemisphere > 0 else (
                    caps[:1] if lola_north is None else caps[1:])
        for cap in caps:
            if uses_texture:
                p.add_mesh(cap, texture=texture, smooth_shading=True, ambient=0.45,
                           diffuse=0.55, specular=0.0, show_scalar_bar=False)
            else:
                p.add_mesh(cap, color='#22252b', smooth_shading=True, ambient=0.45,
                           diffuse=0.55, specular=0.0)
        del surf

    # Full-scene headlight keeps the lunar globe visible without a day/night terminator.
    sun_direction = normalize_sun_direction(
        SUN_DIRECTION if sun_direction is None else sun_direction)
    home_camera = _home_camera(sun_direction)
    sun_position = sun_direction * AU_KM
    p.add_light(pv.Light(light_type='headlight', intensity=1.0))
    sun_visual = add_sun(p, sun_position, occluder_radius=R_MOON)

    p.add_text(tr('viewer_help'), position='lower_left', font_size=9, color='#8a9099')
    if view_mode == 'texture_sphere':
        data_label = tr('viewer_texture_sphere')
        relief_label = ''
    else:
        data_label = tr('viewer_data_lola' if has_lola else 'viewer_data_sldem')
        relief_label = f' · {tr("viewer_exaggeration", value=exaggeration)}'
    p.add_text(f'{data_label}{relief_label}',
               position='upper_left',
               font_size=10, color='#c0c4ca')
    p.camera_position = home_camera
    annotation_exaggeration = 0.0 if view_mode == 'texture_sphere' else exaggeration
    annotation_radius = R_MOON + (
        0.4 if view_mode == 'texture_sphere'
        else max(20.0, float(np.nanmax(dem)) * exaggeration))
    if star_catalog:
        add_stars(p, star_catalog, R_STARS,
                  annotate_stars=annotate_stars,
                  annotate_constellations=annotate_constellations,
                  constellation_lines=constellation_lines,
                  moon_radius=annotation_radius)
    lunar_kinds = {
        kind for kind, enabled in (
            ('mare', annotate_maria), ('crater', annotate_craters),
            ('site', annotate_landing_sites),
        ) if enabled
    }
    if lunar_kinds:
        add_lunar_annotations(p, dem, annotation_exaggeration, lola_north=lola_north,
                              lola_south=lola_south,
                              kinds=lunar_kinds)

    # Domyślne skróty VTK ('r' = reset do wszystkich obiektów, 'w', 'e'...) objęłyby gwiazdy
    p.iren.interactor.RemoveObservers('CharEvent')
    requested_mode = {'value': None}

    def leave(mode):
        requested_mode['value'] = mode

    p.add_key_event('l', lambda: leave('lunarview'))
    p.add_key_event('s', lambda: leave('spaceship'))
    p.add_key_event('q', lambda: leave(None))
    p.add_key_event('Escape', lambda: leave(None))

    def home():
        p.camera_position = home_camera
        p.renderer.ResetCameraClippingRange()
        p.render()

    def zoom(f):
        cam = p.camera
        d = cam.GetDistance()
        cam.Dolly(d / np.clip(d / f, ZOOM_MIN, ZOOM_MAX))
        p.renderer.ResetCameraClippingRange()
        p.render()

    for key in ('plus', 'minus', 'equal', 'KP_Add', 'KP_Subtract', 'r'):
        try:
            p.clear_events_for_key(key)
        except (KeyError, ValueError):
            pass
    for key in ('plus', 'equal', 'KP_Add'):
        p.add_key_event(key, lambda: zoom(1.25))
    for key in ('minus', 'KP_Subtract'):
        p.add_key_event(key, lambda: zoom(0.8))
    p.add_key_event('r', home)
    p.show(interactive_update=True, auto_close=False)
    p.iren.interactor.RemoveObservers('CharEvent')
    interval = 1.0 / 60.0
    while requested_mode['value'] is None and not _closed(p):
        started = time.perf_counter()
        try:
            p.update(stime=1, force_redraw=True)
        except (AttributeError, RuntimeError):
            break
        remaining = interval - (time.perf_counter() - started)
        if remaining > 0:
            time.sleep(remaining)
    p.close()
    return requested_mode['value']
