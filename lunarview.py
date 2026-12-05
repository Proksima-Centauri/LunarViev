"""LunarView: eksploracja powierzchni Księżyca w widoku pierwszoosobowym.

Kamera jest ~2 m nad terenem; lokalne łaty używają SLDEM2015 i polarnych modeli LOLA.
"""
import time

import numpy as np
import pyvista as pv

from annotations import add_lunar_annotations
from controls import Keys, run
from globe import R_MOON
from i18n import tr
from sldem import load_dem_region
from shadows import setup_solar_lighting
from stars import add_stars
from terrain import (height_at_sources, local_frame, surface_patch, to_xyz)
from sun import AU_KM, SUN_DIRECTION, add_sun, normalize_sun_direction

EYE = 0.002                 # wysokość oczu nad gruntem [km] = 2 m
PATCH_HALF = 0.25           # zapas wokół lokalnego horyzontu przy natywnej rozdzielczości
FALLBACK_PATCH_HALF = 4.0
WALK = 0.010                # prędkość marszu [km/s] = 10 m/s (kółko myszy / +/- zmienia)
SPRINT = 5.0                # mnożnik przy Shift
MOUSE = 0.12                # czułość rozglądania [°/piksel]
R_STARS, NEAR, FAR = 500.0, 0.0005, 1300.0
def walk(dem, lat, lon, star_catalog=None, data_folder=None, lola_north=None,
         sun_direction=None, annotate_stars=False, annotate_constellations=False,
         constellation_lines=False, annotate_maria=False, annotate_craters=False,
         annotate_landing_sites=False, lola_south=None):
    """Spacer od punktu (lat, lon) [°]. Zwraca 'globe' (Esc) albo 'quit' (zamknięcie okna)."""
    pv.set_plot_theme('dark')
    p = pv.Plotter(window_size=(1280, 800), title=tr('lunar_title'),
                   lighting='none')
    p.set_background('#000000')
    lo, hi = np.percentile(dem, [1, 99])
    cam = p.camera
    cam.SetViewAngle(75)

    s = dict(lat=float(lat), lon=float(lon), yaw=0.0, pitch=0.0, speed=WALK, h=0.0,
             origin=None, center=None, region=None,
             patch_half=PATCH_HALF if data_folder else FALLBACK_PATCH_HALF,
             drag=False, last=(0, 0), hud_t=0.0, sun_visual=None,
             annotation_actor=None)
    lunar_kinds = {
        kind for kind, enabled in (
            ('mare', annotate_maria), ('crater', annotate_craters),
            ('site', annotate_landing_sites),
        ) if enabled
    }

    sun = normalize_sun_direction(SUN_DIRECTION if sun_direction is None else sun_direction)
    setup_solar_lighting(p, sun)

    def rebuild():
        """Nowa łata terenu wyśrodkowana na graczu; początek układu = punkt na powierzchni."""
        s['origin'] = to_xyz(s['lat'], s['lon'], R_MOON)
        s['center'] = (s['lat'], s['lon'])
        if abs(s['lat']) + s['patch_half'] >= 90.0:
            lon_half = 179.0
        else:
            lon_half = min(s['patch_half'] /
                           max(np.cos(np.radians(s['lat'])), 0.05), 179.0)
        if data_folder:
            level = 0
            region = load_dem_region(data_folder, s['lat'], s['lon'],
                                     s['patch_half'], lon_half, level=level)
            samples, _, _, ppd = region
            sampler = lambda _dem, la, lo: height_at_region(region, la, lo)
            s['region'] = region
        else:
            samples = dem
            ppd = samples.shape[1] / 360.0
            region = None
        sampler = lambda _dem, la, lo: height_at_sources(
            dem, region, lola_north, la, lo, target_ppd=ppd,
            lola_south=lola_south)
        mesh = surface_patch(samples, s['lat'], s['lon'], s['patch_half'], s['origin'],
                             ppd=ppd, height_sampler=sampler, lon_half=lon_half)
        p.add_mesh(mesh, scalars='h', cmap='gray', clim=(lo, hi), smooth_shading=True,
                   ambient=0.0, diffuse=1.0, specular=0.0, show_scalar_bar=False,
                   name='terrain', reset_camera=False)
        if s['annotation_actor'] is not None:
            s['annotation_actor'].remove(p)
        if lunar_kinds:
            s['annotation_actor'] = add_lunar_annotations(
                p, dem, lola_north=lola_north, region=region,
                lola_south=lola_south,
                center=(s['lat'], s['lon']), half=s['patch_half'], lon_half=lon_half,
                relative_origin=s['origin'], kinds=lunar_kinds)
        sun_position = sun * AU_KM - s['origin']
        if s['sun_visual'] is None:
            s['sun_visual'] = add_sun(
                p, sun_position, name='walk_sun', visual_distance=1000.0)
        else:
            s['sun_visual'].set_position(sun_position)

    def ground_height(lat, lon):
        value = float(height_at_sources(
            dem, s['region'], lola_north, lat, lon, lola_south=lola_south))
        if not np.isfinite(value):
            raise ValueError(f'No terrain height available at ({lat:g}, {lon:g})')
        return value

    def place_camera():
        la, lo_ = s['lat'], s['lon']
        s['h'] = ground_height(la, lo_)                     # kamera podąża za rzeczywistym terenem
        up, east, north = local_frame(la, lo_)
        yaw, pit = np.radians(s['yaw']), np.radians(s['pitch'])
        fwd = np.cos(pit) * (np.cos(yaw) * north + np.sin(yaw) * east) + np.sin(pit) * up
        loc = to_xyz(la, lo_, R_MOON + s['h'] + EYE) - s['origin']
        cam.SetPosition(*loc)
        cam.SetFocalPoint(*(loc + fwd))
        cam.SetViewUp(*up)
        cam.SetClippingRange(NEAR, FAR)

    rebuild()
    place_camera()
    if star_catalog:
        add_stars(p, star_catalog, R_STARS,
                  annotate_stars=annotate_stars,
                  annotate_constellations=annotate_constellations,
                  constellation_lines=constellation_lines,
                  moon_center=-s['origin'],
                  moon_radius=R_MOON + max(20.0, float(np.nanmax(dem))))
    p.add_text(tr('lunar_help'), position='lower_left', font_size=9, color='#8a9099')

    keys = Keys(p)
    it = p.iren.interactor

    def on_press(*_):
        s['drag'] = True
        s['last'] = it.GetEventPosition()

    def on_release(*_):
        s['drag'] = False

    def on_move(*_):
        if not s['drag']:
            return
        x, y = it.GetEventPosition()
        lx, ly = s['last']
        s['last'] = (x, y)
        s['yaw'] = (s['yaw'] + (x - lx) * MOUSE) % 360.0
        s['pitch'] = float(np.clip(s['pitch'] + (y - ly) * MOUSE, -89.0, 89.0))

    def faster(f):
        s['speed'] = float(np.clip(s['speed'] * f, 0.0005, 2.0))

    it.AddObserver('LeftButtonPressEvent', on_press)
    it.AddObserver('LeftButtonReleaseEvent', on_release)
    it.AddObserver('MouseMoveEvent', on_move)
    it.AddObserver('MouseWheelForwardEvent', lambda *_: faster(1.25))
    it.AddObserver('MouseWheelBackwardEvent', lambda *_: faster(0.8))

    def update(dt, keys):
        for k in keys.take():
            if k in ('plus', 'equal', 'kp_add'):
                faster(1.5)
            elif k in ('minus', 'kp_subtract'):
                faster(1 / 1.5)
            elif k == 'r':
                s['yaw'] = 0.0
                s['pitch'] = 0.0
            elif k == 'escape':
                keys.escape = True
                keys.alive = False

        # rozglądanie strzałkami (dla touchpadów)
        s['yaw'] = (s['yaw'] + (float(keys('right')) - float(keys('left'))) * 90.0 * dt) % 360.0
        s['pitch'] = float(np.clip(s['pitch'] + (float(keys('up')) - float(keys('down'))) * 60.0 * dt,
                                   -89.0, 89.0))

        f = float(keys('w')) - float(keys('s'))
        r = float(keys('d')) - float(keys('a'))
        mult = SPRINT if keys('shift_l', 'shift_r') else 1.0
        if f or r:
            yaw = np.radians(s['yaw'])
            mv = f * np.array([np.cos(yaw), np.sin(yaw)]) + r * np.array([-np.sin(yaw), np.cos(yaw)])
            mv *= s['speed'] * mult * dt / np.linalg.norm(mv)       # [km] na północ, na wschód
            radius = R_MOON + s['h']
            s['lat'] = float(np.clip(s['lat'] + np.degrees(mv[0] / radius), -89.5, 89.5))
            s['lon'] = (s['lon'] + np.degrees(mv[1] / (radius * np.cos(np.radians(s['lat']))))) % 360.0

            c = np.dot(local_frame(s['lat'], s['lon'])[0], local_frame(*s['center'])[0])
            if np.degrees(np.arccos(np.clip(c, -1.0, 1.0))) > s['patch_half'] * 0.4:
                rebuild()

        place_camera()

        s['hud_t'] += dt
        if s['hud_t'] > 0.2:
            s['hud_t'] = 0.0
            p.add_text(tr('walk_hud', lat=s['lat'], lon=s['lon'],
                          height=s['h'] * 1000, speed=s['speed'] * mult * 1000),
                       position='upper_left', font_size=10, color='#c0c4ca', name='hud')

    run(p, keys, update)
    return 'globe' if keys.escape else 'quit'
