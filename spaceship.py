"""Swobodny lot nad terenem SLDEM2015 i polarnymi modelami LOLA."""
import numpy as np
import pyvista as pv
from vtkmodules.vtkCommonMath import vtkMatrix4x4

from annotations import add_lunar_annotations
from controls import Keys, run
from engine_effects import EngineEffects
from globe import R_MOON
from i18n import tr
from sldem import NATIVE_PPD, load_dem_region
from ship_workshop import SHIP_SCALE, build_ship, load_ship_design
from shadows import setup_solar_lighting
from stars import add_stars
from terrain import (height_at_sources, local_frame, surface_patch, to_xyz,
                     xyz_to_latlon)
from sun import AU_KM, SUN_DIRECTION, add_sun, normalize_sun_direction

INITIAL_ALTITUDE = 100.0   # km
INITIAL_SPEED = 1.0        # km/s
SPRINT = 10.0
MOUSE = 0.12
R_STARS = 100_000.0
NEAR = 0.01
GROUND_CLEARANCE = 0.01   # km; keep the camera just above the sampled terrain
SUN_LIGHT_INTENSITY = 0.84
FILL_LIGHT_INTENSITY = 0.16
CHASE_DISTANCE = 0.02343
CHASE_HEIGHT = 0.00586


def _ship_transform(position, right, view_up, forward, center, part_position):
    """Transform the model's local axes and units into the lunar world."""
    matrix = vtkMatrix4x4()
    axes = (forward, -right, view_up)
    for column, axis in enumerate(axes):
        for row in range(3):
            matrix.SetElement(row, column, float(axis[row]) * SHIP_SCALE)

    local_origin = np.asarray(part_position) - center
    translation = position + SHIP_SCALE * sum(
        (axis * local_origin[i] for i, axis in enumerate(axes)), np.zeros(3))
    for row in range(3):
        matrix.SetElement(row, 3, float(translation[row]))
    return matrix


def fly(dem, lat=0.0, lon=0.0, star_catalog=None, altitude=INITIAL_ALTITUDE,
        data_folder=None, lola_north=None, sun_direction=None, annotate_stars=False,
        annotate_constellations=False, constellation_lines=False, annotate_maria=False,
        annotate_craters=False, annotate_landing_sites=False, lola_south=None):
    """Swobodny lot nad Księżycem. Esc wraca do globusa, zamknięcie okna kończy program."""
    pv.set_plot_theme('dark')
    p = pv.Plotter(window_size=(1280, 800), title=tr('spaceship_title'),
                   lighting='none')
    p.set_background('#000000')

    ship_design = load_ship_design()
    ship_parts, ship_center, main_nozzles, rcs_nozzles = build_ship(ship_design)
    ship_actors = [
        p.add_mesh(
            mesh, color=color, smooth_shading=True,
            ambient=0.28, diffuse=0.72, specular=0.2, show_scalar_bar=False,
            name=f'ship_part_{index}', reset_camera=False)
        for index, (mesh, _part_position, color) in enumerate(ship_parts)
    ]
    engine_effects = EngineEffects(
        p, ship_center, SHIP_SCALE, main_nozzles, rcs_nozzles)

    lo, hi = np.percentile(dem, [1, 99])

    sun = normalize_sun_direction(SUN_DIRECTION if sun_direction is None else sun_direction)
    # Keep the combined daylight and camera fill at or below full intensity.
    setup_solar_lighting(p, sun, intensity=SUN_LIGHT_INTENSITY)
    p.add_light(pv.Light(light_type='headlight', intensity=FILL_LIGHT_INTENSITY))
    sun_visual = add_sun(p, sun * AU_KM, occluder_radius=R_MOON)

    up0, east0, north0 = local_frame(lat, lon)
    spawn_height = float(height_at_sources(
        dem, None, lola_north, lat, lon, lola_south=lola_south))
    if not np.isfinite(spawn_height):
        raise ValueError(f'No terrain height available at SpaceShip spawn ({lat:g}, {lon:g})')
    ground_radius = R_MOON + spawn_height + GROUND_CLEARANCE
    spawn_radius = max(R_MOON + altitude, ground_radius)
    state = {
        'position': to_xyz(lat, lon, spawn_radius),
        'yaw': 0.0,
        'pitch': 0.0,
        'speed': INITIAL_SPEED,
        'drag': False,
        'last': (0, 0),
        'hud_t': 0.0,
    }
    cam = p.camera
    cam.SetViewAngle(75)

    def orientation():
        yaw, pitch = np.radians([state['yaw'], state['pitch']])
        up0, east0, north0 = local_frame(*xyz_to_latlon(state['position']))
        heading = np.cos(yaw) * north0 + np.sin(yaw) * east0
        forward = np.cos(pitch) * heading + np.sin(pitch) * up0
        right = np.cross(forward, up0)
        right /= np.linalg.norm(right)
        view_up = np.cross(right, forward)
        return forward, right, view_up

    def reset_to_illuminated_side():
        reset_lat, reset_lon = xyz_to_latlon(sun)
        reset_radius = R_MOON + ground_height(reset_lat, reset_lon) + INITIAL_ALTITUDE
        state['position'] = to_xyz(reset_lat, reset_lon, reset_radius)
        state['yaw'] = 0.0
        state['pitch'] = 0.0

    def place_camera():
        pos = state['position']
        forward, right, view_up = orientation()
        camera_pos = pos - forward * CHASE_DISTANCE + view_up * CHASE_HEIGHT
        camera_lat, camera_lon = xyz_to_latlon(camera_pos)
        camera_min_radius = (R_MOON + ground_height(camera_lat, camera_lon)
                             + GROUND_CLEARANCE)
        if np.linalg.norm(camera_pos) < camera_min_radius:
            camera_pos *= camera_min_radius / np.linalg.norm(camera_pos)
        cam.SetPosition(*camera_pos)
        cam.SetFocalPoint(*pos)
        cam.SetViewUp(*view_up)
        cam.SetClippingRange(NEAR, max(R_STARS * 1.2, np.linalg.norm(pos) + 2 * R_MOON))
        for actor, (_mesh, part_position, _color) in zip(ship_actors, ship_parts):
            actor.SetUserMatrix(_ship_transform(
                pos, right, view_up, forward, ship_center, part_position))
        return forward, right, view_up

    detail = {'actor': None, 'center': None, 'half': None, 'level': None,
              'region': None, 'annotations': None}
    lunar_kinds = {
        kind for kind, enabled in (
            ('mare', annotate_maria), ('crater', annotate_craters),
            ('site', annotate_landing_sites),
        ) if enabled
    }

    def rebuild_detail(latitude, longitude, half, lon_half, level):
        origin = to_xyz(latitude, longitude, R_MOON)
        if data_folder:
            region = load_dem_region(data_folder, latitude, longitude, half, lon_half, level)
            samples, _, _, ppd = region
        else:
            region = None
            samples = dem
            ppd = samples.shape[1] / 360.0
            sampler = None

        if lola_north is not None or lola_south is not None:
            sampler = lambda _dem, la, lo: height_at_sources(
                dem, region, lola_north, la, lo, target_ppd=ppd,
                lola_south=lola_south)
        elif region is not None:
            sampler = lambda _dem, la, lo: height_at_sources(
                dem, region, None, la, lo, target_ppd=ppd)
        mesh = surface_patch(samples, latitude, longitude, half, origin,
                             ppd=ppd, height_sampler=sampler, lon_half=lon_half)
        if detail['actor'] is not None:
            p.remove_actor(detail['actor'], reset_camera=False)
        actor = p.add_mesh(mesh, scalars='h', cmap='gray', clim=(lo, hi),
                           smooth_shading=True, ambient=0.08, diffuse=0.92,
                           specular=0.0, show_scalar_bar=False,
                           name='spaceship_detail', reset_camera=False)
        actor.SetPosition(*origin)
        previous_level = detail['level']
        detail.update(actor=actor, center=(latitude, longitude), region=region,
                      half=half, level=level)
        if detail['annotations'] is not None:
            detail['annotations'].remove(p)
        if lunar_kinds:
            detail['annotations'] = add_lunar_annotations(
                p, dem, lola_north=lola_north, region=region,
                lola_south=lola_south,
                center=(latitude, longitude), half=half, lon_half=lon_half,
                kinds=lunar_kinds)
        if previous_level != level:
            native_ppd = NATIVE_PPD if data_folder else ppd
            print(f'[teren] LOD {ppd:g}/{native_ppd:g} px/°')

    def update_detail(force=False):
        pos = state['position']
        latitude, longitude = xyz_to_latlon(pos)
        surface_radius = R_MOON + ground_height(latitude, longitude)
        altitude_now = max(float(np.linalg.norm(pos) - surface_radius), GROUND_CLEARANCE)
        horizon = np.degrees(np.arccos(np.clip(R_MOON / (R_MOON + altitude_now), -1.0, 1.0)))
        half = min(90.0, max(0.25, horizon * 1.1 + 0.05))
        if abs(latitude) + half >= 90.0:
            lon_half = 179.0
        else:
            lon_half = min(179.0, half / max(np.cos(np.radians(latitude)), 0.05))

        if data_folder:
            if altitude_now <= 0.1:
                level = 0
            else:
                closest_lat = max(0.0, abs(latitude) - half)
                longitude_extent = 2.0 * lon_half * np.cos(np.radians(closest_lat))
                target_ppd = 1024.0 / max(2.0 * half, longitude_extent)
                level = int(np.clip(np.ceil(np.log2(NATIVE_PPD / target_ppd)), 0, 9))
        else:
            level = None

        rebuild = force or detail['actor'] is None or level != detail['level']
        if not rebuild:
            rebuild = abs(half - detail['half']) > max(0.1, detail['half'] * 0.2)
        if not rebuild:
            old_up = local_frame(*detail['center'])[0]
            new_up = local_frame(latitude, longitude)[0]
            angle = np.degrees(np.arccos(np.clip(np.dot(old_up, new_up), -1.0, 1.0)))
            rebuild = angle > detail['half'] * 0.35
        if rebuild:
            rebuild_detail(latitude, longitude, half, lon_half, level)

    def ground_height(latitude, longitude):
        value = float(height_at_sources(
            dem, detail['region'], lola_north, latitude, longitude,
            lola_south=lola_south))
        if not np.isfinite(value):
            raise ValueError(f'No terrain height available at ({latitude:g}, {longitude:g})')
        return value

    update_detail(force=True)
    start_lat, start_lon = xyz_to_latlon(state['position'])
    start_radius = R_MOON + ground_height(start_lat, start_lon) + GROUND_CLEARANCE
    if np.linalg.norm(state['position']) < start_radius:
        state['position'] = to_xyz(start_lat, start_lon, start_radius)
    update_detail()
    place_camera()
    if star_catalog:
        add_stars(p, star_catalog, R_STARS,
                  annotate_stars=annotate_stars,
                  annotate_constellations=annotate_constellations,
                  constellation_lines=constellation_lines,
                  moon_radius=R_MOON + max(20.0, float(np.nanmax(dem))))
    p.add_text(tr('spaceship_help'), position='lower_left', font_size=9, color='#8a9099')

    keys = Keys(p)
    it = p.iren.interactor

    def on_press(*_):
        state['drag'] = True
        state['last'] = it.GetEventPosition()

    def on_release(*_):
        state['drag'] = False

    def on_move(*_):
        if not state['drag']:
            return
        x, y = it.GetEventPosition()
        lx, ly = state['last']
        state['last'] = (x, y)
        state['yaw'] = (state['yaw'] + (x - lx) * MOUSE) % 360.0
        state['pitch'] = float(np.clip(state['pitch'] - (y - ly) * MOUSE, -89.0, 89.0))

    def change_speed(factor):
        state['speed'] = float(np.clip(state['speed'] * factor, 0.01, 1000.0))

    it.AddObserver('LeftButtonPressEvent', on_press)
    it.AddObserver('LeftButtonReleaseEvent', on_release)
    it.AddObserver('MouseMoveEvent', on_move)
    it.AddObserver('MouseWheelForwardEvent', lambda *_: change_speed(1.25))
    it.AddObserver('MouseWheelBackwardEvent', lambda *_: change_speed(0.8))

    def update(dt, keys):
        for key in keys.take():
            if key in ('plus', 'equal', 'kp_add'):
                change_speed(1.5)
            elif key in ('minus', 'kp_subtract'):
                change_speed(1 / 1.5)
            elif key == 'r':
                reset_to_illuminated_side()
            elif key == 'escape':
                keys.escape = True
                keys.alive = False

        forward, right, view_up = orientation()
        previous_position = state['position'].copy()
        movement = (
            (float(keys('w')) - float(keys('s'))) * forward
            + (float(keys('d')) - float(keys('a'))) * right
            + (float(keys('e')) - float(keys('q'))) * view_up
        )
        length = np.linalg.norm(movement)
        multiplier = SPRINT if keys('shift_l', 'shift_r') else 1.0
        if length:
            candidate = state['position'] + movement / length * state['speed'] * multiplier * dt
            distance = np.linalg.norm(candidate)
            if distance > 0.0:
                latitude, longitude = xyz_to_latlon(candidate)
                ground_radius = R_MOON + ground_height(latitude, longitude) + GROUND_CLEARANCE
                if distance < ground_radius:
                    candidate *= ground_radius / distance
            state['position'] = candidate

        ship_velocity = ((state['position'] - previous_position) / dt
                         if dt > 0.0 else np.zeros(3))
        update_detail()
        forward, right, view_up = place_camera()
        throttle = 1.0 if multiplier > 1.0 else 0.72
        engine_effects.update(
            dt, state['position'], right, view_up, forward, ship_velocity,
            {
                'main': throttle if keys('w') else 0.0,
                'reverse': throttle if keys('s') else 0.0,
                'left': throttle if keys('a') else 0.0,
                'right': throttle if keys('d') else 0.0,
                'up': throttle if keys('e') else 0.0,
                'down': throttle if keys('q') else 0.0,
            })
        state['hud_t'] += dt
        if state['hud_t'] >= 0.2:
            state['hud_t'] = 0.0
            pos = state['position']
            latitude, longitude = xyz_to_latlon(pos)
            altitude_now = np.linalg.norm(pos) - R_MOON
            p.add_text(tr('spaceship_hud', lat=latitude, lon=longitude,
                          altitude=altitude_now, speed=state['speed'] * multiplier),
                position='upper_left', font_size=10, color='#c0c4ca', name='hud')

    run(p, keys, update)
    return 'globe' if keys.escape else 'quit'
