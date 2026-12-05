"""Wizualizator 3D Księżyca z danych NASA SLDEM2015."""
import argparse
import math
import os
import sys

from i18n import set_language, tr
from lunarview import walk
from lola import LolaNorth, LolaSouth
from preferences import VIEW_MODES, choose_start, get_sun_direction, load_settings
from progress import Spinner
from sldem import load_dem
from spaceship import fly
from viewer import show

DEFAULT_DATA = '/home/jozef/Documents/LunarData/SLDEM2015/'
DEFAULT_LOLA_NORTH = '/home/jozef/Documents/LunarData/LOLA/Polar/North/LDEM_60N_60MPP_ADJ.TIF'
DEFAULT_LOLA_SOUTH = '/home/jozef/Documents/LunarData/LOLA/Polar/South/LDEM_60S_60MPP_ADJ.TIF'
DEFAULT_STARS = '/home/jozef/Downloads/moon_viewer (2)/data/catalogs/hyg_v41.csv'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', default=DEFAULT_DATA, help='katalog z kafelkami JP2')
    ap.add_argument('--level', type=int, default=None, choices=range(4, 10),
                    help='poziom 4 (max) do 9 (min); domyślnie z ustawień')
    ap.add_argument('--exag', type=float, default=None,
                    help='przewyższenie rzeźby (1 = rzeczywiste; domyślnie z ustawień)')
    ap.add_argument('--stars', default=DEFAULT_STARS, help='katalog gwiazd HYG v4.1 (CSV)')
    ap.add_argument('--no-cache', action='store_true', help='nie używaj pamięci podręcznej .npy')
    ap.add_argument('--lola-north', default=DEFAULT_LOLA_NORTH,
                    help='GeoTIFF LOLA North (projekcja stereograficzna Księżyca)')
    ap.add_argument('--lola-south', default=DEFAULT_LOLA_SOUTH,
                    help='GeoTIFF LOLA South (projekcja stereograficzna Księżyca)')
    ap.add_argument('--mode', choices=('globe', 'lunarview', 'spaceship'), default=None,
                    help='tryb startowy; pomija menu terminalowe')
    ap.add_argument('--view', choices=VIEW_MODES, default=None,
                    help='widok globusa; domyślnie z ustawień')
    ap.add_argument('--lat', type=float, default=None,
                    help='szerokość geograficzna punktu startu [°] (domyślnie z ustawień)')
    ap.add_argument('--lon', type=float, default=None,
                    help='długość geograficzna punktu startu [°] (domyślnie z ustawień)')
    ap.add_argument('--altitude', type=float, default=None,
                    help='wysokość startowa Spaceship [km] (domyślnie z ustawień)')
    a = ap.parse_args()
    interactive = sys.stdin.isatty()
    settings = load_settings()
    set_language(settings['language'])
    if a.mode is None:
        a.mode = choose_start(settings) if interactive else 'globe'
    a.level = settings['level'] if a.level is None else a.level
    a.view = settings['view_mode'] if a.view is None else a.view
    a.exag = settings['exag'] if a.exag is None else a.exag
    a.lat = settings['lat'] if a.lat is None else a.lat
    a.lon = settings['lon'] if a.lon is None else a.lon
    a.altitude = settings['altitude'] if a.altitude is None else a.altitude
    if not math.isfinite(a.exag) or a.exag < 0.0:
        ap.error('--exag musi być skończoną, nieujemną wartością')

    if not math.isfinite(a.lat) or not -90.0 <= a.lat <= 90.0:
        ap.error('--lat musi być skończoną wartością z zakresu -90..90')
    if not math.isfinite(a.lon):
        ap.error('--lon musi być skończoną wartością')
    if not math.isfinite(a.altitude) or a.altitude < 0.0:
        ap.error('--altitude musi być skończoną, nieujemną wartością')
    sun_direction = get_sun_direction(settings)

    cache = None if a.no_cache else os.path.expanduser('~/.cache/moon_viewer')
    ppd = 512 // 2 ** a.level
    with Spinner(tr('loading_dem', ppd=ppd), tr('dem_ready', ppd=ppd)) as progress:
        dem = load_dem(a.data, a.level, cache, progress=progress.update)
    annotation_options = {
        key: settings[key]
        for key in ('annotate_stars', 'annotate_constellations',
                    'constellation_lines', 'annotate_maria', 'annotate_craters',
                    'annotate_landing_sites')
    }
    mode = a.mode
    lola_north = LolaNorth(a.lola_north)
    lola_south = LolaSouth(a.lola_south)
    try:
        while mode:
            if mode == 'globe':
                mode = show(dem, a.exag, a.stars, lola_north=lola_north,
                            lola_south=lola_south,
                            sun_direction=sun_direction, view_mode=a.view,
                            **annotation_options)
            elif mode == 'lunarview':
                result = walk(dem, a.lat, a.lon, a.stars, data_folder=a.data,
                              lola_north=lola_north, lola_south=lola_south,
                              sun_direction=sun_direction,
                              **annotation_options)
                mode = 'globe' if result == 'globe' else None
            else:
                result = fly(dem, a.lat, a.lon, a.stars, altitude=a.altitude,
                             data_folder=a.data, lola_north=lola_north,
                             lola_south=lola_south,
                             sun_direction=sun_direction, **annotation_options)
                mode = 'globe' if result == 'globe' else None
    finally:
        lola_south.close()
        lola_north.close()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
