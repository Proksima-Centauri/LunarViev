"""Persistent preferences and arrow-key terminal menus."""
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import select
import sys
import tempfile

from i18n import set_language, tr
from sun import SUN_DIRECTION, sun_direction_at

DEFAULTS = {
    'language': 'pl',
    'level': 6,
    'detail_mode': 'custom',
    'view_mode': 'texture_terrain',
    'exag': 3.0,
    'lat': 0.0,
    'lon': 0.0,
    'altitude': 100.0,
    'sun_mode': 'current',
    'sun_time': None,
    'annotate_stars': False,
    'annotate_constellations': False,
    'constellation_lines': False,
    'annotate_maria': False,
    'annotate_craters': False,
    'annotate_landing_sites': False,
}
SUN_MODES = ('current', 'custom', 'fixed')
DETAIL_MODES = ('min', 'max', 'custom')
VIEW_MODES = ('terrain_color', 'terrain_gray', 'texture_sphere', 'texture_terrain')
LEVELS_BY_PPD = {32: 4, 16: 5, 8: 6, 4: 7, 2: 8, 1: 9}
SETTING_KEYS = ('language', 'detail_mode', 'level', 'view_mode', 'exag', 'lat', 'lon', 'altitude',
                'sun_mode', 'sun_time', 'annotate_stars', 'annotate_constellations',
                'constellation_lines', 'annotate_maria', 'annotate_craters',
                'annotate_landing_sites')


def config_path():
    root = Path(os.environ.get('XDG_CONFIG_HOME', Path.home() / '.config'))
    return root / 'moon_viewer' / 'settings.json'


def load_settings():
    path = config_path()
    if not path.exists():
        return DEFAULTS.copy()
    with path.open(encoding='utf-8') as file:
        values = json.load(file)
    if not isinstance(values, dict):
        raise ValueError(f'Invalid settings file: {path}')
    settings = DEFAULTS | {key: values[key] for key in SETTING_KEYS if key in values}
    legacy_annotate = values.get('annotate', False)
    if not isinstance(legacy_annotate, bool):
        raise ValueError(f'Invalid annotation setting in settings file: {path}')
    for key in ('annotate_stars', 'annotate_constellations', 'annotate_maria',
                'annotate_craters', 'annotate_landing_sites'):
        if key not in values:
            settings[key] = legacy_annotate
    if settings['language'] not in ('pl', 'en'):
        raise ValueError(f'Invalid language in settings file: {path}')
    if (isinstance(settings['level'], bool) or not isinstance(settings['level'], int)
            or settings['level'] not in range(4, 10)):
        raise ValueError(f'Invalid terrain detail in settings file: {path}')
    if settings['detail_mode'] not in DETAIL_MODES:
        raise ValueError(f'Invalid terrain detail mode in settings file: {path}')
    if settings['detail_mode'] == 'min':
        settings['level'] = 9
    elif settings['detail_mode'] == 'max':
        settings['level'] = 4
    if settings['view_mode'] not in VIEW_MODES:
        raise ValueError(f'Invalid lunar view mode in settings file: {path}')
    for key in ('exag', 'lat', 'lon', 'altitude'):
        value = settings[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f'Invalid {key} in settings file: {path}')
    if settings['exag'] < 0 or not -90 <= settings['lat'] <= 90:
        raise ValueError(f'Invalid terrain exaggeration or spawn latitude in settings file: {path}')
    if not 0 <= settings['lon'] < 360 or settings['altitude'] < 0:
        raise ValueError(f'Invalid spawn coordinates in settings file: {path}')
    if settings['sun_mode'] not in SUN_MODES:
        raise ValueError(f'Invalid sun mode in settings file: {path}')
    if settings['sun_mode'] == 'custom' and settings['sun_time'] is None:
        raise ValueError(f'Missing simulation time in settings file: {path}')
    for key in ('annotate_stars', 'annotate_constellations',
                'constellation_lines', 'annotate_maria', 'annotate_craters',
                'annotate_landing_sites'):
        if not isinstance(settings[key], bool):
            raise ValueError(f'Invalid {key} setting in settings file: {path}')
    if settings['sun_time'] is not None:
        try:
            datetime.fromisoformat(settings['sun_time'].replace('Z', '+00:00'))
        except (AttributeError, ValueError):
            raise ValueError(f'Invalid simulation time in settings file: {path}') from None
    return settings


def save_settings(settings):
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent,
                                         prefix='.settings-', suffix='.tmp',
                                         delete=False) as file:
            temporary_path = Path(file.name)
            json.dump(settings, file, ensure_ascii=False, indent=2)
            file.write('\n')
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def get_sun_direction(settings):
    if settings['sun_mode'] == 'fixed':
        return SUN_DIRECTION.copy()
    moment = datetime.now(timezone.utc)
    if settings['sun_mode'] == 'custom':
        moment = datetime.fromisoformat(settings['sun_time'].replace('Z', '+00:00'))
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
    return sun_direction_at(moment)


def choose_start(settings):
    if not sys.stdin.isatty():
        return 'globe'
    set_language(settings['language'])
    with _raw_input() as read_key:
        selected = 0
        while True:
            options = (
                tr('menu_open'), tr('menu_spawn'), tr('menu_workshop'),
                tr('menu_settings'),
            )
            _draw(tr('menu_title'), tr('menu_hint'), options, selected)
            key = read_key()
            if key == 'up':
                selected = (selected - 1) % len(options)
            elif key == 'down':
                selected = (selected + 1) % len(options)
            elif key == 'escape':
                _clear()
                return 'globe'
            elif key == 'enter':
                if selected == 0:
                    _clear()
                    return 'globe'
                if selected == 1:
                    _clear()
                    return 'spaceship'
                if selected == 2:
                    from ship_workshop import open_workshop

                    open_workshop()
                else:
                    _edit_settings(settings, read_key)
                    save_settings(settings)
                    set_language(settings['language'])


def _edit_settings(settings, read_key):
    selected = 0
    while True:
        keys = _visible_setting_keys(settings)
        _draw(tr('settings_title'), tr('settings_hint'),
              [f'{tr(f"setting_{key}")}:  {_value(key, settings)}' for key in keys],
              selected)
        key = read_key()
        if key == 'up':
            selected = (selected - 1) % len(keys)
        elif key == 'down':
            selected = (selected + 1) % len(keys)
        elif key == 'enter' and keys[selected] == 'level':
            level = _prompt_custom_level(read_key)
            if level is not None:
                settings['level'] = level
        elif key in ('left', 'right'):
            selected_key = keys[selected]
            _adjust(selected_key, settings, -1 if key == 'left' else 1)
            set_language(settings['language'])
            updated_keys = _visible_setting_keys(settings)
            if selected_key not in updated_keys:
                selected = updated_keys.index('detail_mode')
        elif key == 'escape':
            _clear()
            return


def _visible_setting_keys(settings):
    keys = list(SETTING_KEYS)
    if settings['detail_mode'] != 'custom':
        keys.remove('level')
    return keys


def _level_for_ppd(value):
    try:
        return LEVELS_BY_PPD[int(value)]
    except (KeyError, TypeError, ValueError):
        raise ValueError('Resolution must be one of 1, 2, 4, 8, 16, or 32 px/°') from None


def _prompt_custom_level(read_key):
    value = ''
    error = ''
    while True:
        _draw(tr('custom_level_title'), error or tr('custom_level_hint'),
              [f'{value or "…"} px/°'], 0)
        key = read_key()
        if key == 'escape':
            return None
        if key == 'enter':
            try:
                return _level_for_ppd(value)
            except ValueError:
                error = tr('custom_level_invalid')
        elif key == 'backspace':
            value = value[:-1]
            error = ''
        elif len(key) == 1 and key in '0123456789' and len(value) < 2:
            value += key
            error = ''


def _value(key, settings):
    value = settings[key]
    if key == 'language':
        return tr('language_pl' if value == 'pl' else 'language_en')
    if key == 'detail_mode':
        return tr(f'detail_{value}')
    if key == 'level':
        return f'{512 // 2 ** value} px/°'
    if key == 'view_mode':
        return tr(f'view_{value}')
    if key == 'exag':
        return f'×{value:g}'
    if key == 'lat':
        return f'{value:+.1f}°'
    if key == 'lon':
        return f'{value:.1f}°E'
    if key == 'altitude':
        return f'{value:g} km'
    if key == 'sun_mode':
        return tr({'current': 'sun_current', 'custom': 'sun_custom',
                   'fixed': 'sun_fixed'}[value])
    if key in ('annotate_stars', 'annotate_constellations',
               'constellation_lines', 'annotate_maria', 'annotate_craters',
               'annotate_landing_sites'):
        return tr('annotate_on' if value else 'annotate_off')
    if value is None:
        return '—'
    moment = datetime.fromisoformat(value.replace('Z', '+00:00'))
    return moment.strftime('%Y-%m-%d %H:%M UTC')


def _adjust(key, settings, direction):
    if key == 'language':
        settings[key] = 'en' if settings[key] == 'pl' else 'pl'
    elif key == 'detail_mode':
        index = DETAIL_MODES.index(settings[key])
        settings[key] = DETAIL_MODES[(index + direction) % len(DETAIL_MODES)]
        if settings[key] == 'min':
            settings['level'] = 9
        elif settings[key] == 'max':
            settings['level'] = 4
    elif key == 'view_mode':
        index = VIEW_MODES.index(settings[key])
        settings[key] = VIEW_MODES[(index + direction) % len(VIEW_MODES)]
    elif key == 'level':
        settings[key] = min(9, max(4, settings[key] + direction))
    elif key == 'exag':
        settings[key] = round(min(20.0, max(0.0, settings[key] + direction * 0.5)), 1)
    elif key == 'lat':
        settings[key] = round(min(90.0, max(-90.0, settings[key] + direction * 0.1)), 1)
    elif key == 'lon':
        settings[key] = (settings[key] + direction * 0.1) % 360
    elif key == 'altitude':
        settings[key] = max(0.0, settings[key] + direction)
    elif key == 'sun_mode':
        index = SUN_MODES.index(settings[key])
        settings[key] = SUN_MODES[(index + direction) % len(SUN_MODES)]
        if settings[key] == 'custom' and settings['sun_time'] is None:
            settings['sun_time'] = datetime.now(timezone.utc).isoformat(timespec='minutes')
    elif key in ('annotate_stars', 'annotate_constellations',
                 'constellation_lines', 'annotate_maria', 'annotate_craters',
                 'annotate_landing_sites'):
        settings[key] = not settings[key]
    elif key == 'sun_time':
        if settings['sun_time'] is None:
            settings['sun_time'] = datetime.now(timezone.utc).isoformat(timespec='minutes')
        moment = datetime.fromisoformat(settings['sun_time'].replace('Z', '+00:00'))
        settings['sun_time'] = (moment + timedelta(hours=direction)).isoformat(timespec='minutes')


def _draw(title, hint, options, selected):
    lines = [title, hint, '']
    lines.extend(f"{'❯' if index == selected else ' '} {option}"
                 for index, option in enumerate(options))
    newline = '\n' if os.name == 'nt' else '\r\n'
    sys.stdout.write('\033[2J\033[H' + newline.join(lines))
    sys.stdout.flush()


def _clear():
    sys.stdout.write('\033[2J\033[H')
    sys.stdout.flush()


@contextmanager
def _raw_input():
    if os.name == 'nt':
        import msvcrt

        def read_key():
            key = msvcrt.getwch()
            if key == '\x03':
                raise KeyboardInterrupt
            if key in ('\x00', '\xe0'):
                return {'H': 'up', 'P': 'down', 'K': 'left', 'M': 'right'}.get(
                    msvcrt.getwch(), '')
            return {'\r': 'enter', '\n': 'enter', '\x1b': 'escape',
                    '\x08': 'backspace'}.get(key, key if key.isprintable() else '')

        yield read_key
        return

    import termios
    import tty

    descriptor = sys.stdin.fileno()
    previous = termios.tcgetattr(descriptor)

    def read_key():
        key = os.read(descriptor, 1).decode(errors='ignore')
        if key == '\x03':
            raise KeyboardInterrupt
        if key == '\x1b':
            if select.select([descriptor], [], [], 0.1)[0]:
                sequence = '\x1b' + os.read(descriptor, 2).decode(errors='ignore')
                return {'\x1b[A': 'up', '\x1b[B': 'down',
                        '\x1b[C': 'right', '\x1b[D': 'left'}.get(sequence, '')
            return 'escape'
        return {'\r': 'enter', '\n': 'enter', '\x7f': 'backspace',
                '\b': 'backspace'}.get(key, key if key.isprintable() else '')

    try:
        tty.setraw(descriptor)
        yield read_key
    finally:
        termios.tcsetattr(descriptor, termios.TCSADRAIN, previous)
