"""Budowa geometrii kuli z siatki wysokości."""
import numpy as np
import pyvista as pv

from i18n import tr

R_MOON = 1737.4   # promień odniesienia SLDEM2015 [km]
LUNAR_TEXTURE_WIDTH, LUNAR_TEXTURE_HEIGHT = 16384, 8192
LUNAR_TEXTURE_POLE_PADDING = 8


def geographic_texture_coordinates(lat_deg, lon_deg):
    """Map equirectangular coordinates (0° centered, north up) into the padded texture."""
    lat, lon = np.broadcast_arrays(np.asarray(lat_deg), np.asarray(lon_deg))
    data_height = LUNAR_TEXTURE_HEIGHT - 2 * LUNAR_TEXTURE_POLE_PADDING
    return np.column_stack((
        ((lon + 180.0) / 360.0).ravel(order='F'),
        ((LUNAR_TEXTURE_POLE_PADDING
          + ((lat + 90.0) / 180.0) * data_height) / LUNAR_TEXTURE_HEIGHT).ravel(order='F'),
    )).astype(np.float32)


def _sphere_grid(lat_deg, lon_deg, radius):
    lon, lat = np.meshgrid(np.radians(lon_deg), np.radians(lat_deg))
    x = radius * np.cos(lat) * np.cos(lon)
    y = radius * np.cos(lat) * np.sin(lon)
    z = radius * np.sin(lat)
    return pv.StructuredGrid(x.astype(np.float32), y.astype(np.float32), z.astype(np.float32))


def dem_surface(dem, exaggeration=3.0, lat_max=60):
    """Powierzchnia z danych SLDEM (pas 60S–60N), wysokość jako skalar do kolorowania."""
    nr, nc = dem.shape
    ppd = nc / 360.0
    lat = lat_max - (np.arange(nr) + 0.5) / ppd
    lon = (np.arange(nc + 1) + 0.5) / ppd            # +1 kolumna zamyka szew 360°
    dem = np.hstack([dem, dem[:, :1]])
    grid = _sphere_grid(lat, lon, R_MOON + exaggeration * dem)
    lon_grid, lat_grid = np.meshgrid(lon, lat)
    grid.active_texture_coordinates = geographic_texture_coordinates(lat_grid, lon_grid)
    grid[tr('height')] = dem.ravel(order='F')
    return grid.extract_surface(algorithm='dataset_surface')


def ideal_sphere():
    """Create a low-cost perfect sphere with the NASA texture's geographic UV mapping."""
    lat = np.linspace(-90.0, 90.0, 257)
    lon = np.linspace(0.0, 360.0, 513)
    sphere = _sphere_grid(lat, lon, R_MOON)
    lon_grid, lat_grid = np.meshgrid(lon, lat)
    sphere.active_texture_coordinates = geographic_texture_coordinates(lat_grid, lon_grid)
    return sphere.extract_surface(algorithm='dataset_surface')


def polar_caps(lat_edge=60, n=48):
    """Gładkie czapy biegunowe (brak danych SLDEM2015 powyżej 60°) – bez sztucznego terenu."""
    lon = np.linspace(0, 360, 4 * n + 1)
    north_lat = np.linspace(90, lat_edge, n)
    north = _sphere_grid(north_lat, lon, R_MOON)
    lon_grid, lat_grid = np.meshgrid(lon, north_lat)
    north.active_texture_coordinates = geographic_texture_coordinates(lat_grid, lon_grid)
    north = north.extract_surface(algorithm='dataset_surface')
    south_lat = np.linspace(-lat_edge, -90, n)
    south = _sphere_grid(south_lat, lon, R_MOON)
    lon_grid, lat_grid = np.meshgrid(lon, south_lat)
    south.active_texture_coordinates = geographic_texture_coordinates(lat_grid, lon_grid)
    south = south.extract_surface(algorithm='dataset_surface')
    return north, south


def add_moon(p, dem, exaggeration=3.0, scalar_bar=False, ambient=0.15):
    """Dodaje do plottera powierzchnię Księżyca z SLDEM + czapy biegunowe. Zwraca aktor powierzchni."""
    surf = dem_surface(dem, exaggeration)
    lo, hi = np.percentile(dem, [1, 99])
    if scalar_bar:
        kw = dict(scalar_bar_args=dict(title=tr('height'), color='#9aa0a6', vertical=True,
                                       position_x=0.9, position_y=0.25, height=0.5, width=0.04))
    else:
        kw = dict(show_scalar_bar=False)
    actor = p.add_mesh(surf, scalars=tr('height'), cmap='gray', clim=(lo, hi),
                       smooth_shading=True, ambient=ambient, diffuse=0.9, specular=0.0, **kw)
    for cap in polar_caps():
        p.add_mesh(cap, color='#22252b', smooth_shading=True, ambient=ambient)
    return actor
