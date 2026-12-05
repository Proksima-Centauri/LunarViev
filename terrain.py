"""Teren SLDEM2015/LOLA: próbkowanie, łączenie modeli i lokalna geometria."""
import numpy as np
import pyvista as pv

from globe import R_MOON, geographic_texture_coordinates

LAT_MAX = 60      # zasięg danych SLDEM2015 (poza nim: gładka kula o promieniu R_MOON)


def height_at(dem, lat, lon):
    """Wysokość terenu [km] (interpolacja dwuliniowa) dla szerokości/długości w stopniach.
    Działa na skalarach i tablicach. Układ siatki jak w dem_surface/load_dem."""
    lat = np.asarray(lat, np.float64)
    lon = np.asarray(lon, np.float64)
    nr, nc = dem.shape
    ppd = nc / 360.0
    fy = (LAT_MAX - lat) * ppd - 0.5
    fx = np.mod(lon, 360.0) * ppd - 0.5
    y0 = np.floor(fy).astype(int)
    x0 = np.floor(fx).astype(int)
    ty, tx = fy - y0, fx - x0
    ya, yb = np.clip(y0, 0, nr - 1), np.clip(y0 + 1, 0, nr - 1)
    xa, xb = x0 % nc, (x0 + 1) % nc               # długość zawija się co 360°
    h = (dem[ya, xa] * (1 - tx) * (1 - ty) + dem[ya, xb] * tx * (1 - ty) +
         dem[yb, xa] * (1 - tx) * ty + dem[yb, xb] * tx * ty)
    return np.where(np.abs(lat) <= LAT_MAX, h, 0.0)


def height_at_region(region, lat, lon, return_valid=False):
    """Bilinearly sample a local DEM window returned by load_dem_region."""
    dem, row_start, col_start, ppd = region
    lat = np.asarray(lat, np.float64)
    lon = np.asarray(lon, np.float64)
    if dem.size == 0:
        shape = np.broadcast_shapes(lat.shape, lon.shape)
        heights = np.zeros(shape, dtype=np.float64)
        valid = np.zeros(shape, dtype=bool)
        return (heights, valid) if return_valid else heights

    fy = (LAT_MAX - lat) * ppd - 0.5
    fx = lon * ppd - 0.5
    fx += 360.0 * ppd * np.round((col_start + dem.shape[1] / 2.0 - fx) / (360.0 * ppd))
    y0 = np.clip(np.floor(fy).astype(int), 0, 2 * LAT_MAX * ppd - 1) - row_start
    y1 = np.clip(np.floor(fy).astype(int) + 1, 0, 2 * LAT_MAX * ppd - 1) - row_start
    x0 = np.floor(fx).astype(int) - col_start
    x1 = x0 + 1
    ty, tx = fy - np.floor(fy), fx - np.floor(fx)
    valid = (np.abs(lat) <= LAT_MAX) & (y0 >= 0) & (y1 < dem.shape[0])
    valid &= (x0 >= 0) & (x1 < dem.shape[1])
    ya, yb = np.clip(y0, 0, dem.shape[0] - 1), np.clip(y1, 0, dem.shape[0] - 1)
    xa, xb = np.clip(x0, 0, dem.shape[1] - 1), np.clip(x1, 0, dem.shape[1] - 1)
    h = (dem[ya, xa] * (1 - tx) * (1 - ty) + dem[ya, xb] * tx * (1 - ty) +
         dem[yb, xa] * (1 - tx) * ty + dem[yb, xb] * tx * ty)
    heights = np.where(valid, h, 0.0)
    return (heights, valid) if return_valid else heights


def height_at_sources(dem, region, lola_north, lat, lon, target_ppd=None,
                      lola_south=None):
    """Sample SLDEM2015 and polar LOLA grids, matching independently at ±60°."""
    lat, lon = np.broadcast_arrays(np.asarray(lat, np.float64),
                                   np.asarray(lon, np.float64))
    if region is None:
        base = height_at(dem, lat, lon)
    else:
        base, in_region = height_at_region(region, lat, lon, return_valid=True)
        base = np.where(in_region, base, height_at(dem, lat, lon))

    if lola_north is not None and np.any(lat > LAT_MAX):
        polar = lola_north.height_at(lat, lon, target_ppd=target_ppd)
        edge_lon = lon[0] if lon.ndim > 1 else lon
        if region is None:
            edge = height_at(dem, LAT_MAX, edge_lon)
        else:
            edge, edge_valid = height_at_region(
                region, LAT_MAX, edge_lon, return_valid=True)
            edge = np.where(edge_valid, edge, height_at(dem, LAT_MAX, edge_lon))

        polar_edge = lola_north.height_at(LAT_MAX, edge_lon,
                                          target_ppd=target_ppd)
        correction = edge - polar_edge
        correction = np.where(np.isfinite(correction), correction, 0.0)
        if lat.ndim > 1:
            correction = np.broadcast_to(correction[np.newaxis, :], lat.shape)
        blend = np.clip((lat - LAT_MAX) / 2.0, 0.0, 1.0)
        blend = 1.0 - blend * blend * (3.0 - 2.0 * blend)
        matched_polar = polar + correction * blend
        base = np.where(lat > LAT_MAX, matched_polar, base)

    if lola_south is not None and np.any(lat < -LAT_MAX):
        polar = lola_south.height_at(lat, lon, target_ppd=target_ppd)
        edge_lon = lon[0] if lon.ndim > 1 else lon
        if region is None:
            edge = height_at(dem, -LAT_MAX, edge_lon)
        else:
            edge, edge_valid = height_at_region(
                region, -LAT_MAX, edge_lon, return_valid=True)
            edge = np.where(edge_valid, edge, height_at(dem, -LAT_MAX, edge_lon))

        polar_edge = lola_south.height_at(-LAT_MAX, edge_lon,
                                          target_ppd=target_ppd)
        correction = edge - polar_edge
        correction = np.where(np.isfinite(correction), correction, 0.0)
        if lat.ndim > 1:
            correction = np.broadcast_to(correction[np.newaxis, :], lat.shape)
        blend = np.clip((-LAT_MAX - lat) / 2.0, 0.0, 1.0)
        blend = 1.0 - blend * blend * (3.0 - 2.0 * blend)
        matched_polar = polar + correction * blend
        base = np.where(lat < -LAT_MAX, matched_polar, base)

    return base


def local_frame(lat_deg, lon_deg):
    """Wektory jednostkowe (up, east, north) w układzie kartezjańskim Księżyca."""
    la, lo = np.radians(lat_deg), np.radians(lon_deg)
    up = np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    east = np.array([-np.sin(lo), np.cos(lo), 0.0])
    north = np.array([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)])
    return up, east, north


def to_xyz(lat_deg, lon_deg, radius):
    return local_frame(lat_deg, lon_deg)[0] * radius


def _polar_surface_mesh(lat, lon, heights, origin, exaggeration,
                        add_texture_coordinates):
    south_pole = lat[0] <= -90.0
    north_pole = lat[-1] >= 90.0
    ring_lat = lat[1:] if south_pole else lat
    ring_heights = heights[1:] if south_pole else heights
    if north_pole:
        ring_lat = ring_lat[:-1]
        ring_heights = ring_heights[:-1]

    longitude, latitude = np.meshgrid(np.radians(lon), np.radians(ring_lat))
    radius = R_MOON + exaggeration * ring_heights
    x = radius * np.cos(latitude) * np.cos(longitude) - origin[0]
    y = radius * np.cos(latitude) * np.sin(longitude) - origin[1]
    z = radius * np.sin(latitude) - origin[2]
    n_lat, n_lon = x.shape
    points = np.column_stack((x.ravel(order='F'), y.ravel(order='F'),
                              z.ravel(order='F')))
    point_heights = ring_heights.ravel(order='F')
    if add_texture_coordinates:
        uv = geographic_texture_coordinates(*np.meshgrid(ring_lat, lon, indexing='ij'))

    pole_indices = {}
    for hemisphere, enabled, pole_row in (
        (-1, south_pole, 0), (1, north_pole, -1),
    ):
        if not enabled:
            continue
        pole_height = heights[pole_row, 0]
        pole_radius = R_MOON + exaggeration * pole_height
        pole_point = np.array((-origin[0], -origin[1],
                               hemisphere * pole_radius - origin[2]))
        sector_count = n_lon - 1
        pole_indices[hemisphere] = np.arange(
            len(points), len(points) + sector_count)
        points = np.vstack((points, np.broadcast_to(pole_point, (sector_count, 3))))
        point_heights = np.concatenate((
            point_heights, np.full(sector_count, pole_height, dtype=point_heights.dtype)))
        if add_texture_coordinates:
            sector_lon = (lon[:-1] + lon[1:]) / 2.0
            pole_uv = geographic_texture_coordinates(
                np.full(sector_count, hemisphere * 90.0), sector_lon)
            uv = np.vstack((uv, pole_uv))

    row = np.arange(n_lat - 1)[:, None]
    col = n_lat * np.arange(n_lon - 1)[None, :]
    lower_west = row + col
    lower_east = lower_west + n_lat
    upper_west = lower_west + 1
    upper_east = upper_west + n_lat
    triangles = np.stack((
        lower_west, lower_east, upper_east,
        lower_west, upper_east, upper_west,
    ), axis=-1).reshape(-1, 3)

    if south_pole:
        west = n_lat * np.arange(n_lon - 1)
        triangles = np.vstack((
            np.column_stack((pole_indices[-1],
                             west + n_lat, west)),
            triangles,
        ))
    if north_pole:
        west = (n_lat - 1) + n_lat * np.arange(n_lon - 1)
        triangles = np.vstack((
            triangles,
            np.column_stack((west, west + n_lat,
                             pole_indices[1])),
        ))

    faces = np.column_stack((np.full(len(triangles), 3), triangles)).ravel()
    mesh = pv.PolyData(points, faces=faces)
    mesh['h'] = point_heights
    if add_texture_coordinates:
        mesh.active_texture_coordinates = uv
    mesh = mesh.compute_normals(
        cell_normals=False, point_normals=True, consistent_normals=True,
        split_vertices=False,
    )
    normals = mesh.point_data['Normals']
    for indices in pole_indices.values():
        average = normals[indices].mean(axis=0)
        length = np.linalg.norm(average)
        if length > 0.0:
            normals[indices] = average / length
    if n_lon > 1 and np.isclose(lon[-1] - lon[0], 360.0):
        for ring in range(n_lat):
            first, last = ring, ring + n_lat * (n_lon - 1)
            average = normals[first] + normals[last]
            length = np.linalg.norm(average)
            if length > 0.0:
                normals[first] = average / length
                normals[last] = average / length
        mesh.point_data['Normals'] = normals
    return mesh


def xyz_to_latlon(v):
    r = np.linalg.norm(v)
    return float(np.degrees(np.arcsin(v[2] / r))), float(np.degrees(np.arctan2(v[1], v[0])) % 360.0)


def surface_patch(dem, lat0, lon0, half, origin, ppd=None, height_sampler=None,
                  lon_half=None, longitude_ppd=None, exaggeration=1.0,
                  add_texture_coordinates=False):
    """Lokalna łata terenu (±half stopni wokół punktu) w rzeczywistej skali (bez przewyższenia).
    Współrzędne są względem `origin` (float64 -> float32), by uniknąć drgań na odległości 1737 km.
    `ppd` i `height_sampler` pozwalają użyć lokalnego okna JP2 w wybranym poziomie LOD."""
    ppd = dem.shape[1] / 360.0 if ppd is None else ppd
    step = 1.0 / ppd
    lat_min, lat_max = max(-90.0, lat0 - half), min(90.0, lat0 + half)
    n_lat = int(np.ceil((lat_max - lat_min) / step)) + 1
    lat = np.linspace(lat_min, lat_max, n_lat)
    hw = (half / max(np.cos(np.radians(lat0)), 0.05)
          if lon_half is None else lon_half)
    hw = min(hw, 180.0)
    closest_lat = max(0.0, abs(lat0) - half)
    lon_ppd = (max(ppd * np.cos(np.radians(closest_lat)), 1.0 / 360.0)
               if longitude_ppd is None else longitude_ppd)
    n_lon = int(np.ceil(2 * hw * lon_ppd)) + 1
    lon = np.linspace(lon0 - hw, lon0 + hw, n_lon)
    LON, LAT = np.meshgrid(lon, lat)
    h = (height_at if height_sampler is None else height_sampler)(dem, LAT, LON)
    if not np.isfinite(h).all():
        raise ValueError('Terrain patch contains NoData samples; refusing to invent polar elevations')
    if lat_min <= -90.0 or lat_max >= 90.0:
        return _polar_surface_mesh(
            lat, lon, h, origin, exaggeration, add_texture_coordinates)

    r = R_MOON + exaggeration * h
    la, lo = np.radians(LAT), np.radians(LON)
    x = r * np.cos(la) * np.cos(lo) - origin[0]
    y = r * np.cos(la) * np.sin(lo) - origin[1]
    z = r * np.sin(la) - origin[2]
    grid = pv.StructuredGrid(x.astype(np.float32), y.astype(np.float32), z.astype(np.float32))
    if add_texture_coordinates:
        grid.active_texture_coordinates = geographic_texture_coordinates(LAT, LON)
    grid['h'] = h.ravel(order='F').astype(np.float32)
    return grid.extract_surface(algorithm='dataset_surface')
