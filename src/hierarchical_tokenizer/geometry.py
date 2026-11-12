import numpy as np
import shapely
from shapely.geometry import LineString, Point

ORIGINS = {"porto": (-8.62, 41.16), "chengdu": (104.065, 30.675)}
RADIUS = 6371000.0


def project(gps, city):
    gps = np.asarray(gps, dtype=np.float64)
    lon0, lat0 = ORIGINS[city]
    scale = np.array([np.cos(np.deg2rad(lat0)), 1.0]) * RADIUS * np.pi / 180
    return (gps - np.array([lon0, lat0])) * scale


def unproject(xy, city):
    lon0, lat0 = ORIGINS[city]
    scale = np.array([np.cos(np.deg2rad(lat0)), 1.0]) * RADIUS * np.pi / 180
    return np.asarray(xy) / scale + np.array([lon0, lat0])


def road_line(wkt, city):
    return LineString(project(np.asarray(shapely.from_wkt(wkt).coords), city))


def locate(gps, opath, lines, city):
    xy = project(gps, city)
    fraction, offsets = [], []
    for point, road in zip(xy, opath, strict=True):
        line = lines[int(road)]
        if line.length <= 0:
            raise ValueError("Zero length road")
        s = line.project(Point(point))
        nearest = np.asarray(line.interpolate(s).coords)[0]
        fraction.append(s / line.length)
        offsets.append(point - nearest)
    return np.asarray(fraction), np.asarray(offsets)


def reconstruct(fraction, offsets_m, road, lines, city):
    # Fractions are clipped only for coordinate reconstruction, never for loss.
    line = lines[int(road)]
    base = np.stack([np.asarray(line.interpolate(float(np.clip(s, 0, 1)) * line.length).coords)[0]
                     for s in fraction])
    return unproject(base + offsets_m, city)

