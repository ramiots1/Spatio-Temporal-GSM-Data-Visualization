"""Geometry helpers."""
import numpy as np

from src import config as C


def haversine_m(lon1, lat1, lon2, lat2):
    """Great-circle distance in metres (vectorised). NaN in -> NaN out."""
    lon1, lat1, lon2, lat2 = (np.radians(np.asarray(x, dtype="float64")) for x in (lon1, lat1, lon2, lat2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * C.EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
