"""Offline reverse geocoding: name a map cell by its nearest town (no network, no API).

CITIES is a small hand-made list: the capitals of Algeria's 58 wilayas plus a few large towns near the fleet's main
roads, with approximate centre coordinates (about 1-3 km accuracy, which is enough to say "12 km SE of Blida").
`major` marks the cities whose name is drawn on the map at national zoom.
"""
from __future__ import annotations

import math

import numpy as np

# name, lat, lon, major (label on the map)
CITIES = [
    ("Algiers", 36.754, 3.059, True), ("Oran", 35.697, -0.633, True), ("Constantine", 36.365, 6.615, True),
    ("Annaba", 36.900, 7.766, True), ("Blida", 36.470, 2.828, True), ("Batna", 35.556, 6.174, True),
    ("Sétif", 36.191, 5.414, True), ("Sidi Bel Abbès", 35.190, -0.631, False), ("Biskra", 34.850, 5.728, True),
    ("Tlemcen", 34.878, -1.315, True), ("Béjaïa", 36.751, 5.056, True), ("Tiaret", 35.371, 1.317, True),
    ("Djelfa", 34.673, 3.263, True), ("Ouargla", 31.949, 5.325, True), ("Ghardaïa", 32.491, 3.674, True),
    ("Béchar", 31.617, -2.215, True), ("Tamanrasset", 22.785, 5.523, True), ("El Oued", 33.368, 6.867, True),
    ("Laghouat", 33.800, 2.865, True), ("Tébessa", 35.404, 8.124, True), ("Skikda", 36.876, 6.909, False),
    ("Chlef", 36.165, 1.335, True), ("Médéa", 36.264, 2.754, False), ("Mostaganem", 35.931, 0.089, False),
    ("Bordj Bou Arréridj", 36.073, 4.761, False), ("M'Sila", 35.706, 4.542, False), ("Hassi Messaoud", 31.680, 6.073, True),
    ("Adrar", 27.874, -0.294, True), ("In Salah", 27.195, 2.483, True), ("Illizi", 26.484, 8.466, False),
    ("Tindouf", 27.671, -8.147, True), ("Timimoun", 29.263, 0.231, False), ("Djanet", 24.554, 9.485, False),
    ("Oum El Bouaghi", 35.877, 7.113, False), ("Bouira", 36.375, 3.902, False), ("Tizi Ouzou", 36.712, 4.046, False),
    ("Jijel", 36.820, 5.766, False), ("Saïda", 34.830, 0.152, False), ("Guelma", 36.462, 7.426, False),
    ("Mascara", 35.397, 0.140, False), ("El Bayadh", 33.680, 1.020, False), ("Boumerdès", 36.766, 3.477, False),
    ("El Tarf", 36.767, 8.314, False), ("Tissemsilt", 35.607, 1.811, False), ("Khenchela", 35.436, 7.143, False),
    ("Souk Ahras", 36.286, 7.951, False), ("Tipaza", 36.589, 2.447, False), ("Mila", 36.450, 6.264, False),
    ("Aïn Defla", 36.265, 1.968, False), ("Naâma", 33.267, -0.313, False), ("Aïn Témouchent", 35.297, -1.140, False),
    ("Relizane", 35.737, 0.556, False), ("Bordj Badji Mokhtar", 21.328, 0.948, False), ("Ouled Djellal", 34.418, 5.066, False),
    ("Béni Abbès", 30.131, -2.167, False), ("In Guezzam", 19.567, 5.770, False), ("Touggourt", 33.105, 6.058, False),
    ("El M'Ghair", 33.952, 5.923, False), ("El Meniaa", 30.579, 2.880, False),
    # large towns on the main roads (not wilaya capitals)
    ("Bou Saâda", 35.213, 4.174, False), ("Aïn Oussera", 35.451, 2.906, False), ("Hassi R'Mel", 32.930, 3.270, False),
    ("Dar El Beïda", 36.714, 3.212, False), ("Rouiba", 36.738, 3.281, False), ("Bab Ezzouar", 36.726, 3.183, False),
    ("Arzew", 35.850, -0.320, False), ("Khemis Miliana", 36.261, 2.220, False), ("El Eulma", 36.153, 5.690, False),
    ("Aïn M'lila", 36.037, 6.571, False), ("Barika", 35.389, 5.366, False), ("Bir El Ater", 34.745, 8.060, False),
    ("Messaad", 34.154, 3.503, False), ("Aflou", 34.112, 2.102, False), ("Ksar Chellala", 35.213, 2.316, False),
    ("Lakhdaria", 36.564, 3.596, False), ("Berrouaghia", 36.135, 2.911, False), ("Chelghoum Laïd", 36.163, 6.166, False),
    ("Boufarik", 36.575, 2.912, False), ("Cheraga", 36.767, 2.959, False), ("Birtouta", 36.638, 2.999, False),
    ("Reghaïa", 36.736, 3.340, False), ("El Harrach", 36.718, 3.135, False), ("Hussein Dey", 36.742, 3.096, False),
    ("Mohammadia", 36.733, 3.152, False), ("Bordj El Kiffan", 36.749, 3.193, False), ("Kouba", 36.727, 3.083, False),
    ("Bir Mourad Raïs", 36.735, 3.050, False), ("Bab El Oued", 36.792, 3.051, False), ("Hassi Bahbah", 35.073, 3.027, False), ("Aïn Beïda", 35.796, 7.393, False),
]
_LAT = np.radians([c[1] for c in CITIES])
_LON = np.radians([c[2] for c in CITIES])
_DIRS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def nearest(lat: float, lon: float) -> tuple[str, float, str]:
    """-> (town, distance km, compass direction of the point FROM the town)."""
    la, lo = math.radians(lat), math.radians(lon)
    d = 2 * 6371.0 * np.arcsin(np.sqrt(np.sin((_LAT - la) / 2) ** 2 + np.cos(la) * np.cos(_LAT) * np.sin((_LON - lo) / 2) ** 2))
    i = int(np.argmin(d))
    y = math.sin(lo - _LON[i]) * math.cos(la)
    x = math.cos(_LAT[i]) * math.sin(la) - math.sin(_LAT[i]) * math.cos(la) * math.cos(lo - _LON[i])
    bearing = (math.degrees(math.atan2(y, x)) + 360) % 360
    return CITIES[i][0], float(d[i]), _DIRS[int((bearing + 22.5) // 45) % 8]


def place_name(lat: float, lon: float) -> str:
    """'Blida', '6 km SE of Blida' (within 2 km the town name alone)."""
    town, km, dr = nearest(lat, lon)
    return town if km < 2 else f"{km:.0f} km {dr} of {town}"


def major_cities() -> list[tuple[str, float, float]]:
    return [(n, la, lo) for n, la, lo, m in CITIES if m]
