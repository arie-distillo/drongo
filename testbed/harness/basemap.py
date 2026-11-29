"""Web-map tiles (slippy-map XYZ) as a background for maps drawn in a local
East-North frame. Tiles are cached on disk; if they cannot be fetched the
caller gets None and draws without a background.

Providers have their own terms. OpenStreetMap's tile servers allow light,
cached, attributed use with an identifying User-Agent (no bulk downloading).
Esri World Imagery must not be harvested, stored offline or redistributed
outside Esri's own tools, and is not licensed for commercial use: its tiles
are fetched for each run and never written to disk, and the map carries a
note that it is for personal checks only. The attribution string is
returned with the image and must be shown.
"""
from __future__ import annotations

import math
import os
import urllib.request
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from drongo import LocalFrame

# name: (URL template, attribution, max zoom, may be cached on disk, usage note shown on the map)
PROVIDERS = {
    "osm": ("https://tile.openstreetmap.org/{z}/{x}/{y}.png", "© OpenStreetMap contributors", 19, True, ""),
    "esri": ("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
             "Imagery © Esri, Maxar, Earthstar Geographics", 19, False,
             "Esri imagery: personal checks only, not for publication"),
}
USER_AGENT = "drongo-testbed-composite/0.1 (drone telemetry visualisation; tiles cached locally)"
TILE = 256
MAX_TILES = 64


def default_cache() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")
    return Path(base) / "drongo" / "tiles"


def merc_px(lat, lon, z):
    """Web-Mercator global pixel coordinates at zoom z."""
    lat = np.clip(np.asarray(lat, float), -85.0511, 85.0511)
    n = TILE * 2 ** z
    x = (np.asarray(lon, float) + 180.0) / 360.0 * n
    s = np.sin(np.radians(lat))
    y = (0.5 - np.log((1 + s) / (1 - s)) / (4 * math.pi)) * n
    return np.stack([x, y], -1)


def _fetch(url_tmpl: str, z: int, x: int, y: int, cache: Optional[Path], provider: str) -> Optional[np.ndarray]:
    p = cache / provider / str(z) / str(x) / f"{y}.png" if cache else None
    if p is not None and p.is_file():
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if im is not None:
            return im
    url = url_tmpl.format(z=z, x=x, y=y)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=15) as r:
            data = r.read()
    except Exception:
        return None
    im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        return None
    if p is not None:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return im


def render(frame: LocalFrame, A_px_from_en: np.ndarray, size: tuple[int, int], source: str = "osm",
           cache: Optional[Path] = None) -> tuple[Optional[np.ndarray], str, str]:
    """Background image for a panel of `size` (w, h) whose pixels relate to local
    East-North metres by the 3x3 affine `A_px_from_en`. `source` is a provider
    name or an XYZ URL template ({z}, {x}, {y}; file:// works for offline tiles).
    Returns (image or None, attribution, usage note). Tiles of providers that
    may not be stored offline are kept in memory for this call only."""
    if source in PROVIDERS:
        url, attribution, max_z, cacheable, note = PROVIDERS[source]
        name = source
    else:
        url, attribution, max_z, cacheable, note = source, "", 19, True, ""
        name = "custom_" + str(abs(hash(source)) % 10 ** 8)
    cache = (cache or default_cache()) if cacheable else None
    W, H = size
    inv = np.linalg.inv(A_px_from_en)
    corners_px = np.array([[0, 0], [W, 0], [W, H], [0, H]], float)
    corners_en = (np.c_[corners_px, np.ones(4)] @ inv.T)[:, :2]
    ll = frame.to_wgs84(corners_en)
    m_per_px = abs(1.0 / A_px_from_en[0, 0])
    lat0 = float(np.mean(ll[:, 0]))
    z = int(math.ceil(math.log2(156543.034 * math.cos(math.radians(lat0)) / max(m_per_px, 1e-3))))
    z = max(1, min(z, max_z))
    while True:
        mp = merc_px(ll[:, 0], ll[:, 1], z)
        tx0, ty0 = np.floor(mp.min(0) / TILE).astype(int)
        tx1, ty1 = np.floor(mp.max(0) / TILE).astype(int)
        if (tx1 - tx0 + 1) * (ty1 - ty0 + 1) <= MAX_TILES or z <= 1:
            break
        z -= 1
    mosaic = np.zeros(((ty1 - ty0 + 1) * TILE, (tx1 - tx0 + 1) * TILE, 3), np.uint8)
    got = failed = 0
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            if failed >= 2 and got == 0:                           # offline: do not wait on every tile
                return None, attribution, note
            t = _fetch(url, z, tx, ty, cache, name)
            failed += t is None
            if t is not None:
                t = cv2.resize(t, (TILE, TILE)) if t.shape[:2] != (TILE, TILE) else t
                mosaic[(ty - ty0) * TILE:(ty - ty0 + 1) * TILE, (tx - tx0) * TILE:(tx - tx0 + 1) * TILE] = t
                got += 1
    if got == 0:
        return None, attribution, note
    src = (mp - [tx0 * TILE, ty0 * TILE]).astype(np.float32)
    M = cv2.getPerspectiveTransform(corners_px.astype(np.float32), src)       # panel px -> mosaic px
    img = cv2.warpPerspective(mosaic, M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_CONSTANT)
    return img, attribution, note
