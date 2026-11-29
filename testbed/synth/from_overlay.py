"""Semi-synthetic clips: real drone footage whose telemetry is burnt into the
picture as an on-screen overlay. Reads the overlay numbers with OCR, crops the
overlay away, and writes a clean clip with DJI-style telemetry (SRT and/or an
embedded metadata track), so it can be used like a clip straight from a drone.

    python -m testbed.synth.from_overlay --video "DJI Telemetry Overlay.mp4" --layout dji_overlay --out overlay_clips

Needs the `tesseract` OCR program on PATH (Windows: the UB Mannheim installer;
macOS: brew install tesseract; Linux: apt install tesseract-ocr).

Output:
    <out>/srt/<name>.mp4 + .SRT, <out>/embedded/<name>.mp4  cropped video + telemetry
    <out>/<name>.camera.json   camera of the cropped picture (sensor_w_mm, focal_mm)
    <out>/<name>.ocr.csv       every OCR reading, raw text and parsed value, for checking

What can and cannot be recovered:
  * only what the overlay shows, at the overlay's precision (here 1e-5 deg
    position, 0.1 m altitude, 1 deg gimbal angles); readings are checked
    against physical limits, rejected outliers are interpolated over;
  * the overlay's own sync with the picture is taken as is;
  * the crop narrows the field of view; the camera file describes the crop,
    assuming the overlay was drawn on the full, uncropped camera picture.

Third-party footage stays local: do not redistribute clips made from videos
you do not hold the rights to.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from drongo import LocalFrame, PoseSample, TelemetrySourceKind, write_dji_srt

from .encode import find_ffmpeg
from .mp4meta import embed_telemetry


# ---------------------------------------------------------------------------- parsers

def _num(s: str) -> str:
    return s.replace(" ", "").replace(",", ".")


def parse_latlon(s: str) -> Optional[tuple[float, float]]:
    """'42. 21299°N | 71. 33722°W' -> (42.21299, -71.33722)"""
    t = _num(s).replace("|", " ").replace("°", "")
    m = re.findall(r"(?<![\d.])(\d{1,3}\.\d{5})([NSEW])", t)              # exactly the overlay's 5 decimals
    lat = lon = None
    for v, h in m:
        x = float(v)
        if h in "NS":
            lat = x if h == "N" else -x
        else:
            lon = x if h == "E" else -x
    return (lat, lon) if lat is not None and lon is not None else None


def parse_decimal(s: str, lo: float, hi: float, int_digits: str = "1,4") -> Optional[float]:
    """The one number with a single decimal in the reading; None if there is not exactly one."""
    m = re.findall(r"(?<![\d.])-?\d{" + int_digits + r"}\.\d(?![\d.])", _num(s).replace("°", ""))
    vals = [float(v) for v in m if lo <= float(v) <= hi]
    return vals[0] if len(vals) == 1 else None


def parse_gimbal(s: str) -> Optional[tuple[float, float]]:
    """'P-54° Y-119°' -> (pitch -54, yaw -119). OCR often reads the minus after
    P as '.' or drops it; a camera on a drone looks down, so pitch is taken as
    negative unless an explicit '+' is read."""
    t = _num(s).replace("°", "")
    m = re.fullmatch(r"P([+\-.]?)(\d{1,2})Y(-?)(\d{1,3})", t)
    if not m:
        return None
    pitch = float(m.group(2)) * (1 if m.group(1) == "+" else -1)
    yaw = float(m.group(4)) * (-1 if m.group(3) == "-" else 1)
    if not (-90 <= pitch <= 30 and -180 <= yaw <= 360):
        return None
    return pitch, yaw


def parse_coord(s: str, decimals: int = 6) -> Optional[float]:
    """'49,665386' -> 49.665386 (decimal point or comma, exactly `decimals` decimals)."""
    m = re.findall(r"(?<![\d.])-?\d{1,3}\.\d{" + str(decimals) + r"}(?![\d.])", _num(s))
    return float(m[0]) if len(m) == 1 else None


def parse_int(s: str, lo: float, hi: float) -> Optional[float]:
    m = re.findall(r"(?<![\d.,])-?\d{1,5}(?![\d.,])", s.replace(" ", ""))
    vals = [float(v) for v in m if lo <= float(v) <= hi]
    return vals[0] if len(vals) == 1 else None


def parse_clock(s: str) -> Optional[float]:
    """'3:24' -> 204 s"""
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", s.replace(" ", ""))
    return int(m.group(1)) * 60 + int(m.group(2)) if m and int(m.group(2)) < 60 else None


# ---------------------------------------------------------------------------- layouts

@dataclass(frozen=True)
class Field:
    roi: tuple[int, int, int, int]                 # x0, y0, x1, y1 at the layout's reference size
    parse: Callable[[str], object]
    whitelist: str = "0123456789.-+°NSEWPY| "


@dataclass(frozen=True)
class Layout:
    ref_size: tuple[int, int]
    fields: dict
    clean: tuple[int, int, int, int]               # picture area free of overlay, centred on the image centre
    equiv_focal_mm: Optional[float]                # 35 mm-equivalent focal length of the uncropped picture,
                                                   # None if unknown (calibrate, see estimate_focal)
    note: str = ""


LAYOUTS = {
    # Telemetry Overlay style "DJI" HUD: top bar with coordinates, gauges at the sides, bottom bar
    "dji_overlay": Layout(
        ref_size=(1920, 1080),
        fields={
            "latlon": Field((695, 4, 1035, 40), parse_latlon),
            "heading": Field((1745, 230, 1865, 262), lambda s: parse_decimal(s, 0, 360, "3")),   # always 3 digits
            "gimbal": Field((1735, 648, 1880, 672), parse_gimbal),
            "agl": Field((78, 985, 180, 1028), lambda s: parse_decimal(s, -50, 1000)),
            "asl": Field((78, 1023, 180, 1066), lambda s: parse_decimal(s, -500, 9000)),
        },
        clean=(231, 130, 1689, 950),               # 1458 x 820, 16:9, symmetric about the centre
        equiv_focal_mm=24.0,                       # "24mm" in the overlay
    ),
    # Dashware-style gauges (Yuneec Q500 example): numbers along the bottom, heading tape on top,
    # altitude tape on the right, status box at the left. No camera angles: pitch and roll come
    # from the horizon, camera yaw from the aircraft heading.
    "dashware_bottom": Layout(
        ref_size=(1920, 1080),
        fields={
            "speed": Field((285, 962, 410, 1003), lambda s: parse_decimal(s, 0, 40), "0123456789,.-"),
            "agl": Field((640, 962, 775, 1003), lambda s: parse_decimal(s, -50, 1000), "0123456789,.-"),
            "heading": Field((1020, 962, 1112, 1003), lambda s: parse_int(s, 0, 360), "0123456789"),
            "takeoff_dist": Field((1195, 962, 1300, 1003), lambda s: parse_int(s, 0, 20000), "0123456789"),
            "lat": Field((1052, 1026, 1170, 1051), parse_coord, "0123456789,.-"),
            "lon": Field((1282, 1026, 1390, 1051), parse_coord, "0123456789,.-"),
            "clock": Field((90, 964, 170, 990), parse_clock, "0123456789:"),
        },
        clean=(466, 126, 1454, 954),               # 988 x 828, symmetric about the centre
        equiv_focal_mm=None,
        note="altitude is relative to the take-off point; camera pitch/roll estimated from the horizon",
    ),
}


# ---------------------------------------------------------------------------- OCR

def _text_mask(bgr: np.ndarray) -> np.ndarray:
    """Black text on white: overlay text is bright and unsaturated."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 2] > 175) & (hsv[..., 1] < 70)).astype(np.uint8) * 255
    m = cv2.resize(m, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    _, m = cv2.threshold(m, 127, 255, cv2.THRESH_BINARY)
    return cv2.copyMakeBorder(255 - m, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)


def ocr(bgr: np.ndarray, whitelist: str, tmp: Path) -> str:
    cv2.imwrite(str(tmp), _text_mask(bgr))
    r = subprocess.run(["tesseract", str(tmp), "-", "--psm", "7", "-c", f"tessedit_char_whitelist={whitelist}"],
                       capture_output=True, text=True)
    return r.stdout.strip()


# ---------------------------------------------------------------------------- horizon

def detect_horizon(bgr: np.ndarray, rect, step_px: int = 8, rng=None) -> Optional[tuple[float, float, float]]:
    """Sky/ground boundary inside `rect` (x0, y0, x1, y1, full-frame pixels).

    Each column votes for the row where brightness drops most steeply going
    down (bright sky above, darker ground below); a RANSAC line through the
    votes ignores hills, trees and cloud edges. Returns (row at the image's
    centre column, slope dy/dx, inlier fraction) or None."""
    x0, y0, x1, y1 = rect
    g = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 2.5)
    dy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=5)
    xs = np.arange(0, g.shape[1], step_px)
    col = -dy[:, xs]                                                  # bright above dark -> positive
    rows = col.argmax(0)
    strength = col[rows, np.arange(len(xs))]
    keep = strength > max(np.percentile(strength, 30), 1e-3)
    X = xs[keep].astype(float) + x0
    Y = rows[keep].astype(float) + y0
    if len(X) < 12:
        return None
    rng = rng or np.random.default_rng(0)
    best, best_in = None, None
    for _ in range(150):
        i, j = rng.choice(len(X), 2, replace=False)
        if abs(X[j] - X[i]) < 0.2 * (x1 - x0):
            continue
        a = (Y[j] - Y[i]) / (X[j] - X[i])
        b = Y[i] - a * X[i]
        inl = np.abs(Y - (a * X + b)) < 3.0
        if best_in is None or inl.sum() > best_in.sum():
            best, best_in = (a, b), inl
    if best is None or best_in.sum() < 0.35 * len(X):
        return None
    a, b = np.polyfit(X[best_in], Y[best_in], 1)
    W = bgr.shape[1]
    return float(a * W / 2 + b), float(a), float(best_in.mean())


def horizon_to_pitch_roll(y_c: float, slope: float, f_px: float, cy: float, alt_m: float) -> tuple[float, float]:
    """Camera pitch and roll (degrees, drongo convention) from the horizon line.
    The visible horizon lies below the true horizontal by the dip angle
    (about 0.0293 deg * sqrt(height in m), with standard refraction)."""
    roll = -math.degrees(math.atan(slope))
    d = (cy - y_c) * math.cos(math.radians(roll))                   # principal point to horizon line, px
    dip = 0.0293 * math.sqrt(max(alt_m, 0.0))
    pitch = -(math.degrees(math.atan(d / f_px)) + dip)
    return pitch, roll


def _ocr_chunk(args):
    video, layout_name, frames = args
    lay = LAYOUTS[layout_name]
    cap = cv2.VideoCapture(str(video))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    sx, sy = W / lay.ref_size[0], H / lay.ref_size[1]
    tmp = Path(tempfile.mkdtemp()) / "roi.png"
    out = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, frames[0])
    cur = frames[0]
    for fi in frames:
        while cur < fi:
            cap.grab()
            cur += 1
        ok, im = cap.read()
        cur += 1
        if not ok:
            break
        rec = {"frame": fi}
        if "gimbal" not in lay.fields:                              # camera angles from the horizon
            x0, y0, x1, y1 = lay.clean
            hz = detect_horizon(im, (int(x0 * sx), int(y0 * sy), int(x1 * sx), int(y1 * sy)))
            rec["horizon_y"], rec["horizon_slope"], rec["horizon_q"] = hz if hz else (None, None, None)
        for name, f in lay.fields.items():
            x0, y0, x1, y1 = f.roi
            roi = im[int(y0 * sy):int(y1 * sy), int(x0 * sx):int(x1 * sx)]
            txt = ocr(roi, f.whitelist, tmp)
            rec[name + "_text"] = txt
            rec[name] = f.parse(txt)
        out.append(rec)
    return out


def read_overlay(video: Path, layout: str, step: int = 3, workers: int = 0, progress: bool = True,
                 frames_range: Optional[tuple[int, int]] = None) -> tuple[list, float, int]:
    if shutil.which("tesseract") is None:
        raise SystemExit("tesseract not found on PATH (see the module docstring for how to install it)")
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    i0, i1 = frames_range or (0, n)
    frames = list(range(i0, min(i1, n), step))
    workers = workers or max(1, min(8, os.cpu_count() or 2))
    chunks = [frames[k * len(frames) // workers:(k + 1) * len(frames) // workers] for k in range(workers)]
    chunks = [(video, layout, c) for c in chunks if c]
    recs = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for part in ex.map(_ocr_chunk, chunks):
            recs += part
            if progress:
                print(f"    OCR: {len(recs)}/{len(frames)} frames", flush=True)
    recs.sort(key=lambda r: r["frame"])
    return recs, fps, n


# ---------------------------------------------------------------------------- cleaning

def _consistent(t: np.ndarray, v: np.ndarray, tol: float, window_s: float = 1.0, wrap: bool = False) -> np.ndarray:
    """Accept a reading only if it lies within `tol` of a robust straight-line
    fit (Theil-Sen) to the other readings within +-window_s. An OCR digit swap
    shows up as a jump the local trajectory cannot explain."""
    ok = np.isfinite(v)
    if ok.sum() < 5:
        return ok
    vv = v.astype(float).copy()
    if wrap:
        vv[ok] = np.degrees(np.unwrap(np.radians(v[ok])))
    idx = np.where(ok)[0]
    tt, xx = t[idx], vv[idx]
    keep = np.zeros(len(idx), bool)
    for j in range(len(idx)):
        nb = np.where((np.abs(tt - tt[j]) <= window_s) & (np.arange(len(idx)) != j))[0]
        if len(nb) < 3:
            continue
        a, b = np.meshgrid(nb, nb)
        sel = a < b
        dt = tt[b[sel]] - tt[a[sel]]
        slopes = (xx[b[sel]] - xx[a[sel]])[dt > 0] / dt[dt > 0]
        slope = np.median(slopes) if len(slopes) else 0.0
        icpt = np.median(xx[nb] - slope * (tt[nb] - tt[j]))
        keep[j] = abs(xx[j] - icpt) <= tol
    ok[idx[~keep]] = False
    return ok


def build_track(recs: list, fps: float, n_frames: int, frame: Optional[LocalFrame] = None) -> tuple[list, dict]:
    t = np.array([r["frame"] * 1000.0 / fps for r in recs])
    lat = np.array([r["latlon"][0] if r["latlon"] else np.nan for r in recs])
    lon = np.array([r["latlon"][1] if r["latlon"] else np.nan for r in recs])
    agl = np.array([r["agl"] if r["agl"] is not None else np.nan for r in recs], float)
    asl = np.array([r["asl"] if r["asl"] is not None else np.nan for r in recs], float)
    hdg = np.array([r["heading"] if r["heading"] is not None else np.nan for r in recs], float)
    gp = np.array([r["gimbal"][0] if r["gimbal"] else np.nan for r in recs])
    gy = np.array([r["gimbal"][1] % 360.0 if r["gimbal"] else np.nan for r in recs])

    ok_ll = np.isfinite(lat) & np.isfinite(lon)
    if ok_ll.sum() < 2:
        raise SystemExit("could not read the position from the overlay")
    frame = frame or LocalFrame(float(np.nanmedian(lat)), float(np.nanmedian(lon)))
    en = np.full((len(t), 2), np.nan)
    en[ok_ll] = frame.to_enu(np.column_stack([lat[ok_ll], lon[ok_ll]]))
    far = np.linalg.norm(en - np.nanmedian(en, axis=0), axis=1) > 2000.0    # wrong leading digits
    en[far] = np.nan
    ts = t / 1000.0
    # tolerances: a little above the overlay's resolution (1e-5 deg ~ 1 m, 0.1 m, 0.1 deg, 1 deg)
    ok_pos = _consistent(ts, en[:, 0], 1.5) & _consistent(ts, en[:, 1], 1.5)

    # Redundancy in the overlay catches misreads that persist for seconds (this HUD
    # font's 3 and 5 are easily confused), which a local check alone accepts.
    # 1) ASL - AGL is the take-off point's elevation: constant for the flight.
    both = np.isfinite(agl) & np.isfinite(asl)
    if both.sum() >= 5:
        off = np.median(asl[both] - agl[both])
        agree = both & (np.abs(asl - agl - off) < 0.35)
        agl = np.where(agree, agl, np.nan)                          # keep readings confirmed by the other line
        asl = np.where(agree, asl, np.nan)
    ok_agl = _consistent(ts, agl, 0.6, window_s=2.0)
    ok_asl = _consistent(ts, asl, 0.6, window_s=2.0)
    ok_hdg = _consistent(ts, hdg, 3.0, wrap=True)
    # 2) gimbal yaw follows the aircraft heading with a slowly varying offset; this also
    #    settles a minus sign the OCR dropped (Y-120 read as Y 122)
    raw = np.array([r["gimbal"][1] if r["gimbal"] else np.nan for r in recs])
    if ok_hdg.sum() >= 5:
        h_i = np.degrees(np.unwrap(np.radians(hdg[ok_hdg])))
        h_all = np.interp(ts, ts[ok_hdg], h_i) % 360
        texts = [r.get("gimbal_text", "") for r in recs]
        cand = []
        for k, v in enumerate(raw):
            if not np.isfinite(v):
                cand.append([])
                continue
            c = {v % 360}
            if "-" not in texts[k].split("Y")[-1]:
                c.add((-v) % 360)                                    # minus sign possibly lost
            cand.append(sorted(c))
        d0 = np.array([min(((c - h_all[k] + 180) % 360) - 180 for c in cs) if cs else np.nan
                       for k, cs in enumerate(cand)], float)
        first = [((cs[0] - h_all[k] + 180) % 360) - 180 for k, cs in enumerate(cand) if len(cs) == 1]
        base = np.median(first) if first else 0.0
        gy = np.full(len(raw), np.nan)
        for k, cs in enumerate(cand):
            if not cs:
                continue
            nb = [((c - h_all[k] + 180) % 360) - 180 for c in cs]
            j = int(np.argmin([abs(x - base) for x in nb]))
            if abs(nb[j] - base) < 25.0:
                gy[k] = cs[j]
    ok_gp = _consistent(ts, gp, 2.5, window_s=2.0)
    ok_gy = _consistent(ts, gy, 3.5, window_s=1.5, wrap=True)

    tf = np.arange(n_frames) * 1000.0 / fps

    def interp(v, ok, wrap=False):
        if ok.sum() == 0:
            return np.full(len(tf), np.nan)
        x = v[ok]
        if wrap:
            x = np.degrees(np.unwrap(np.radians(x)))
        y = np.interp(tf, t[ok], x)
        return y % 360 if wrap else y

    E, N = interp(en[:, 0], ok_pos), interp(en[:, 1], ok_pos)
    # positions are quantised to the overlay's last digit: smooth over ~0.3 s
    k = max(1, int(round(0.3 * fps)))
    ker = np.ones(k) / k
    pad = lambda a: np.convolve(np.pad(a, (k, k), mode="edge"), ker, mode="same")[k:-k]
    E, N = pad(E), pad(N)
    A = interp(agl, ok_agl)
    M = interp(asl, ok_asl)
    Hd = interp(hdg, ok_hdg, wrap=True)
    # the overlay rounds gimbal angles to whole degrees (about 25 px at typical crops); a real
    # gimbal moves smoothly, so smooth the staircase over ~0.7 s
    ka = max(1, int(round(0.7 * fps)))
    kera = np.ones(ka) / ka
    sm = lambda a: np.convolve(np.pad(a, (ka, ka), mode="edge"), kera, mode="same")[ka:-ka]
    P = sm(interp(gp, ok_gp))
    Y = sm(np.degrees(np.unwrap(np.radians(interp(gy, ok_gy, wrap=True))))) % 360
    ll = frame.to_wgs84(np.column_stack([E, N]))
    vel = np.gradient(np.column_stack([E, N]), axis=0) * fps
    samples = [PoseSample(int(round(tf[i])), float(ll[i, 0]), float(ll[i, 1]), float(A[i]), float(Y[i]), float(P[i]), 0.0,
                          body_yaw_deg=float(Hd[i]) if np.isfinite(Hd[i]) else None,
                          alt_msl_m=float(M[i]) if np.isfinite(M[i]) else None,
                          velocity_enu_ms=(float(vel[i, 0]), float(vel[i, 1]), 0.0),
                          source=TelemetrySourceKind.MANUAL)
               for i in range(n_frames)]
    stats = {k: {"read": int(np.isfinite(v).sum()), "accepted": int(o.sum()), "of": len(t)}
             for k, v, o in (("position", lat, ok_pos), ("agl", agl, ok_agl), ("asl", asl, ok_asl),
                             ("heading", hdg, ok_hdg), ("gimbal_pitch", gp, ok_gp), ("gimbal_yaw", gy, ok_gy))}
    return samples, stats


def estimate_focal(video: Path, recs: list, fps: float, rect, min_turn_deg: float = 20.0) -> Optional[tuple[float, int]]:
    """Focal length in pixels (full frame) from turns.

    Picks pairs of frames 2-5 s apart where the heading is steady around both
    frames but differs by 20-70 deg between them (before and after a turn),
    matches SIFT features on the distant ground just below the horizon and
    finds the focal length for which a pure yaw by the heading change maps
    one set onto the other. Steady endpoints keep camera/heading lag and
    motion blur out of the estimate. Returns (median f, pairs used) or None."""
    good = sorted((r["frame"], r["heading"], r.get("horizon_y")) for r in recs if r.get("heading") is not None)
    if len(good) < 10:
        return None
    fr = np.array([g[0] for g in good])
    hd = np.degrees(np.unwrap(np.radians([g[1] for g in good])))
    hz = {g[0]: g[2] for g in good}

    def steady(k):
        near = np.abs(fr - fr[k]) <= 0.5 * fps
        return near.sum() >= 3 and np.ptp(hd[near]) <= 1.5

    pairs = []
    for a in range(len(fr)):
        if not steady(a):
            continue
        for b in range(a + 1, len(fr)):
            gap = (fr[b] - fr[a]) / fps
            if gap > 5:
                break
            if gap >= 2 and min_turn_deg <= abs(hd[b] - hd[a]) <= 70 and steady(b):
                pairs.append((a, b))
    if not pairs:
        return None
    pairs = pairs[:: max(1, len(pairs) // 25)]                       # enough, and bounded run time
    cap = cv2.VideoCapture(str(video))
    sift = cv2.SIFT_create(4000)
    x0, y0, x1, y1 = rect
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cx = W / 2.0
    grid = np.arange(0.15, 1.5, 0.0025) * W                          # 160 deg .. 37 deg horizontal FOV

    def gray(i):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, im = cap.read()
        return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if ok else None

    est, wts = [], []
    for a, b in pairs:
        A, B = gray(fr[a]), gray(fr[b])
        if A is None or B is None:
            continue
        h = hz.get(fr[a]) or (y0 + y1) / 2
        m = np.zeros_like(A)
        m[int(max(y0, h - 60)):int(min(y1, h + 140)), x0:x1] = 255
        ka, da = sift.detectAndCompute(A, m)
        kb, db = sift.detectAndCompute(B, m)
        if da is None or db is None or len(ka) < 10 or len(kb) < 10:
            continue
        g = [x for x, y in cv2.BFMatcher().knnMatch(da, db, k=2) if x.distance < 0.7 * y.distance]
        if len(g) < 15:
            continue
        pa = np.float32([ka[x.queryIdx].pt for x in g])[:, 0]
        pb = np.float32([kb[x.trainIdx].pt for x in g])[:, 0]
        dpsi = math.radians(hd[b] - hd[a])
        score = [(np.abs(cx + f * np.tan(np.arctan((pa - cx) / f) - dpsi) - pb) < 6).sum() for f in grid]
        k = int(np.argmax(score))
        if score[k] >= 15 and score[k] >= 0.6 * len(g) and 0 < k < len(grid) - 1:
            est.append(grid[k])
            wts.append(score[k])
    if not est:
        return None
    o = np.argsort(est)
    c = np.cumsum(np.array(wts)[o])
    return float(np.array(est)[o][np.searchsorted(c, c[-1] / 2)]), len(est)


def _fast_turn(ts: np.ndarray, v: np.ndarray, rate: float = 20.0) -> np.ndarray:
    """Heading readings inside a fast turn, where a straight-line fit over a
    second cannot follow: both neighbours agree with the reading's direction
    of travel at more than `rate` deg/s."""
    out = np.zeros(len(v), bool)
    idx = np.flatnonzero(np.isfinite(v))
    for a, b, c in zip(idx[:-2], idx[1:-1], idx[2:]):
        d1 = ((v[b] - v[a] + 180) % 360 - 180) / max(ts[b] - ts[a], 1e-3)
        d2 = ((v[c] - v[b] + 180) % 360 - 180) / max(ts[c] - ts[b], 1e-3)
        if np.sign(d1) == np.sign(d2) and min(abs(d1), abs(d2)) > rate and max(abs(d1), abs(d2)) < 3 * min(abs(d1), abs(d2)):
            out[b] = True
    return out


def _rate_gate(ts: np.ndarray, v: np.ndarray, rate_max: float, tol: float, wrap: bool = False) -> np.ndarray:
    """Reject runs of readings that are internally smooth but offset from the
    rest - a digit OCR keeps misreading for seconds (0 read as 6, say).

    Readings are split wherever consecutive values differ by more than any
    aircraft could change in between; the longest run is trusted and grown
    through neighbouring runs whose boundary step, measured from the trusted
    side, is physically possible."""
    idx = np.flatnonzero(np.isfinite(v))
    ok = np.zeros(len(v), bool)
    if len(idx) < 2:
        ok[idx] = True
        return ok
    def step(i, j):
        d = v[j] - v[i]
        if wrap:
            d = (d + 180) % 360 - 180
        return abs(d) <= rate_max * abs(ts[j] - ts[i]) + tol
    runs, cur = [], [idx[0]]
    for a, b in zip(idx[:-1], idx[1:]):
        if step(a, b):
            cur.append(b)
        else:
            runs.append(cur)
            cur = [b]
    runs.append(cur)
    k = max(range(len(runs)), key=lambda r: len(runs[r]))
    trusted = {k}
    for direction in (-1, 1):                                        # grow left, then right
        last = runs[k][0] if direction < 0 else runs[k][-1]
        r = k + direction
        while 0 <= r < len(runs):
            first = runs[r][-1] if direction < 0 else runs[r][0]
            if step(last, first):
                trusted.add(r)
                last = runs[r][0] if direction < 0 else runs[r][-1]
            r += direction
    for r in trusted:
        ok[runs[r]] = True
    return ok


def build_track_horizon(recs: list, fps: float, frames_range: tuple[int, int], f_px: float, img_size,
                        frame: Optional[LocalFrame] = None) -> tuple[list, dict]:
    """Telemetry for overlays without camera angles: position from separate
    lat/lon fields, height from the overlay, camera yaw = aircraft heading,
    camera pitch and roll from the horizon. Times start at frames_range[0]."""
    i0, i1 = frames_range
    W, H = img_size
    cy = H / 2.0
    t = np.array([(r["frame"] - i0) * 1000.0 / fps for r in recs])
    ts = t / 1000.0
    g = lambda k: np.array([r.get(k) if r.get(k) is not None else np.nan for r in recs], float)
    lat, lon, agl, hdg = g("lat"), g("lon"), g("agl"), g("heading")
    for v in (lat, lon):                                              # wrong leading digits
        v[np.abs(v - np.nanmedian(v)) > 0.02] = np.nan
    if np.isfinite(lat).sum() < 2 or np.isfinite(lon).sum() < 2:
        raise SystemExit("could not read the position from the overlay")
    frame = frame or LocalFrame(float(np.nanmedian(lat)), float(np.nanmedian(lon)))
    lat0, lon0 = frame.ref_lat_deg, frame.ref_lon_deg
    N = np.where(np.isfinite(lat), frame.to_enu(np.column_stack([np.nan_to_num(lat, nan=lat0), np.full(len(t), lon0)]))[:, 1], np.nan)
    E = np.where(np.isfinite(lon), frame.to_enu(np.column_stack([np.full(len(t), lat0), np.nan_to_num(lon, nan=lon0)]))[:, 0], np.nan)
    # misread digits that persist for seconds; heading misreads are isolated and the local fit catches them
    for v, rate, tol in ((E, 20.0, 2.0), (N, 20.0, 2.0), (agl, 8.0, 0.5)):   # m/s, m
        v[~_rate_gate(ts, v, rate, tol)] = np.nan
    ok_E, ok_N = _consistent(ts, E, 1.5), _consistent(ts, N, 1.5)
    ok_agl = _consistent(ts, agl, 0.6, window_s=2.0)
    ok_hdg = _consistent(ts, hdg, 3.0, wrap=True) | (np.isfinite(hdg) & _fast_turn(ts, hdg))
    tf = np.arange(i1 - i0) * 1000.0 / fps

    def interp(v, ok, wrap=False, smooth_s=0.0):
        if ok.sum() == 0:
            return np.full(len(tf), np.nan)
        x = np.degrees(np.unwrap(np.radians(v[ok]))) if wrap else v[ok]
        y = np.interp(tf, t[ok], x)
        k = int(round(smooth_s * fps))
        if k > 1:
            y = np.convolve(np.pad(y, (k, k), mode="edge"), np.ones(k) / k, mode="same")[k:-k]
        return y % 360 if wrap else y

    Ei, Ni = interp(E, ok_E, smooth_s=0.3), interp(N, ok_N, smooth_s=0.3)
    A = interp(agl, ok_agl, smooth_s=0.3)
    Hd = interp(hdg, ok_hdg, wrap=True, smooth_s=0.7)                 # whole degrees in the overlay
    # camera pitch / roll from the horizon, at each reading's own altitude
    A_at = np.interp(t, tf, A)
    pr = np.full((len(t), 2), np.nan)
    for k, r in enumerate(recs):
        if r.get("horizon_y") is not None and (r.get("horizon_q") or 0) >= 0.5:
            pr[k] = horizon_to_pitch_roll(r["horizon_y"], r["horizon_slope"], f_px, cy, A_at[k])
    ok_p = _consistent(ts, pr[:, 0], 1.0)
    ok_r = _consistent(ts, pr[:, 1], 1.0)
    P = interp(pr[:, 0], ok_p, smooth_s=0.5)
    R = interp(pr[:, 1], ok_r, smooth_s=0.5)
    ll = frame.to_wgs84(np.column_stack([Ei, Ni]))
    vel = np.gradient(np.column_stack([Ei, Ni]), axis=0) * fps
    samples = [PoseSample(int(round(tf[i])), float(ll[i, 0]), float(ll[i, 1]), float(A[i]), float(Hd[i]), float(P[i]),
                          float(R[i]), body_yaw_deg=float(Hd[i]),
                          velocity_enu_ms=(float(vel[i, 0]), float(vel[i, 1]), 0.0), source=TelemetrySourceKind.MANUAL)
               for i in range(len(tf))]
    stats = {k: {"read": int(np.isfinite(v).sum()), "accepted": int(o.sum()), "of": len(t)}
             for k, v, o in (("east (lon)", E, ok_E), ("north (lat)", N, ok_N), ("agl", agl, ok_agl),
                             ("heading", hdg, ok_hdg), ("horizon pitch", pr[:, 0], ok_p), ("horizon roll", pr[:, 1], ok_r))}
    return samples, stats


# ---------------------------------------------------------------------------- video

def crop_video(src: Path, dst: Path, rect, ref_size, crf: int = 18, start_frame: int = 0,
               n_frames: Optional[int] = None) -> tuple[int, int]:
    cap = cv2.VideoCapture(str(src))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    sx, sy = W / ref_size[0], H / ref_size[1]
    x0, y0, x1, y1 = rect
    cw, ch = int((x1 - x0) * sx) // 2 * 2, int((y1 - y0) * sy) // 2 * 2
    cx, cy = int(x0 * sx), int(y0 * sy)
    exe = find_ffmpeg()
    if exe is None:
        raise SystemExit("ffmpeg not found (pip install imageio-ffmpeg)")
    dst.parent.mkdir(parents=True, exist_ok=True)
    # select frames by index, so the clip starts exactly on the first telemetry sample
    sel = f"select='gte(n\\,{start_frame})" + (f"*lt(n\\,{start_frame + n_frames})'" if n_frames else "'")
    subprocess.run([exe, "-v", "error", "-y", "-i", str(src), "-map", "0:v:0",
                    "-vf", f"{sel},setpts=N/FRAME_RATE/TB,crop={cw}:{ch}:{cx}:{cy}", "-fps_mode", "passthrough",
                    "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p", str(dst)], check=True)
    return cw, ch


HORIZON_KEYS = ("horizon_y", "horizon_slope", "horizon_q")


def convert(video: Path, layout: str, out: Path, name: Optional[str] = None, telemetry: str = "both",
            step: int = 3, progress: bool = True, reuse_ocr: bool = False, start_s: float = 0.0,
            end_s: Optional[float] = None, equiv_focal_mm: Optional[float] = None) -> dict:
    lay = LAYOUTS[layout]
    name = name or re.sub(r"[^A-Za-z0-9_-]+", "_", video.stem).strip("_")
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    fps, n = cap.get(cv2.CAP_PROP_FPS) or 30.0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    i0 = int(round(start_s * fps))
    i1 = min(n, int(round(end_s * fps)) if end_s else n)
    horizon = "gimbal" not in lay.fields
    if progress:
        print(f"  {video.name}: reading the overlay, frames {i0}-{i1} ...", flush=True)
    csv_path = out / f"{name}.ocr.csv"
    keys = ["frame"] + [k for fld in lay.fields for k in (fld + "_text", fld)] + (list(HORIZON_KEYS) if horizon else [])
    if reuse_ocr and csv_path.is_file():
        recs = []
        for row in csv.DictReader(open(csv_path, encoding="utf-8")):
            r = {"frame": int(row["frame"])}
            for fld, f in lay.fields.items():
                r[fld + "_text"] = row[fld + "_text"]
                r[fld] = f.parse(row[fld + "_text"])
            for k in HORIZON_KEYS if horizon else ():
                r[k] = float(row[k]) if row.get(k) not in (None, "") else None
            recs.append(r)
        if progress:
            print(f"    re-parsed {len(recs)} saved OCR readings", flush=True)
    else:
        recs, fps, n = read_overlay(video, layout, step, progress=progress, frames_range=(i0, i1))
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(recs)
    sx = W / lay.ref_size[0]
    x0, y0, x1, y1 = lay.clean
    rect = (int(x0 * sx), int(y0 * H / lay.ref_size[1]), int(x1 * sx), int(y1 * H / lay.ref_size[1]))
    focal_note = ""
    if equiv_focal_mm:
        f_px = equiv_focal_mm / 36.0 * W
        focal_note = f"{equiv_focal_mm:g} mm-equivalent (given)"
    elif lay.equiv_focal_mm:
        f_px = lay.equiv_focal_mm / 36.0 * W
        focal_note = f"{lay.equiv_focal_mm:g} mm-equivalent (from the overlay layout)"
    else:
        est = estimate_focal(video, recs, fps, rect)
        if est is None:
            raise SystemExit("could not calibrate the focal length from turns; pass --equiv-focal-mm")
        f_px, n_pairs = est
        focal_note = f"{f_px / W * 36:.1f} mm-equivalent, calibrated from {n_pairs} turning frame pairs"
    if horizon:
        samples, stats = build_track_horizon(recs, fps, (i0, i1), f_px, (W, H))
    else:
        samples, stats = build_track(recs, fps, n)
        samples = [p.with_(t_ms=p.t_ms - int(round(i0 * 1000.0 / fps))) for p in samples[i0:i1]]
    frame_ms = int(round(1000.0 / fps))
    files = {}
    tmp_dir = Path(tempfile.mkdtemp(prefix="from_overlay_"))
    tmp_video = tmp_dir / f"{name}_crop.mp4"
    if progress:
        print("  cropping the video ...", flush=True)
    cw, ch = crop_video(video, tmp_video, lay.clean, lay.ref_size, start_frame=i0, n_frames=i1 - i0)
    equiv = f_px / W * 36.0
    camera = {"sensor_w_mm": round(36.0 * cw / W, 4), "focal_mm": round(equiv, 3),
              "note": f"{focal_note}; picture cropped to {cw}x{ch} of {W} px width"
                      + (f"; {lay.note}" if lay.note else "")}
    (out / f"{name}.camera.json").write_text(json.dumps(camera, indent=1), encoding="utf-8")
    if telemetry in ("srt", "both"):
        (out / "srt").mkdir(exist_ok=True)
        v = out / "srt" / f"{name}.mp4"
        shutil.copyfile(tmp_video, v)
        v.with_suffix(".SRT").write_text(write_dji_srt(samples, frame_ms), encoding="utf-8")
        files["srt"] = v
    if telemetry in ("embedded", "both"):
        (out / "embedded").mkdir(exist_ok=True)
        files["embedded"] = embed_telemetry(tmp_video, samples, out / "embedded" / f"{name}.mp4")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return {"files": files, "camera": camera, "ocr": stats, "frames": i1 - i0, "fps": fps}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--layout", choices=sorted(LAYOUTS), default="dji_overlay")
    ap.add_argument("--out", type=Path, default=Path("overlay_clips"))
    ap.add_argument("--name", help="output name (default: from the file name)")
    ap.add_argument("--telemetry", choices=["srt", "embedded", "both"], default="both")
    ap.add_argument("--step", type=int, default=3, help="read the overlay every N frames, interpolate between")
    ap.add_argument("--reuse-ocr", action="store_true", help="re-parse the saved <name>.ocr.csv instead of running OCR")
    ap.add_argument("--start", type=float, default=0.0, help="clip start, seconds into the video")
    ap.add_argument("--end", type=float, help="clip end, seconds into the video")
    ap.add_argument("--equiv-focal-mm", type=float,
                    help="35 mm-equivalent focal length of the full picture (default: from the layout, "
                         "or calibrated from turns when the layout does not know it)")
    a = ap.parse_args(argv)
    r = convert(a.video, a.layout, a.out, a.name, a.telemetry, a.step, reuse_ocr=a.reuse_ocr,
                start_s=a.start, end_s=a.end, equiv_focal_mm=a.equiv_focal_mm)
    for k, v in r["files"].items():
        print(f"  {k:9s} {v}")
    print(f"  camera    --sensor-w-mm {r['camera']['sensor_w_mm']} --focal-mm {r['camera']['focal_mm']}")
    for k, s in r["ocr"].items():
        print(f"  OCR {k:13s} read {s['read']}/{s['of']}, accepted {s['accepted']}")


if __name__ == "__main__":
    main()
