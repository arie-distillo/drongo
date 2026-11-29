"""Semi-synthetic clips from telemetry-overlay footage: parsing and cleaning of
OCR readings. OCR itself (tesseract) is not needed here: readings are printed
in the overlay's format from a known flight, then corrupted the way OCR
actually misreads this HUD font."""
import numpy as np
import pytest

from drongo import LocalFrame
from testbed.synth.from_overlay import LAYOUTS, build_track, parse_decimal, parse_gimbal, parse_latlon

LAY = LAYOUTS["dji_overlay"]
FPS = 30.0


def test_parsers_accept_only_well_formed_readings():
    assert parse_latlon("42. 21299°N | 71. 33722°W") == (42.21299, -71.33722)
    assert parse_latlon("42.241281°N | 74. 33832°W") is None             # inserted digit
    assert parse_decimal("072. 7°", 0, 360, "3") == 72.7
    assert parse_decimal("335.4.", -50, 1000) is None                    # stray characters
    assert parse_gimbal("P.59° Y85°") == (-59.0, 85.0)                   # minus read as '.'
    assert parse_gimbal("P-54° Y-160° |") is None


def _flight(n=600):
    t = np.arange(0, n, 3) / FPS
    fr = LocalFrame(42.2128, -71.3380)
    en = np.column_stack([3.0 * t, 1.5 * t])                              # 3.4 m/s
    ll = fr.to_wgs84(en)
    hdg = (100.0 + 4.0 * t) % 360
    truth = dict(t=t, lat=ll[:, 0], lon=ll[:, 1], agl=30.0 + 0.2 * t, hdg=hdg,
                 gy=(hdg + 12.0) % 360, gp=np.full(len(t), -55.0))
    recs = []
    for k in range(len(t)):
        gy = truth["gy"][k]
        gy_txt = gy if gy <= 180 else gy - 360                            # overlay prints -180..180
        texts = {"latlon": f"{truth['lat'][k]:.5f}°N | {abs(truth['lon'][k]):.5f}°W",
                 "heading": f"{truth['hdg'][k]:05.1f}°", "agl": f"{truth['agl'][k]:.1f}",
                 "asl": f"{truth['agl'][k] + 12.7:.1f}", "gimbal": f"P-55° Y{gy_txt:.0f}°"}
        recs.append({"frame": k * 3, **{f + "_text": v for f, v in texts.items()}})
    return truth, recs


def _parse(recs):
    for r in recs:
        for f, fld in LAY.fields.items():
            r[f] = fld.parse(r[f + "_text"])
    return recs


def test_misreads_are_rejected_or_corrected():
    truth, recs = _flight()
    rng = np.random.default_rng(0)
    # persistent 3->5 misreads of altitude (1 s), a lost minus sign on gimbal yaw,
    # a 1->4 swap in the last digit of longitude, a 5->3 misread of pitch
    for k in range(40, 50):
        recs[k]["agl_text"] = recs[k]["agl_text"].replace("3", "5", 1)
    for k in rng.choice(len(recs), 15, replace=False):
        recs[k]["gimbal_text"] = recs[k]["gimbal_text"].replace("Y-", "Y ")
    for k in rng.choice(len(recs), 15, replace=False):
        s = recs[k]["latlon_text"]
        i = s.rindex("°W") - 1
        recs[k]["latlon_text"] = s[:i] + {"1": "4", "4": "1"}.get(s[i], "4") + s[i + 1:]
    for k in range(120, 126):
        recs[k]["gimbal_text"] = recs[k]["gimbal_text"].replace("P-55", "P-35")
    samples, stats = build_track(_parse(recs), FPS, 600)
    t = np.array([p.t_ms for p in samples]) / 1000.0
    agl = np.array([p.alt_agl_m for p in samples])
    assert np.max(np.abs(agl - (30.0 + 0.2 * t))) < 0.3
    yaw_err = (np.array([p.gimbal_yaw_deg for p in samples]) - (100.0 + 4.0 * t + 12.0) + 180) % 360 - 180
    assert np.max(np.abs(yaw_err[15:-15])) < 1.5
    assert np.max(np.abs(np.array([p.gimbal_pitch_deg for p in samples]) + 55.0)) < 0.5
    fr = LocalFrame(42.2128, -71.3380)
    en = fr.to_enu([[p.lat_deg, p.lon_deg] for p in samples])
    pos_err = np.linalg.norm(en - np.column_stack([3.0 * t, 1.5 * t]), axis=1)
    assert np.percentile(pos_err[15:-15], 95) < 1.0                      # quantisation is ~1 m


# ---------------------------------------------------------------- overlays without camera angles

def test_dashware_parsers():
    from testbed.synth.from_overlay import parse_clock, parse_coord, parse_int
    assert parse_coord("49,665386") == 49.665386
    assert parse_coord("49,66538") is None                               # dropped digit
    assert parse_coord("8.637318") == 8.637318
    assert parse_int("212", 0, 360) == 212
    assert parse_int("2l2", 0, 360) is None
    assert parse_int("412", 0, 360) is None
    assert parse_clock("3:24") == 204
    assert parse_clock("3:84") is None


@pytest.mark.parametrize("pitch,roll", [(-3.0, 0.0), (-12.0, 4.0), (-6.0, -7.0)])
def test_camera_angles_from_the_horizon(pitch, roll):
    """Draw the horizon where drongo's own geometry puts it for a known pose,
    detect it in the picture, and get the pose back."""
    import cv2
    from drongo import CameraModel, FrameGeometry, PoseSample
    from testbed.synth.from_overlay import detect_horizon, horizon_to_pitch_roll

    W, H = 1920, 1080
    cam = CameraModel(36.0, 14.5)
    fr = LocalFrame(49.66, 8.64)
    pose = PoseSample(0, 49.66, 8.64, 100.0, 30.0, pitch, roll)
    g = FrameGeometry.from_pose(pose, cam, W, H, fr)
    az = np.radians(30.0 + np.array([-40.0, 40.0]))                       # far points either side of the view axis
    far = g.en_to_pixel(1e7 * np.column_stack([np.sin(az), np.cos(az)]), -100.0)   # at camera height: true horizontal
    (xa, ya), (xb, yb) = far
    slope = (yb - ya) / (xb - xa)
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[0:H, 0:W]
    line = ya + slope * (xx - xa)
    img = np.where(yy < line, 200 + 30 * (yy / H), 90 + rng.normal(0, 18, (H, W)))
    for _ in range(25):                                                   # fields and houses below the horizon
        x, y = rng.integers(300, 1600), rng.integers(int(line.max()) + 40, H - 50)
        cv2.rectangle(img, (int(x), int(y)), (int(x) + 60, int(y) + 20), float(rng.integers(40, 170)), -1)
    bgr = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    hz = detect_horizon(bgr, (466, 60, 1454, 954))
    assert hz is not None
    y_c, s, q = hz
    assert abs(y_c - (ya + slope * (W / 2 - xa))) < 2.0 and q > 0.8
    p, r = horizon_to_pitch_roll(y_c, s, cam.focal_mm / 36.0 * W, H / 2, alt_m=0.0)
    assert abs(p - pitch) < 0.3 and abs(r - roll) < 0.3


def test_rate_gate_drops_a_persistent_misread_digit():
    """'108,7' read as '168,7' for five seconds: smooth within itself, but no
    aircraft climbs 60 m in a tenth of a second."""
    from testbed.synth.from_overlay import _rate_gate
    ts = np.arange(0, 20, 0.1)
    v = 120.0 - 2.0 * ts                                                   # steady 2 m/s descent
    bad = (ts > 8) & (ts < 13)
    v_read = np.where(bad, v + 60.0, v)
    ok = _rate_gate(ts, v_read, rate_max=8.0, tol=0.5)
    assert not ok[bad].any() and ok[~bad].all()
