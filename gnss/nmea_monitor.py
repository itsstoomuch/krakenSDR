"""
gnss/nmea_monitor.py

Tails /tmp/gnss_nmea.nmea written by gnss-sdr and extracts GPS state
into a thread-safe dict consumed by the dashboard.

Parses:
  $GPGGA / $GNGGA  — position, fix quality, altitude, HDOP, n_sats
  $GPGSV / $GNGSV  — per-satellite C/N0 (carrier-to-noise density)
"""

import os
import os.path
import threading
import time
import logging

log = logging.getLogger(__name__)

NMEA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gnss_nmea.nmea")

# Shared state — read by dashboard, written by monitor thread
gps_state = {
    "status":   "NO DATA",   # "NO DATA" | "ACQUIRING" | "LOCKED"
    "fix":      False,
    "lat":      None,        # decimal degrees (+N / -S)
    "lon":      None,        # decimal degrees (+E / -W)
    "alt_m":    None,
    "n_sats":   0,
    "hdop":     None,
    "cn0_max":  0.0,         # dB-Hz, best satellite this epoch
    "cn0_avg":  0.0,         # dB-Hz, mean of visible satellites
}
_lock = threading.Lock()


def get_state() -> dict:
    with _lock:
        return dict(gps_state)


# ── NMEA parsers ──────────────────────────────────────────────────────────────

def _dm_to_dd(value: str, hemisphere: str) -> float | None:
    """Degrees-minutes → decimal degrees."""
    if not value:
        return None
    try:
        if hemisphere in "NS":
            d = float(value[:2])
            m = float(value[2:])
        else:
            d = float(value[:3])
            m = float(value[3:])
        dd = d + m / 60.0
        return -dd if hemisphere in "SW" else dd
    except ValueError:
        return None


def _parse_gga(parts: list[str]):
    """$GPGGA / $GNGGA — position and fix quality."""
    if len(parts) < 10:
        return
    try:
        fix_q = int(parts[6]) if parts[6] else 0
    except ValueError:
        return

    if fix_q == 0:
        with _lock:
            gps_state["fix"]    = False
            gps_state["status"] = "ACQUIRING"
        return

    lat    = _dm_to_dd(parts[2], parts[3])
    lon    = _dm_to_dd(parts[4], parts[5])
    try:
        n_sats = int(parts[7])   if parts[7]  else 0
        hdop   = float(parts[8]) if parts[8]  else None
        alt    = float(parts[9]) if parts[9]  else None
    except ValueError:
        n_sats, hdop, alt = 0, None, None

    if lat is None or lon is None:
        return

    with _lock:
        gps_state.update({
            "fix":    True,
            "lat":    lat,
            "lon":    lon,
            "alt_m":  alt,
            "n_sats": n_sats,
            "hdop":   hdop,
            "status": "LOCKED",
        })


def _parse_gsv(parts: list[str]):
    """$GPGSV / $GNGSV — C/N0 per satellite."""
    cn0_vals = []
    for i in range(4):
        idx = 7 + i * 4   # SNR field within each satellite block
        if idx < len(parts) and parts[idx].strip():
            try:
                v = float(parts[idx].split("*")[0])
                if v > 0:
                    cn0_vals.append(v)
            except ValueError:
                pass

    if not cn0_vals:
        return

    best = max(cn0_vals)
    avg  = sum(cn0_vals) / len(cn0_vals)
    with _lock:
        gps_state["cn0_max"] = max(gps_state["cn0_max"], best)
        gps_state["cn0_avg"] = avg
        if not gps_state["fix"] and gps_state["status"] == "NO DATA":
            gps_state["status"] = "ACQUIRING"


def _reset_cn0():
    with _lock:
        gps_state["cn0_max"] = 0.0
        gps_state["cn0_avg"] = 0.0


# ── Monitor thread ────────────────────────────────────────────────────────────

def _monitor_loop():
    _epoch_timer = 0.0

    while True:
        if not os.path.exists(NMEA_FILE):
            time.sleep(1.0)
            continue

        try:
            with open(NMEA_FILE, "r") as f:
                f.seek(0, 2)   # start from end (tail -f style)
                while True:
                    line = f.readline()
                    if not line:
                        time.sleep(0.05)
                        now = time.monotonic()
                        if now - _epoch_timer > 1.0:
                            _epoch_timer = now
                            _reset_cn0()   # reset epoch max so stale values decay
                        continue

                    _epoch_timer = time.monotonic()
                    line = line.strip()
                    if not line.startswith("$"):
                        continue

                    parts = line.split(",")
                    tag   = parts[0]

                    if tag in ("$GPGGA", "$GNGGA"):
                        _parse_gga(parts)
                    elif tag in ("$GPGSV", "$GNGSV"):
                        _parse_gsv(parts)

        except Exception as exc:
            log.warning("NMEA monitor: %s — retrying", exc)
            time.sleep(2.0)


def start():
    """Launch the NMEA monitor in a daemon thread."""
    t = threading.Thread(target=_monitor_loop, daemon=True, name="nmea-monitor")
    t.start()
    log.info("NMEA monitor started (watching %s)", NMEA_FILE)
