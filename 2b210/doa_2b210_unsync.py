#!/usr/bin/env python3
"""
doa_2b210_unsync.py  —  DOA with two unsynchronised USRP B210s

Each B210 runs its own TCXO.  At startup the inter-device phase offset is
random; over time the two clocks drift relative to each other, causing the
apparent DOA to wander even if the signal and antennas are stationary.

This script makes that drift visible so you can see exactly what "no sync"
means before adding a shared 10 MHz reference.

Usage
-----
    python3 2b210/doa_2b210_unsync.py
    python3 2b210/doa_2b210_unsync.py --freq 2.4e9 --d 0.0625
    python3 2b210/doa_2b210_unsync.py --dev0 "serial=ABC123" --dev1 "serial=DEF456"
    python3 2b210/doa_2b210_unsync.py --list   # list connected B210s and exit
"""

import sys
import os
import time
import threading
import argparse
import numpy as np
import matplotlib
matplotlib.use("Qt5Agg")
import matplotlib.pyplot as plt

try:
    import uhd
except ImportError:
    sys.exit("[ERROR] UHD Python bindings not found.\n"
             "        sudo apt install python3-uhd uhd-host")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dsp.covariance import compute_covariance
from dsp.music import music_spectrum, find_top_peaks

# ── CLI ───────────────────────────────────────────────────────────────────────
ap = argparse.ArgumentParser(description=__doc__,
                             formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--freq",   type=float, default=1.575420e9,
                help="Centre frequency Hz (default: GPS L1 1575.42 MHz)")
ap.add_argument("--rate",   type=float, default=4e6,
                help="Sample rate sps (default: 4 MSPS)")
ap.add_argument("--gain",   type=float, default=40.0,
                help="RX gain dB (default: 40)")
ap.add_argument("--d",      type=float, default=0.095,
                help="Antenna separation metres (default: 0.095 = λ/2 @ GPS L1)")
ap.add_argument("--frame",  type=int,   default=8192,
                help="Samples per processing frame (default: 8192)")
ap.add_argument("--dev0",   type=str,   default="num=0",
                help="UHD device args for B210 #0 (default: num=0)")
ap.add_argument("--dev1",   type=str,   default="num=1",
                help="UHD device args for B210 #1 (default: num=1)")
ap.add_argument("--list",   action="store_true",
                help="List connected UHD devices and exit")
args = ap.parse_args()

# ── Device listing ─────────────────────────────────────────────────────────
if args.list:
    devs = uhd.find("")
    if not devs:
        print("No UHD devices found.")
    else:
        print(f"{len(devs)} device(s) found:")
        for i, d in enumerate(devs):
            print(f"  [{i}]  {d}")
    sys.exit(0)

FREQ       = args.freq
RATE       = args.rate
GAIN       = args.gain
D          = args.d
FRAME_SIZE = args.frame
WAVELENGTH = 3e8 / FREQ
AZ_GRID    = np.arange(-90.0, 90.5, 0.5)

# Precompute 2-element ULA steering table  shape (n_angles, 2)
_steering_table = np.array([
    [1.0, np.exp(-1j * 2 * np.pi * D * np.sin(np.deg2rad(az)) / WAVELENGTH)]
    for az in AZ_GRID
], dtype=np.complex128)


# ── Open a single B210, one channel ──────────────────────────────────────────
def open_usrp(dev_args: str, label: str):
    print(f"[{label}] Opening ({dev_args})…")
    u = uhd.usrp.MultiUSRP(dev_args)
    u.set_rx_rate(RATE)
    u.set_rx_freq(uhd.types.TuneRequest(FREQ), 0)
    u.set_rx_gain(GAIN, 0)
    st = uhd.usrp.StreamArgs("fc32", "sc16")
    st.channels = [0]
    streamer = u.get_rx_stream(st)
    actual_rate = u.get_rx_rate()
    actual_freq = u.get_rx_freq(0)
    actual_gain = u.get_rx_gain(0)
    print(f"[{label}] freq={actual_freq/1e6:.3f} MHz  "
          f"gain={actual_gain:.1f} dB  rate={actual_rate/1e6:.3f} MSPS")
    return u, streamer


print("=" * 60)
print("  2× B210 DOA  —  NO SYNC")
print(f"  freq={FREQ/1e6:.3f} MHz  d={D*100:.1f} cm  rate={RATE/1e6:.1f} MSPS")
print("=" * 60)

usrp0, stream0 = open_usrp(args.dev0, "B210-0")
usrp1, stream1 = open_usrp(args.dev1, "B210-1")

# ── Shared state ──────────────────────────────────────────────────────────────
_lock   = threading.Lock()
_frames = [None, None]      # latest complete frame per device
_running = True


# ── Reader thread (one per B210) ─────────────────────────────────────────────
def reader(streamer, usrp, idx: int, label: str):
    chunk = 4096
    buf   = np.zeros((1, chunk), dtype=np.complex64)
    accum = np.zeros(FRAME_SIZE, dtype=np.complex64)
    ptr   = 0
    meta  = uhd.types.RXMetadata()

    cmd = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)
    cmd.stream_now = False
    cmd.time_spec  = usrp.get_time_now() + uhd.types.TimeSpec(0.2)
    streamer.issue_stream_cmd(cmd)
    print(f"[{label}] Streaming started.")

    while _running:
        try:
            n = streamer.recv(buf, meta)
        except Exception as exc:
            if _running:
                print(f"[{label}] recv error: {exc}")
            break

        if meta.error_code not in (
            uhd.types.RXMetadataErrorCode.none,
            uhd.types.RXMetadataErrorCode.overflow,
        ):
            continue
        if n <= 0:
            continue

        rem  = FRAME_SIZE - ptr
        copy = min(n, rem)
        accum[ptr:ptr + copy] = buf[0, :copy]
        ptr += copy

        if ptr >= FRAME_SIZE:
            with _lock:
                _frames[idx] = accum.copy()
            excess = n - copy
            if excess > 0:
                accum[:excess] = buf[0, copy:copy + excess]
                ptr = excess
            else:
                ptr = 0


t0 = threading.Thread(target=reader, args=(stream0, usrp0, 0, "B210-0"), daemon=True)
t1 = threading.Thread(target=reader, args=(stream1, usrp1, 1, "B210-1"), daemon=True)
t0.start()
t1.start()

# ── History buffers ───────────────────────────────────────────────────────────
HIST_LEN   = 200          # number of DOA estimates to keep
doa_history = []
phase_history = []        # raw inter-element phase (radians) — shows raw drift
t_history   = []
t_start     = time.time()

# ── Build figure ──────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(12, 10), facecolor="#0d0d0d")

_DARK   = "#0d0d0d"
_PANEL  = "#111111"
_TEAL   = "#00ccaa"
_RED    = "#ff4444"
_AMBER  = "#ffaa00"
_GREY   = "#555555"
_GREEN  = "#44ff88"

JAMMER_THRESHOLD_DB = 5.0   # peak-to-floor gap to declare jammer detected

# ── Status banner (top) ───────────────────────────────────────────────────────
ax_banner = fig.add_axes([0.0, 0.91, 1.0, 0.09])
ax_banner.set_axis_off()
ax_banner.set_facecolor(_DARK)
txt_banner = ax_banner.text(
    0.5, 0.5,
    f"NO SIGNAL   |   f={FREQ/1e6:.3f} MHz   d={D*100:.1f} cm   {RATE/1e6:.0f} MSPS   (NO SYNC)",
    ha="center", va="center", transform=ax_banner.transAxes,
    fontsize=14, fontweight="bold", color="#555555",
    bbox=dict(boxstyle="round,pad=0.4", facecolor="#1a1a1a", edgecolor="#333333")
)

gs = fig.add_gridspec(3, 1, hspace=0.45, top=0.89, bottom=0.06,
                      left=0.08, right=0.96)
ax_music  = fig.add_subplot(gs[0])
ax_doa    = fig.add_subplot(gs[1])
ax_phase  = fig.add_subplot(gs[2])

def _style(ax, title, xlabel, ylabel, ylim, yticks=None):
    ax.set_facecolor(_PANEL)
    ax.set_title(title, color="white", fontsize=10, fontweight="bold", pad=4)
    ax.set_xlabel(xlabel, color="#aaaaaa", fontsize=9)
    ax.set_ylabel(ylabel, color="#aaaaaa", fontsize=9)
    ax.tick_params(colors="#777777", labelsize=8)
    for sp in ax.spines.values():
        sp.set_edgecolor(_GREY)
    ax.set_ylim(*ylim)
    if yticks is not None:
        ax.set_yticks(yticks)
    ax.grid(True, color=_GREY, linestyle="--", alpha=0.4)

_style(ax_music, "MUSIC Pseudospectrum",
       "Angle (°)", "Power (dB, norm.)", (-60, 5))
ax_music.set_xlim(-90, 90)
ax_music.set_xticks(range(-90, 91, 15))

_style(ax_doa, "DOA Estimate Over Time  (chaotic = no sync between B210s)",
       "Time (s)", "DOA estimate (°)", (-90, 90),
       yticks=range(-90, 91, 30))

_style(ax_phase, "Raw Inter-Element Phase  (rapid wrap = TCXO clock drift)",
       "Time (s)", "Phase (rad)", (-np.pi, np.pi),
       yticks=[-np.pi, -np.pi/2, 0, np.pi/2, np.pi])
ax_phase.set_yticklabels(["-π", "-π/2", "0", "π/2", "π"])

# ── SNR meter text inside MUSIC panel ────────────────────────────────────────
txt_snr = ax_music.text(0.02, 0.95, "Peak-to-floor: — dB",
                         transform=ax_music.transAxes,
                         fontsize=10, fontweight="bold", color="#aaaaaa", va="top")
txt_doa = ax_music.text(0.02, 0.72, "DOA: —",
                         transform=ax_music.transAxes,
                         fontsize=13, fontweight="bold", color=_RED, va="top")

# Lines
ln_music,  = ax_music.plot(AZ_GRID, np.zeros(len(AZ_GRID)),
                            color=_TEAL, lw=2.5, label="MUSIC")
vl_doa_m   = ax_music.axvline(0, color=_RED, ls="--", lw=2,
                               label="Est. DOA", visible=False)
ax_music.legend(loc="upper right", fontsize=8,
                facecolor="#1a1a1a", labelcolor="white")

ln_doa,   = ax_doa.plot([], [], "o-", color=_RED, ms=2, lw=1.2,
                         label="DOA (no sync)")
ax_doa.axhline(0, color="#44aa44", ls=":", lw=1, label="Boresight (0°)")
ax_doa.legend(loc="upper right", fontsize=8,
              facecolor="#1a1a1a", labelcolor="white")

ln_phase, = ax_phase.plot([], [], "-", color=_AMBER, lw=1.2,
                           label="Phase(ch1) − Phase(ch0)")
ax_phase.axhline(0, color=_GREY, ls="--", lw=1)
ax_phase.legend(loc="upper right", fontsize=8,
                facecolor="#1a1a1a", labelcolor="white")


# ── Animation callback ────────────────────────────────────────────────────────
def _animate(_):
    with _lock:
        f0 = _frames[0]
        f1 = _frames[1]

    if f0 is None or f1 is None:
        print(f"[DBG] waiting for frames: f0={'ok' if f0 is not None else 'None'} "
              f"f1={'ok' if f1 is not None else 'None'}", end="\r")
        return

    try:
        X  = np.stack([f0.astype(np.complex128),
                       f1.astype(np.complex128)])
        R  = compute_covariance(X)
        sp = music_spectrum(R, _steering_table, n_signals=1)
        peaks = find_top_peaks(sp, AZ_GRID, n_signals=1)
        doa   = float(peaks[0]) if len(peaks) else 0.0

        # Raw inter-element phase (no DOA model — just the raw phase diff)
        raw_phase = float(np.angle(np.mean(f1.astype(np.complex128)
                                           * f0.astype(np.complex128).conj())))
    except Exception as exc:
        print(f"[DBG] DSP error: {exc}")
        return

    # Peak-to-floor SNR — key indicator for jammer present/absent
    noise_floor = float(np.median(sp))          # ~0 dB when no signal
    peak_db     = float(sp.max())               # always 0 dB (normalised)
    snr         = peak_db - noise_floor         # >0 means a real peak exists

    jammer_detected = snr > JAMMER_THRESHOLD_DB

    # Update banner
    if jammer_detected:
        txt_banner.set_text(
            f"⚡ JAMMER DETECTED   DOA ≈ {doa:+.1f}°   "
            f"SNR {snr:.1f} dB   (unreliable — NO SYNC)")
        txt_banner.set_color(_RED)
        txt_banner.get_bbox_patch().set_facecolor("#2a0000")
        txt_banner.get_bbox_patch().set_edgecolor(_RED)
    else:
        txt_banner.set_text(
            f"NO SIGNAL   |   f={FREQ/1e6:.3f} MHz   "
            f"d={D*100:.1f} cm   {RATE/1e6:.0f} MSPS   (NO SYNC)")
        txt_banner.set_color("#555555")
        txt_banner.get_bbox_patch().set_facecolor("#1a1a1a")
        txt_banner.get_bbox_patch().set_edgecolor("#333333")

    # Update MUSIC plot
    ln_music.set_ydata(sp)
    ln_music.set_color(_RED if jammer_detected else _TEAL)
    vl_doa_m.set_xdata([doa])
    vl_doa_m.set_visible(jammer_detected)
    txt_snr.set_text(f"Peak-to-floor: {snr:.1f} dB  "
                     f"({'JAMMER' if jammer_detected else 'noise'})")
    txt_snr.set_color(_RED if jammer_detected else "#aaaaaa")
    txt_doa.set_text(f"DOA: {doa:+.1f}°" if jammer_detected else "DOA: —")
    txt_doa.set_color(_RED if jammer_detected else "#555555")

    # Append history
    t = time.time() - t_start
    doa_history.append(doa)
    phase_history.append(raw_phase)
    t_history.append(t)
    if len(t_history) > HIST_LEN:
        del doa_history[0]
        del phase_history[0]
        del t_history[0]

    if len(t_history) > 1:
        xmin = max(0.0, t_history[-1] - HIST_LEN * 0.1)
        xmax = max(xmin + 10, t_history[-1])
        for ax in (ax_doa, ax_phase):
            ax.set_xlim(xmin, xmax)

    ln_doa.set_data(t_history, doa_history)
    ln_phase.set_data(t_history, phase_history)
    fig.canvas.draw_idle()


print("\n[INFO] Close the plot window to stop.\n")
print("What to look for:")
print("  · DOA estimate jumping randomly   → random phase offset at startup")
print("  · DOA estimate drifting slowly    → TCXO frequency difference (~1-2 ppm)")
print("  · Phase plot ramping up/down      → direct view of clock drift")
print("  · DOA stable but wrong value      → fixed offset, clocks happen to be close\n")

plt.show(block=False)
fig.canvas.draw()
fig.canvas.flush_events()

print("[INFO] Window open — Ctrl+C to stop.\n")
n_frames = 0
try:
    while True:
        _animate(None)
        fig.canvas.draw()
        fig.canvas.flush_events()
        time.sleep(0.1)
        n_frames += 1
        if n_frames % 20 == 0:
            with _lock:
                got = (_frames[0] is not None, _frames[1] is not None)
            print(f"[INFO] frames: B210-0={'ok' if got[0] else 'wait'}  "
                  f"B210-1={'ok' if got[1] else 'wait'}  "
                  f"updates={n_frames}", end="\r")
except KeyboardInterrupt:
    print("\n[INFO] Stopped by user.")

_running = False
try:
    stop = uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont)
    stream0.issue_stream_cmd(stop)
    stream1.issue_stream_cmd(stop)
except Exception:
    pass
