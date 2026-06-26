#!/usr/bin/env python3
"""
doa_4ant.py — 4-antenna GPS jammer DOA with two unsynchronised B210s

Each B210 provides 2 RX channels. Intra-device channels share one LO
(phase-coherent). Cross-device channels have independent TCXOs.

Array layout (assumed 4-element ULA, spacing d between all elements):
    Rx0       Rx1       Rx2       Rx3
  B210-0 CH0  B210-0 CH1  B210-1 CH0  B210-1 CH1

Phase expectations after calibration:
  Rx0↔Rx1  : B210-0 internal — stable (shared LO, only hardware offset)
  Rx2↔Rx3  : B210-1 internal — stable (shared LO, only hardware offset)
  cross-dev : B210-0↔B210-1  — drifts before cal, stable after cal

Calibration:
  Stage 1 (auto):   FFT-based Δf estimation, applied to BOTH B210-1 channels.
  Stage 2 (SPACE):  Average complex phasor → φ₀ per channel vs Rx0 reference.

Usage:
    python3 2b210/doa_4ant.py \\
        --dev0 "serial=34D04E6" --dev1 "serial=34D126B"

    # with reference source at known angle for phase cal:
    python3 2b210/doa_4ant.py \\
        --dev0 "serial=34D04E6" --dev1 "serial=34D126B" --ref-az 0

Keys:
    SPACE / c  →  start phase calibration (after Δf converges ~2 s)
    q          →  quit
"""

import sys
import os
import time
import threading
import argparse
import numpy as np
import matplotlib
matplotlib.use(os.environ.get("MPLBACKEND", "TkAgg"))
import matplotlib.pyplot as plt
plt.ion()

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
ap.add_argument("--freq",    type=float, default=1.575420e9,
                help="Centre frequency in Hz (default GPS L1)")
ap.add_argument("--rate",    type=float, default=4e6)
ap.add_argument("--gain",    type=float, default=40.0)
ap.add_argument("--d",       type=float, default=0.095,
                help="ULA element spacing in metres (default 0.095 m ≈ λ/2 GPS L1)")
ap.add_argument("--frame",   type=int,   default=8192)
ap.add_argument("--dev0",    type=str,   default="num=0",
                help="UHD device string for B210-0 (e.g. serial=34D04E6)")
ap.add_argument("--dev1",    type=str,   default="num=1",
                help="UHD device string for B210-1 (e.g. serial=34D126B)")
ap.add_argument("--ref-az",  type=float, default=0.0,
                help="True azimuth of calibration source in degrees (default 0° = boresight)")
ap.add_argument("--cal-dur", type=float, default=3.0,
                help="Phase calibration window in seconds (default 3)")
ap.add_argument("--list",    action="store_true", help="List UHD devices and exit")
args = ap.parse_args()

if args.list:
    devs = uhd.find("")
    print(f"{len(devs)} device(s) found:")
    for i, d in enumerate(devs):
        print(f"  [{i}]  {d}")
    sys.exit(0)

FREQ       = args.freq
RATE       = args.rate
GAIN       = args.gain
D          = args.d
FRAME_SIZE = args.frame
CAL_DUR    = args.cal_dur
REF_AZ     = args.ref_az
WAVELENGTH = 3e8 / FREQ

# Geometric phase at each ULA element (0, d, 2d, 3d) relative to element 0
REF_PHASE_GEO = np.array([
    2*np.pi * k * D * np.sin(np.deg2rad(REF_AZ)) / WAVELENGTH
    for k in range(4)
])

AZ_GRID = np.arange(-90.0, 90.5, 0.5)

# 4-element ULA steering table, shape (181, 4)
# row i = [1, e^{-jψᵢ}, e^{-j2ψᵢ}, e^{-j3ψᵢ}]  where ψᵢ = 2πd·sin(azᵢ)/λ
_steering_table = np.exp(
    -1j * np.outer(
        2*np.pi * D * np.sin(np.deg2rad(AZ_GRID)) / WAVELENGTH,
        np.arange(4)
    )
).astype(np.complex128)

_t_ramp    = np.arange(FRAME_SIZE) / RATE
JAMMER_DB  = 5.0   # dB above median to call it a jammer


# ── Stage 1: FFT-based Δf estimator ──────────────────────────────────────────
_FREQ_EST_FRAMES = 16
_freq_accum      = np.zeros(FRAME_SIZE * _FREQ_EST_FRAMES, dtype=np.complex128)
_freq_accum_ptr  = 0
_freq_offset_hz  = 0.0
_freq_lock       = threading.Lock()
_FREQ_EMA_ALPHA  = 0.08


def _update_freq_estimate(cross_frame: np.ndarray):
    """Rolling-buffer FFT with Jacobsen sub-bin interpolation + EMA."""
    global _freq_accum, _freq_accum_ptr, _freq_offset_hz
    N = len(_freq_accum)
    _freq_accum = np.roll(_freq_accum, -FRAME_SIZE)
    _freq_accum[-FRAME_SIZE:] = cross_frame
    _freq_accum_ptr += 1
    if _freq_accum_ptr < _FREQ_EST_FRAMES:
        return
    spec  = np.abs(np.fft.fft(_freq_accum))
    freqs = np.fft.fftfreq(N, 1.0 / RATE)
    pk    = int(np.argmax(spec))
    if 0 < pk < N - 1:
        a, b, c = spec[pk-1], spec[pk], spec[pk+1]
        den    = a - 2*b + c
        frac   = 0.5*(a-c)/den if den != 0 else 0.0
        frac   = float(np.clip(frac, -0.5, 0.5))
        raw_df = float(freqs[pk]) + frac * (freqs[1] - freqs[0])
    else:
        raw_df = float(freqs[pk])
    with _freq_lock:
        prev = _freq_offset_hz
        _freq_offset_hz = prev + _FREQ_EMA_ALPHA * (raw_df - prev)


def _get_freq_corr(n: int) -> np.ndarray:
    with _freq_lock:
        df = _freq_offset_hz
    return np.exp(-1j * 2*np.pi*df*_t_ramp[:n])


# ── Stage 2: Per-channel phase calibration ────────────────────────────────────
_cal_lock = threading.Lock()
_cal = {
    'state':      'idle',       # 'idle' | 'collecting' | 'valid'
    'phi0':       np.zeros(4),  # stored offsets for ch1, ch2, ch3 (ch0 = ref)
    'started_at': 0.0,
    'samples':    [[], [], [], []],
}


def _start_cal():
    with _cal_lock:
        _cal.update(state='collecting', started_at=time.time(),
                    samples=[[], [], [], []])
    print(f"\n[CAL] Collecting {CAL_DUR:.1f} s  (ref_az={REF_AZ:+.1f}°)…")


def _finish_cal():
    with _cal_lock:
        samps = [list(s) for s in _cal['samples']]
    if any(len(s) < 4 for s in samps[1:]):
        with _cal_lock:
            _cal['state'] = 'idle'
        print("[CAL] Too few samples — retry")
        return
    phi0 = np.zeros(4)
    for k in range(1, 4):
        phi_meas = float(np.angle(np.mean(samps[k])))
        phi0[k]  = phi_meas - REF_PHASE_GEO[k]
    with _cal_lock:
        _cal['phi0']  = phi0
        _cal['state'] = 'valid'
    print(f"[CAL] Done  φ[1]={np.rad2deg(phi0[1]):+.1f}°  "
          f"φ[2]={np.rad2deg(phi0[2]):+.1f}°  φ[3]={np.rad2deg(phi0[3]):+.1f}°")


# ── Hardware ──────────────────────────────────────────────────────────────────
def open_usrp(dev_args, label):
    print(f"[{label}] Opening ({dev_args})…")
    u = uhd.usrp.MultiUSRP(dev_args)
    u.set_rx_rate(RATE)
    for ch in [0, 1]:
        u.set_rx_freq(uhd.types.TuneRequest(FREQ), ch)
        u.set_rx_gain(GAIN, ch)
    st = uhd.usrp.StreamArgs("fc32", "sc16")
    st.channels = [0, 1]
    streamer = u.get_rx_stream(st)
    print(f"[{label}] CH0: {u.get_rx_freq(0)/1e6:.4f} MHz  {u.get_rx_gain(0):.0f} dB")
    print(f"[{label}] CH1: {u.get_rx_freq(1)/1e6:.4f} MHz  {u.get_rx_gain(1):.0f} dB")
    print(f"[{label}] Rate: {u.get_rx_rate()/1e6:.3f} MSPS  channels=[0,1]")
    return u, streamer


print("=" * 64)
print("  4-ANT B210 DOA  —  2× B210 dual-channel  +  MUSIC  +  MVDR")
print(f"  {FREQ/1e6:.5f} MHz  |  d={D*100:.1f} cm  |  "
      f"{RATE/1e6:.1f} MSPS  |  ref_az={REF_AZ:+.1f}°")
print("=" * 64)

usrp0, stream0 = open_usrp(args.dev0, "B210-0")
usrp1, stream1 = open_usrp(args.dev1, "B210-1")

_lock    = threading.Lock()
_frames  = [None, None, None, None]   # Rx0 Rx1 (B210-0)  Rx2 Rx3 (B210-1)
_running = True


def reader(streamer, usrp, base_idx, label):
    chunk = 4096
    buf   = np.zeros((2, chunk), dtype=np.complex64)
    accum = np.zeros((2, FRAME_SIZE), dtype=np.complex64)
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
        accum[:, ptr:ptr+copy] = buf[:, :copy]
        ptr += copy
        if ptr >= FRAME_SIZE:
            with _lock:
                _frames[base_idx]   = accum[0].copy()   # CH0
                _frames[base_idx+1] = accum[1].copy()   # CH1
            excess = n - copy
            if excess > 0:
                accum[:, :excess] = buf[:, copy:copy+excess]
                ptr = excess
            else:
                ptr = 0


t0 = threading.Thread(target=reader, args=(stream0, usrp0, 0, "B210-0"), daemon=True)
t1 = threading.Thread(target=reader, args=(stream1, usrp1, 2, "B210-1"), daemon=True)
t0.start()
t1.start()

# ── History buffers ───────────────────────────────────────────────────────────
HIST_LEN   = 200
DOA_SMOOTH = 30
doa_hist   = []
t_hist     = []
t_start    = time.time()

PHASE_HIST = 120
PAIR_IDXS  = [(0, 1), (2, 3), (0, 2), (0, 3), (1, 2), (1, 3)]
ph_hists   = [[] for _ in range(6)]
ph_t_hist  = []

# FFT display state
FREQS_ABS  = (np.fft.fftshift(np.fft.fftfreq(FRAME_SIZE, 1.0/RATE)) + FREQ) / 1e6  # MHz
DS         = 4
_fft_win   = np.hanning(FRAME_SIZE)
_cross_ema = [np.zeros(FRAME_SIZE, dtype=np.complex128) for _ in range(6)]
_CROSS_A   = 0.20

# ── Colors ────────────────────────────────────────────────────────────────────
_DARK  = "#0d0d0d"
_PANEL = "#111111"
_GREY  = "#444444"
_RED   = "#ff4444"
_AMBER = "#ffaa00"
_GREEN = "#44ff88"
_TEAL  = "#00ccaa"

# Antenna colors: blue, cyan, red, magenta (matches reference image style)
ANT_COLORS = ["#3366ff", "#00ccff", "#ff3333", "#ff44cc"]
ANT_LABELS = ["Rx0 (B210-0 CH0)", "Rx1 (B210-0 CH1)",
              "Rx2 (B210-1 CH0)", "Rx3 (B210-1 CH1)"]

# Phase pair colors: intra-device (bright, thick), cross-device (dim, thin)
PAIR_COLORS = ["#3366ff", "#ff3333", "#ffffff", "#ffaa00", "#aa66ff", "#44ffaa"]
PAIR_LABELS = [
    "Rx0↔Rx1  B210-0 intra (coherent)",
    "Rx2↔Rx3  B210-1 intra (coherent)",
    "Rx0↔Rx2  cross-dev (drifts pre-cal)",
    "Rx0↔Rx3  cross-dev (drifts pre-cal)",
    "Rx1↔Rx2  cross-dev (drifts pre-cal)",
    "Rx1↔Rx3  cross-dev (drifts pre-cal)",
]

# ── Figure ────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(14, 12), facecolor=_DARK)

# Banner (top 5.5% of figure)
ax_banner = fig.add_axes([0.0, 0.945, 1.0, 0.055])
ax_banner.set_axis_off()
txt_banner = ax_banner.text(
    0.5, 0.5, "STAGE 1: estimating cross-device Δf …",
    ha="center", va="center", transform=ax_banner.transAxes,
    fontsize=13, fontweight="bold", color=_AMBER,
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#1a1400", edgecolor=_AMBER)
)

# Single-column 4-panel layout.  height_ratios make FFT dominant.
gs = fig.add_gridspec(4, 1, hspace=0.50, top=0.935, bottom=0.04,
                      left=0.09, right=0.97,
                      height_ratios=[3, 1.8, 1.8, 0.85])
ax_fft    = fig.add_subplot(gs[0])   # 4-channel FFT (dominant)
ax_music  = fig.add_subplot(gs[1])   # MUSIC pseudospectrum
ax_phase  = fig.add_subplot(gs[2])   # phase difference history
ax_status = fig.add_subplot(gs[3])   # metrics text panel


def _style(ax, title, xlabel, ylabel, ylim, yticks=None):
    ax.set_facecolor(_PANEL)
    ax.set_title(title, color="white", fontsize=9, fontweight="bold", pad=3)
    ax.set_xlabel(xlabel, color="#aaaaaa", fontsize=8)
    ax.set_ylabel(ylabel, color="#aaaaaa", fontsize=8)
    ax.tick_params(colors="#777777", labelsize=8)
    for sp in ax.spines.values():
        sp.set_edgecolor(_GREY)
    ax.set_ylim(*ylim)
    if yticks is not None:
        ax.set_yticks(yticks)
    ax.grid(True, color=_GREY, linestyle="--", alpha=0.40)


_style(ax_fft,
       "Power Spectral Density — 4 Antennas",
       "Absolute RF Frequency (MHz)", "Power (dBFS/bin)", (-105, -10))
ax_fft.set_xlim(FREQS_ABS[0], FREQS_ABS[-1])

_style(ax_music, "MUSIC Pseudospectrum — 4-element ULA",
       "Azimuth (°)", "Power (dB, norm.)", (-60, 5))
ax_music.set_xlim(-90, 90)
ax_music.set_xticks(range(-90, 91, 15))

_style(ax_phase,
       "Phase Δ at signal peak — intra-B210 stable lines vs cross-B210 drift",
       "Time (s)", "Phase (rad)", (-np.pi, np.pi),
       yticks=[-np.pi, -np.pi/2, 0, np.pi/2, np.pi])
ax_phase.set_yticklabels(["-π", "-π/2", "0", "π/2", "π"])
ax_phase.axhline(0, color=_GREY, ls="--", lw=1)

ax_status.set_facecolor(_DARK)
ax_status.set_axis_off()

# ── FFT panel artists ─────────────────────────────────────────────────────────
x_ds    = FREQS_ABS[::DS]
ln_ffts = []
for k in range(4):
    lw = 1.4 if k < 2 else 1.0
    ln, = ax_fft.plot(x_ds, np.full(len(x_ds), -90.),
                      color=ANT_COLORS[k], lw=lw, alpha=0.9,
                      label=ANT_LABELS[k])
    ln_ffts.append(ln)
vl_fft      = ax_fft.axvline(0, color=_RED, ls="--", lw=1.5, alpha=0.7, visible=False)
txt_fft_pk  = ax_fft.text(0.015, 0.97, "",
                          transform=ax_fft.transAxes, fontsize=8,
                          color="white", va="top", fontweight="bold")
ax_fft.legend(loc="upper right", fontsize=8, facecolor="#1a1a1a",
              labelcolor="white", ncol=2)

# ── MUSIC panel artists ───────────────────────────────────────────────────────
ln_music, = ax_music.plot(AZ_GRID, np.zeros(len(AZ_GRID)),
                          color=_TEAL, lw=2.5, label="MUSIC")
ln_mvdr,  = ax_music.plot(AZ_GRID, np.zeros(len(AZ_GRID)),
                          color=_AMBER, lw=1.5, ls="--", alpha=0.85,
                          label="MVDR pattern", visible=False)
vl_music  = ax_music.axvline(0, color=_RED, ls="--", lw=2,
                              label="DOA", visible=False)
ax_music.legend(loc="upper right", fontsize=8,
                facecolor="#1a1a1a", labelcolor="white")
txt_snr     = ax_music.text(0.015, 0.95, "",
                            transform=ax_music.transAxes,
                            fontsize=8, color="#aaaaaa", va="top")
txt_doa_val = ax_music.text(0.015, 0.72, "DOA: —",
                            transform=ax_music.transAxes,
                            fontsize=12, fontweight="bold", color=_RED, va="top")

# ── Phase panel artists ───────────────────────────────────────────────────────
ln_phases = []
for pi_, (pc, pl) in enumerate(zip(PAIR_COLORS, PAIR_LABELS)):
    lw    = 2.0 if pi_ < 2 else 0.9
    alpha = 1.0 if pi_ < 2 else 0.45
    ms    = 5   if pi_ < 2 else 2
    ln, = ax_phase.plot([], [], "o-", color=pc, lw=lw, alpha=alpha,
                        ms=ms, label=pl)
    ln_phases.append(ln)
ax_phase.legend(loc="upper right", fontsize=7, facecolor="#1a1a1a",
                labelcolor="white", ncol=2)

# ── Status text panel ─────────────────────────────────────────────────────────
txt_status = ax_status.text(
    0.01, 0.98, "",
    transform=ax_status.transAxes,
    fontsize=8, color="white", va="top",
    fontfamily="monospace",
    bbox=dict(boxstyle="round,pad=0.4", facecolor="#0a0a0a", edgecolor="#333333")
)

# ── Key handler ───────────────────────────────────────────────────────────────
def _on_key(event):
    if event.key in (' ', 'c'):
        with _freq_lock:
            rdy = _freq_accum_ptr >= _FREQ_EST_FRAMES
        if not rdy:
            print("[CAL] Wait — Δf still converging…")
        else:
            _start_cal()
    elif event.key == 'q':
        plt.close('all')


fig.canvas.mpl_connect('key_press_event', _on_key)


# ── MVDR (vectorised 4-element ULA) ──────────────────────────────────────────
def _mvdr_weights(R: np.ndarray, look_az_deg: float) -> np.ndarray:
    az  = np.deg2rad(look_az_deg)
    a   = np.exp(-1j * np.arange(4) * 2*np.pi*D*np.sin(az)/WAVELENGTH
                 ).astype(np.complex128).reshape(-1, 1)
    dl  = float(np.trace(R).real) / 4 * 0.01
    Rdl = R + dl * np.eye(4, dtype=np.complex128)
    z   = np.linalg.solve(Rdl, a)
    den = (a.conj().T @ z).item()
    return (z / (den + 1e-12)).ravel()


def _mvdr_pattern(w: np.ndarray) -> np.ndarray:
    # _steering_table (181,4) @ w.conj() → (181,) beam gains
    gain    = np.abs(_steering_table @ w.conj())
    gain_db = 20 * np.log10(gain + 1e-15)
    return gain_db - gain_db.max()


# ── Animate ───────────────────────────────────────────────────────────────────
def _animate(_):
    global _cross_ema

    with _lock:
        frames = [_frames[k] for k in range(4)]
    if any(f is None for f in frames):
        return

    t_now = time.time()
    t_rel = t_now - t_start
    fc    = [f.astype(np.complex128) for f in frames]
    f0, f1, f2, f3 = fc

    # ── 1. Raw FFTs for spectrum display ──────────────────────────────────
    F_raw = [np.fft.fft(fci * _fft_win) for fci in fc]
    p_raw = [np.fft.fftshift(20*np.log10(np.abs(Fi)/FRAME_SIZE + 1e-12))
             for Fi in F_raw]

    nf0     = float(np.median(p_raw[0]))
    pk_idx  = int(np.argmax(p_raw[0]))
    snr_fft = float(p_raw[0][pk_idx]) - nf0
    pk_mhz  = float(FREQS_ABS[pk_idx])
    sig     = snr_fft > JAMMER_DB
    # unshifted peak index for cross-spectrum lookup
    pk_raw  = int(np.argmax(20*np.log10(np.abs(F_raw[0])/FRAME_SIZE + 1e-12)))

    # ── 2. Stage 1: frequency correction (B210-1 TCXO offset) ────────────
    _update_freq_estimate(f2 * f0.conj())
    fc_corr = _get_freq_corr(FRAME_SIZE)
    f2_fc   = f2 * fc_corr   # B210-1 CH0, freq-corrected
    f3_fc   = f3 * fc_corr   # B210-1 CH1, same correction (shared TCXO)

    with _freq_lock:
        df_hz     = _freq_offset_hz
        freq_rdy  = _freq_accum_ptr >= _FREQ_EST_FRAMES

    # ── 3. Calibration state ──────────────────────────────────────────────
    with _cal_lock:
        cal_state   = _cal['state']
        cal_started = _cal['started_at']
        phi0_arr    = _cal['phi0'].copy()

    # Collect calibration samples if in progress
    if cal_state == 'collecting':
        with _cal_lock:
            _cal['samples'][1].append(np.mean(f1    * f0.conj()))
            _cal['samples'][2].append(np.mean(f2_fc * f0.conj()))
            _cal['samples'][3].append(np.mean(f3_fc * f0.conj()))
        elapsed = t_now - cal_started
        remaining = CAL_DUR - elapsed
        txt_banner.set_text(
            f"CALIBRATING — hold still  ({remaining:.1f} s)  Δf={df_hz:+.1f} Hz")
        txt_banner.set_color(_AMBER)
        txt_banner.get_bbox_patch().set_facecolor("#1a1400")
        txt_banner.get_bbox_patch().set_edgecolor(_AMBER)
        if elapsed >= CAL_DUR:
            _finish_cal()
            with _cal_lock:
                cal_state = _cal['state']
                phi0_arr  = _cal['phi0'].copy()

    # ── 4. Apply phase calibration ────────────────────────────────────────
    cal_valid = cal_state == 'valid'
    if cal_valid:
        f1_cal = f1    * np.exp(-1j * phi0_arr[1])
        f2_cal = f2_fc * np.exp(-1j * phi0_arr[2])
        f3_cal = f3_fc * np.exp(-1j * phi0_arr[3])
    else:
        f1_cal, f2_cal, f3_cal = f1, f2_fc, f3_fc

    # ── 5. Calibrated FFTs for phase difference panel ─────────────────────
    fc_cal = [f0, f1_cal, f2_cal, f3_cal]
    F_cal  = [np.fft.fft(fci * _fft_win) for fci in fc_cal]

    for pi_, (i, j) in enumerate(PAIR_IDXS):
        xf = F_cal[i] * np.conj(F_cal[j])
        _cross_ema[pi_][:] = _cross_ema[pi_]*(1-_CROSS_A) + xf*_CROSS_A

    ph_peaks = [float(np.angle(_cross_ema[pi_][pk_raw])) for pi_ in range(6)]

    # ── 6. MUSIC DOA (4-element) ──────────────────────────────────────────
    try:
        X  = np.stack([f0, f1_cal, f2_cal, f3_cal])
        R  = compute_covariance(X)
        sp = music_spectrum(R, _steering_table, n_signals=1)
        pks = find_top_peaks(sp, AZ_GRID, n_signals=1)
        doa_est = float(pks[0]) if len(pks) else 0.0
    except Exception as exc:
        print(f"[DBG] DSP: {exc}")
        return

    nf_mus   = float(np.median(sp))
    snr_mus  = float(sp.max()) - nf_mus
    jam      = snr_mus > JAMMER_DB

    # ── 7. MVDR beam pattern ──────────────────────────────────────────────
    mvdr_vis    = jam and cal_valid
    mvdr_null   = 0.0
    if mvdr_vis:
        try:
            w         = _mvdr_weights(R, doa_est)
            mvdr_pat  = _mvdr_pattern(w)
            mvdr_null = float(np.min(mvdr_pat))
        except Exception:
            mvdr_vis  = False
            mvdr_pat  = np.zeros(len(AZ_GRID))
    else:
        mvdr_pat = np.zeros(len(AZ_GRID))

    # ── 8. Update FFT panel ───────────────────────────────────────────────
    for k in range(4):
        ln_ffts[k].set_ydata(p_raw[k][::DS])
    vl_fft.set_xdata([pk_mhz, pk_mhz])
    vl_fft.set_visible(sig)
    txt_fft_pk.set_text(
        f"Peak: {pk_mhz:.4f} MHz  SNR: {snr_fft:.1f} dB  Floor: {nf0:.1f} dBFS/bin"
        if sig else f"No jammer detected  Floor: {nf0:.1f} dBFS/bin")

    # ── 9. Update MUSIC panel ─────────────────────────────────────────────
    ln_music.set_ydata(sp)
    ln_music.set_color(_RED if jam else _TEAL)
    ln_mvdr.set_ydata(mvdr_pat)
    ln_mvdr.set_visible(mvdr_vis)
    vl_music.set_xdata([doa_est, doa_est])
    vl_music.set_visible(jam)
    txt_snr.set_text(
        f"SNR: {snr_mus:.1f} dB  ({'JAMMER' if jam else 'noise only'})")
    txt_snr.set_color(_RED if jam else "#aaaaaa")
    txt_doa_val.set_text(
        f"DOA: {doa_est:+.1f}°" if (jam and cal_valid) else
        ("DOA: (calibrate first)" if jam else "DOA: —"))
    txt_doa_val.set_color(_RED if (jam and cal_valid) else "#555555")

    # ── 10. Banner ────────────────────────────────────────────────────────
    if not freq_rdy:
        txt_banner.set_text("STAGE 1: estimating cross-device Δf (B210-0 ↔ B210-1)…")
        txt_banner.set_color(_AMBER)
        txt_banner.get_bbox_patch().set_facecolor("#1a1400")
        txt_banner.get_bbox_patch().set_edgecolor(_AMBER)
    elif cal_state == 'idle':
        txt_banner.set_text(
            f"FREQ OK  Δf={df_hz:+.1f} Hz  ({df_hz/FREQ*1e6:+.3f} ppm)"
            f"  —  press SPACE to calibrate phase")
        txt_banner.set_color(_AMBER)
        txt_banner.get_bbox_patch().set_facecolor("#1a1400")
        txt_banner.get_bbox_patch().set_edgecolor(_AMBER)
    elif cal_state == 'valid':
        col = _RED if jam else _GREEN
        if jam:
            txt_banner.set_text(
                f"CALIBRATED  ·  JAMMER: DOA = {doa_est:+.1f}°  "
                f"SNR={snr_mus:.1f} dB  ·  Δf={df_hz:+.1f} Hz  "
                f"·  MVDR null={mvdr_null:.1f} dB")
        else:
            txt_banner.set_text(
                f"CALIBRATED  ·  no signal  ·  "
                f"Δf={df_hz:+.1f} Hz  ({df_hz/FREQ*1e6:+.3f} ppm)"
                f"  ·  SPACE to recal")
        txt_banner.set_color(col)
        face = "#2a0000" if col == _RED else "#001a00"
        txt_banner.get_bbox_patch().set_facecolor(face)
        txt_banner.get_bbox_patch().set_edgecolor(col)

    # ── 11. Phase panel ───────────────────────────────────────────────────
    ph_t_hist.append(t_rel)
    for pi_ in range(6):
        ph_hists[pi_].append(ph_peaks[pi_])
    while len(ph_t_hist) > PHASE_HIST:
        ph_t_hist.pop(0)
        for pi_ in range(6):
            ph_hists[pi_].pop(0)
    if len(ph_t_hist) > 1:
        xmin = max(0.0, ph_t_hist[-1] - PHASE_HIST * 0.1)
        ax_phase.set_xlim(xmin, max(xmin + 10, ph_t_hist[-1]))
    for pi_ in range(6):
        ln_phases[pi_].set_data(ph_t_hist, ph_hists[pi_])

    # ── 12. DOA history (for smoothed estimate) ───────────────────────────
    doa_hist.append(doa_est)
    t_hist.append(t_rel)
    while len(t_hist) > HIST_LEN:
        doa_hist.pop(0)
        t_hist.pop(0)
    n_sm   = min(DOA_SMOOTH, len(doa_hist))
    doa_sm = float(np.mean(doa_hist[-n_sm:])) if doa_hist else 0.0
    doa_sd = float(np.std(doa_hist[-n_sm:]))  if len(doa_hist) > 1 else 0.0

    # ── 13. Status text panel ─────────────────────────────────────────────
    nf_db = [float(np.median(p_raw[k])) for k in range(4)]
    ph_b0 = float(np.rad2deg(ph_peaks[0]))   # B210-0 intra: Rx0↔Rx1
    ph_b1 = float(np.rad2deg(ph_peaks[1]))   # B210-1 intra: Rx2↔Rx3
    ph_xd = float(np.rad2deg(ph_peaks[2]))   # cross-dev: Rx0↔Rx2

    cal_str = (f"VALID  φ[1]={np.rad2deg(phi0_arr[1]):+.1f}°  "
               f"φ[2]={np.rad2deg(phi0_arr[2]):+.1f}°  "
               f"φ[3]={np.rad2deg(phi0_arr[3]):+.1f}°"
               if cal_valid else "NOT SET — press SPACE to calibrate")

    txt_status.set_text(
        f"[MODE]: 4ANT_FFT_SYNC  |  [CENTER]: {FREQ/1e6:.5f} MHz  "
        f"|  [BUFFER]: {FRAME_SIZE} pts  |  [GAIN]: {GAIN:.0f} dB  "
        f"|  [Δf B210-0↔B210-1]: {df_hz:+.1f} Hz  ({df_hz/FREQ*1e6:+.4f} ppm)\n"
        f"  B210-0 Pwr: {nf_db[0]:.1f} dBFS  "
        f"|  B210-0 Phase (Rx0↔Rx1): {ph_b0:+6.1f}°  "
        f"|  B210-1 Pwr: {nf_db[2]:.1f} dBFS  "
        f"|  B210-1 Phase (Rx2↔Rx3): {ph_b1:+6.1f}°\n"
        f"  Cross-SDR Phase Drift (Rx0↔Rx2): {ph_xd:+.1f}°  "
        f"|  Cal: {cal_str}  "
        f"|  DOA: {doa_sm:+.1f}° ±{doa_sd:.1f}°  |  MVDR null: {mvdr_null:.1f} dB"
    )

    fig.canvas.draw_idle()


# ── Main loop ─────────────────────────────────────────────────────────────────
print("\n[INFO] Controls:")
print("  SPACE or 'c'  → phase calibration (run after Δf converges in ~2 s)")
print("  q             → quit\n")
print("[INFO] Expected behaviour:")
print("  Phase panel: Rx0↔Rx1 and Rx2↔Rx3 lines should be FLAT (intra-B210)")
print("               Rx0↔Rx2 etc. lines drift/scatter before cal, flat after\n")

plt.show(block=False)
plt.pause(0.1)

print("[INFO] Window open — Ctrl+C or 'q' to stop.\n")
n = 0
try:
    while True:
        _animate(None)
        plt.pause(0.05)
        n += 1
        if n % 20 == 0:
            with _lock:
                got = [_frames[k] is not None for k in range(4)]
            with _cal_lock:
                cst = _cal['state']
            with _freq_lock:
                df = _freq_offset_hz
            print(f"[INFO] rx={['ok' if g else '--' for g in got]}  "
                  f"Δf={df:+.1f}Hz  cal={cst}  t={n*0.05:.0f}s",
                  end="\r")
except KeyboardInterrupt:
    print("\n[INFO] Stopped.")

_running = False
try:
    stop = uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont)
    stream0.issue_stream_cmd(stop)
    stream1.issue_stream_cmd(stop)
except Exception:
    pass
