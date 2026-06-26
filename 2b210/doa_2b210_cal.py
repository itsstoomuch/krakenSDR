#!/usr/bin/env python3
"""
doa_2b210_cal.py  —  Software phase calibration + DOA with two unsynced B210s

Two-stage correction for unsynchronised USRP B210s:

  Stage 1 — Frequency offset (automatic, every frame):
    Compute f1[n]*conj(f0[n]), FFT it, find the peak bin → Δf Hz.
    Apply per-sample ramp exp(-j·2π·Δf·n/fs) to f1.
    This removes the ~1500 Hz TCXO carrier difference.

  Stage 2 — Phase offset (user-triggered):
    After Δf removal the residual is a nearly-constant phase φ₀ + φ_geo.
    Press SPACE to average φ over CAL_DUR seconds and store φ₀.
    Subtract φ₀ from f1 on every subsequent frame.

Usage
-----
    python3 2b210/doa_2b210_cal.py \
        --dev0 "serial=34D04E6" --dev1 "serial=34D126B"

    # if calibration source is at a known angle:
    python3 2b210/doa_2b210_cal.py \
        --dev0 "serial=34D04E6" --dev1 "serial=34D126B" --ref-az 25

Keys
----
    SPACE / c  →  start / restart phase calibration (Stage 2)
    q          →  quit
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
ap.add_argument("--freq",    type=float, default=1.575420e9)
ap.add_argument("--rate",    type=float, default=4e6)
ap.add_argument("--gain",    type=float, default=40.0)
ap.add_argument("--d",       type=float, default=0.095)
ap.add_argument("--frame",   type=int,   default=8192)
ap.add_argument("--dev0",    type=str,   default="num=0")
ap.add_argument("--dev1",    type=str,   default="num=1")
ap.add_argument("--ref-az",  type=float, default=0.0,
                help="True azimuth of cal source in degrees (default 0 = boresight)")
ap.add_argument("--cal-dur", type=float, default=3.0,
                help="Phase calibration window in seconds (default 3)")
ap.add_argument("--list",    action="store_true")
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

# Geometric phase of calibration source at REF_AZ degrees
REF_PHASE_GEO = 2 * np.pi * D * np.sin(np.deg2rad(REF_AZ)) / WAVELENGTH

AZ_GRID = np.arange(-90.0, 90.5, 0.5)
_steering_table = np.array([
    [1.0, np.exp(-1j * 2 * np.pi * D * np.sin(np.deg2rad(az)) / WAVELENGTH)]
    for az in AZ_GRID
], dtype=np.complex128)

# Per-sample time index for frequency correction
_t_ramp = np.arange(FRAME_SIZE) / RATE   # seconds

JAMMER_THRESHOLD_DB = 5.0


# ── Stage 1: FFT-based frequency offset estimator ────────────────────────────
# Uses a rolling accumulator of cross-product frames for better resolution.
_FREQ_EST_FRAMES = 16         # frames to accumulate → freq resolution = RATE/(FRAME_SIZE*N) ≈ 30 Hz
_freq_accum      = np.zeros(FRAME_SIZE * _FREQ_EST_FRAMES, dtype=np.complex128)
_freq_accum_ptr  = 0
_freq_offset_hz  = 0.0        # current Δf estimate (Hz)
_freq_est_lock   = threading.Lock()


_FREQ_EMA_ALPHA = 0.08   # EMA smoothing — lower = smoother but slower to track


def _update_freq_estimate(cross_frame: np.ndarray):
    """Push one cross-product frame into the rolling buffer and re-estimate Δf.

    Uses quadratic sub-bin interpolation so the estimate doesn't snap between
    discrete FFT bins, then applies an EMA to dampen frame-to-frame jumps.
    """
    global _freq_accum, _freq_accum_ptr, _freq_offset_hz
    N_total = len(_freq_accum)
    _freq_accum = np.roll(_freq_accum, -FRAME_SIZE)
    _freq_accum[-FRAME_SIZE:] = cross_frame

    _freq_accum_ptr += 1
    if _freq_accum_ptr < _FREQ_EST_FRAMES:
        return

    spec  = np.abs(np.fft.fft(_freq_accum))
    freqs = np.fft.fftfreq(N_total, 1.0 / RATE)
    peak  = int(np.argmax(spec))

    # Quadratic sub-bin interpolation (Jacobsen estimator)
    if 0 < peak < N_total - 1:
        a, b, c = spec[peak - 1], spec[peak], spec[peak + 1]
        denom = a - 2 * b + c
        frac  = 0.5 * (a - c) / denom if denom != 0 else 0.0
        frac  = float(np.clip(frac, -0.5, 0.5))
        bin_width = freqs[1] - freqs[0]
        raw_df = float(freqs[peak]) + frac * bin_width
    else:
        raw_df = float(freqs[peak])

    with _freq_est_lock:
        prev = _freq_offset_hz
        _freq_offset_hz = prev + _FREQ_EMA_ALPHA * (raw_df - prev)


def _get_freq_correction(n_samples: int) -> np.ndarray:
    with _freq_est_lock:
        df = _freq_offset_hz
    return np.exp(-1j * 2 * np.pi * df * _t_ramp[:n_samples])


# ── Stage 2: Phase offset calibration ────────────────────────────────────────
_cal_lock = threading.Lock()
_cal = {
    'state':      'idle',   # 'idle' | 'collecting' | 'valid'
    'phi0':       0.0,      # stored phase offset (rad), corrected for REF_PHASE_GEO
    'started_at': 0.0,
    'samples':    [],       # list of complex phasors collected during calibration
}


def _start_calibration():
    with _cal_lock:
        _cal['state']      = 'collecting'
        _cal['started_at'] = time.time()
        _cal['samples']    = []
    print(f"\n[CAL] Collecting for {CAL_DUR:.1f} s  (ref_az={REF_AZ:+.1f}°)  …")


def _finish_calibration():
    with _cal_lock:
        samples = list(_cal['samples'])

    if len(samples) < 4:
        with _cal_lock:
            _cal['state'] = 'idle'
        print("[CAL] Too few samples — retry")
        return

    # Average the complex phasors directly (handles wrap-around correctly)
    mean_phasor = np.mean(samples)
    phi_measured = float(np.angle(mean_phasor))
    phi0 = phi_measured - REF_PHASE_GEO   # remove known geometric phase

    with _cal_lock:
        _cal['phi0']  = phi0
        _cal['state'] = 'valid'

    print(f"[CAL] Done  φ₀={np.rad2deg(phi0):+.1f}°  "
          f"(N={len(samples)}, |phasor|={abs(mean_phasor):.3f})")


def _get_phase_correction() -> float:
    with _cal_lock:
        if _cal['state'] != 'valid':
            return 0.0
        return _cal['phi0']


# ── Hardware ──────────────────────────────────────────────────────────────────
def open_usrp(dev_args, label):
    print(f"[{label}] Opening ({dev_args})…")
    u = uhd.usrp.MultiUSRP(dev_args)
    u.set_rx_rate(RATE)
    u.set_rx_freq(uhd.types.TuneRequest(FREQ), 0)
    u.set_rx_gain(GAIN, 0)
    st = uhd.usrp.StreamArgs("fc32", "sc16")
    st.channels = [0]
    streamer = u.get_rx_stream(st)
    print(f"[{label}] {u.get_rx_freq(0)/1e6:.3f} MHz  "
          f"{u.get_rx_gain(0):.1f} dB  {u.get_rx_rate()/1e6:.3f} MSPS")
    return u, streamer


print("=" * 60)
print("  2× B210 DOA — FFT FREQ CORRECTION + PHASE CAL")
print(f"  {FREQ/1e6:.3f} MHz  d={D*100:.1f} cm  "
      f"{RATE/1e6:.1f} MSPS  ref_az={REF_AZ:+.1f}°")
print("=" * 60)

usrp0, stream0 = open_usrp(args.dev0, "B210-0")
usrp1, stream1 = open_usrp(args.dev1, "B210-1")

_lock    = threading.Lock()
_frames  = [None, None]
_running = True


def reader(streamer, usrp, idx, label):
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
t0.start(); t1.start()

# ── History ───────────────────────────────────────────────────────────────────
HIST_LEN        = 200
DOA_SMOOTH      = 30
doa_raw_hist    = []
doa_cal_hist    = []
doa_smooth_hist = []
t_hist          = []
t_start         = time.time()

# FFT display state
FREQS_KHZ    = np.fft.fftshift(np.fft.fftfreq(FRAME_SIZE, 1.0/RATE)) / 1e3
DS           = 4                                         # display downsample
_fft_win     = np.hanning(FRAME_SIZE)
_cross_ema   = np.zeros(FRAME_SIZE, dtype=np.complex128) # EMA of cross-spectrum
_CROSS_ALPHA = 0.25                                      # EMA smoothing

# ── Figure ────────────────────────────────────────────────────────────────────
_DARK  = "#0d0d0d"
_PANEL = "#111111"
_TEAL  = "#00ccaa"
_RED   = "#ff4444"
_AMBER = "#ffaa00"
_GREY  = "#555555"
_GREEN = "#44ff88"
_BLUE  = "#4488ff"

fig = plt.figure(figsize=(13, 11), facecolor=_DARK)

ax_banner = fig.add_axes([0.0, 0.93, 1.0, 0.07])
ax_banner.set_axis_off()
txt_banner = ax_banner.text(
    0.5, 0.5,
    "STAGE 1: estimating frequency offset …",
    ha="center", va="center", transform=ax_banner.transAxes,
    fontsize=13, fontweight="bold", color=_AMBER,
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#1a1400", edgecolor=_AMBER)
)

# Same proven 4-row single-column layout as before
gs = fig.add_gridspec(4, 1, hspace=0.50, top=0.91, bottom=0.05,
                      left=0.09, right=0.97)
ax_music  = fig.add_subplot(gs[0])
ax_fft    = fig.add_subplot(gs[1])
ax_xphase = fig.add_subplot(gs[2])
ax_doa    = fig.add_subplot(gs[3])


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
    ax.grid(True, color=_GREY, linestyle="--", alpha=0.35)


_style(ax_music, "MUSIC Pseudospectrum",
       "Angle (°)", "Power (dB, norm.)", (-60, 5))
ax_music.set_xlim(-90, 90)
ax_music.set_xticks(range(-90, 91, 15))

_style(ax_fft, "Power Spectrum — Ant 0 (teal)  Ant 1 (amber)",
       "Offset from centre (kHz)", "Power (dB)", (-90, 10))
ax_fft.set_xlim(FREQS_KHZ[0], FREQS_KHZ[-1])

_style(ax_xphase,
       "Cross-spectrum phase  angle[ FFT(ant1) × conj(FFT(ant0)) ]"
       "  —  noise bins: random ±π   signal bin: coherent dot   right axis: DOA",
       "Offset from centre (kHz)", "Phase (rad)", (-np.pi, np.pi),
       yticks=[-np.pi, -np.pi/2, 0, np.pi/2, np.pi])
ax_xphase.set_yticklabels(["-π", "-π/2", "0", "π/2", "π"])
ax_xphase.set_xlim(FREQS_KHZ[0], FREQS_KHZ[-1])
ax_xphase.axhline(0, color=_GREY, ls="--", lw=1)

# DOA reference lines (axhline only — no text, avoids font-metrics hang)
for _doa_ref in range(-75, 76, 15):
    _phi_ref = 2*np.pi*D*np.sin(np.deg2rad(_doa_ref))/WAVELENGTH
    if abs(_phi_ref) <= np.pi:
        ax_xphase.axhline(_phi_ref, color="#222222", ls=":", lw=0.8)

_style(ax_doa, "DOA Estimate Over Time",
       "Time (s)", "Azimuth (°)", (-90, 90),
       yticks=range(-90, 91, 30))

# ── Inline readouts ───────────────────────────────────────────────────────────
txt_snr = ax_music.text(0.02, 0.95, "SNR: — dB",
                         transform=ax_music.transAxes,
                         fontsize=9, fontweight="bold", color="#aaaaaa", va="top")
txt_doa_val = ax_music.text(0.02, 0.72, "DOA: —",
                              transform=ax_music.transAxes,
                              fontsize=13, fontweight="bold", color=_RED, va="top")
txt_fft_info = ax_fft.text(0.02, 0.96, "",
                            transform=ax_fft.transAxes,
                            fontsize=8, color="white", va="top", fontweight="bold")
txt_phase_info = ax_xphase.text(0.02, 0.96, "",
                                 transform=ax_xphase.transAxes,
                                 fontsize=9, color="white", va="top", fontweight="bold")

# ── Lines ─────────────────────────────────────────────────────────────────────
ln_music,    = ax_music.plot(AZ_GRID, np.zeros(len(AZ_GRID)),
                              color=_TEAL, lw=2.5, label="MUSIC")
vl_doa       = ax_music.axvline(0, color=_RED, ls="--", lw=2,
                                 label="DOA", visible=False)
ax_music.legend(loc="upper right", fontsize=8,
                facecolor="#1a1a1a", labelcolor="white")

x_ds = FREQS_KHZ[::DS]
ln_fft0, = ax_fft.plot(x_ds, np.full(len(x_ds), -80.), color=_TEAL,
                        lw=1.2, label="Ant 0")
ln_fft1, = ax_fft.plot(x_ds, np.full(len(x_ds), -80.), color=_AMBER,
                        lw=1.0, alpha=0.8, label="Ant 1")
ln_nf    = ax_fft.axhline(-60, color=_GREY, ls=":", lw=1, label="noise floor")
vl_fft   = ax_fft.axvline(0, color=_RED, ls="--", lw=1.5, visible=False)
ax_fft.legend(loc="upper right", fontsize=8,
              facecolor="#1a1a1a", labelcolor="white")

ln_xph,   = ax_xphase.plot(x_ds, np.zeros(len(x_ds)), ".",
                             color=_GREY, ms=1.5, alpha=0.45,
                             label="all bins (noise = random)")
vl_xph    = ax_xphase.axvline(0, color=_RED, ls="--", lw=1.5, visible=False)
pt_xph_r, = ax_xphase.plot([], [], "o", color=_RED,   ms=11, zorder=5,
                             label="phase @ signal (raw)")
pt_xph_c, = ax_xphase.plot([], [], "o", color=_GREEN, ms=11, zorder=6,
                             label="phase @ signal (calibrated → DOA)")
ax_xphase.legend(loc="upper right", fontsize=8,
                 facecolor="#1a1a1a", labelcolor="white")

ln_doa_raw,    = ax_doa.plot([], [], "o-", color=_RED,   ms=2, lw=1.0,
                               label="uncal", alpha=0.35)
ln_doa_cal,    = ax_doa.plot([], [], "o-", color=_GREEN, ms=2, lw=1.0,
                               label="cal (raw)", alpha=0.45)
ln_doa_smooth, = ax_doa.plot([], [], "-",  color="#ffffff", ms=0, lw=2.5,
                               label=f"cal ({DOA_SMOOTH}-frame avg)")
ax_doa.axhline(0, color=_GREY, ls=":", lw=1)
ax_doa.legend(loc="upper right", fontsize=8,
              facecolor="#1a1a1a", labelcolor="white")


# ── Key handler ───────────────────────────────────────────────────────────────
def _on_key(event):
    if event.key in (' ', 'c'):
        with _freq_est_lock:
            df = _freq_offset_hz
        if _freq_accum_ptr < _FREQ_EST_FRAMES:
            print("[CAL] Wait — still estimating frequency offset…")
        else:
            print(f"[CAL] Freq offset = {df:+.1f} Hz  —  starting phase cal")
            _start_calibration()
    elif event.key == 'q':
        plt.close('all')


fig.canvas.mpl_connect('key_press_event', _on_key)


# ── Animate ───────────────────────────────────────────────────────────────────
def _animate(_):
    with _lock:
        f0 = _frames[0]
        f1 = _frames[1]
    if f0 is None or f1 is None:
        return

    t_now = time.time()
    t_rel = t_now - t_start

    f0c = f0.astype(np.complex128)
    f1c = f1.astype(np.complex128)

    # ── FFT for spectrum + cross-spectrum phase panels ────────────────────
    global _cross_ema
    F0      = np.fft.fft(f0c * _fft_win)
    F1      = np.fft.fft(f1c * _fft_win)
    p0s     = np.fft.fftshift(20*np.log10(np.abs(F0)/FRAME_SIZE + 1e-12))
    p1s     = np.fft.fftshift(20*np.log10(np.abs(F1)/FRAME_SIZE + 1e-12))
    cross_f = F1 * np.conj(F0)
    _cross_ema[:] = _cross_ema*(1-_CROSS_ALPHA) + cross_f*_CROSS_ALPHA
    ph_s    = np.fft.fftshift(np.angle(_cross_ema))

    # Signal peak detection
    nf_fft   = float(np.median(p0s))
    pk_fft   = int(np.argmax(p0s))
    snr_fft  = float(p0s[pk_fft]) - nf_fft
    pk_khz   = float(FREQS_KHZ[pk_fft])
    sig      = snr_fft > JAMMER_THRESHOLD_DB
    pk_raw   = int(np.argmax(20*np.log10(np.abs(F0)/FRAME_SIZE + 1e-12)))  # unshifted
    ph_peak_raw = float(np.angle(_cross_ema[pk_raw]))

    # ── Stage 1: frequency offset removal ────────────────────────────────
    cross_raw = f1c * f0c.conj()
    _update_freq_estimate(cross_raw)
    freq_corr  = _get_freq_correction(FRAME_SIZE)
    f1_fc      = f1c * freq_corr                  # frequency-corrected f1

    with _freq_est_lock:
        df_hz = _freq_offset_hz

    # Phase of frequency-corrected cross-product (should now be stable)
    cross_fc    = f1_fc * f0c.conj()
    phase_after_freq = float(np.angle(np.mean(cross_fc)))

    # ── Stage 2: phase calibration ────────────────────────────────────────
    with _cal_lock:
        cal_state    = _cal['state']
        cal_started  = _cal['started_at']

    if cal_state == 'collecting':
        with _cal_lock:
            _cal['samples'].append(np.mean(cross_fc))
        elapsed   = t_now - cal_started
        remaining = CAL_DUR - elapsed
        txt_banner.set_text(
            f"CALIBRATING — hold still  ({remaining:.1f} s)  "
            f"Δf={df_hz:+.1f} Hz  ref_az={REF_AZ:+.1f}°")
        txt_banner.set_color(_AMBER)
        txt_banner.get_bbox_patch().set_facecolor("#1a1400")
        txt_banner.get_bbox_patch().set_edgecolor(_AMBER)
        if elapsed >= CAL_DUR:
            _finish_calibration()
        _update_plots(t_rel, df_hz, phase_after_freq, phase_after_freq,
                      None, None, None, False)
        return

    phi0   = _get_phase_correction()
    f1_cal = f1_fc * np.exp(-1j * phi0)           # fully corrected f1

    phase_after_cal = float(np.angle(np.mean(f1_cal * f0c.conj())))

    # ── DOA ───────────────────────────────────────────────────────────────
    try:
        # Uncalibrated (raw)
        X_raw = np.stack([f0c, f1c])
        R_raw = compute_covariance(X_raw)
        sp    = music_spectrum(R_raw, _steering_table, n_signals=1)
        peaks = find_top_peaks(sp, AZ_GRID, n_signals=1)
        doa_raw = float(peaks[0]) if len(peaks) else 0.0

        # Calibrated
        if cal_state == 'valid':
            X_cal  = np.stack([f0c, f1_cal])
            R_cal  = compute_covariance(X_cal)
            sp_cal = music_spectrum(R_cal, _steering_table, n_signals=1)
            peaks_cal = find_top_peaks(sp_cal, AZ_GRID, n_signals=1)
            doa_cal = float(peaks_cal[0]) if len(peaks_cal) else 0.0
        else:
            sp_cal  = sp
            doa_cal = doa_raw
    except Exception as exc:
        print(f"[DBG] DSP error: {exc}")
        return

    noise_floor     = float(np.median(sp_cal))
    snr             = float(sp_cal.max()) - noise_floor
    jammer_detected = snr > JAMMER_THRESHOLD_DB

    # ── MUSIC panel ───────────────────────────────────────────────────────
    ln_music.set_ydata(sp_cal)
    ln_music.set_color(_RED if jammer_detected else _TEAL)
    vl_doa.set_xdata([doa_cal])
    vl_doa.set_visible(jammer_detected)
    txt_snr.set_text(f"SNR: {snr:.1f} dB  ({'JAMMER' if jammer_detected else 'noise'})")
    txt_snr.set_color(_RED if jammer_detected else "#aaaaaa")
    if cal_state != 'valid':
        txt_doa_val.set_text(f"DOA: {doa_cal:+.1f}°" if jammer_detected else "DOA: —")
    txt_doa_val.set_color(_RED if jammer_detected else "#555555")

    # ── FFT spectrum panel ────────────────────────────────────────────────
    ln_fft0.set_ydata(p0s[::DS])
    ln_fft1.set_ydata(p1s[::DS])
    ln_nf.set_ydata([nf_fft, nf_fft])
    vl_fft.set_xdata([pk_khz, pk_khz])
    vl_fft.set_visible(sig)
    txt_fft_info.set_text(
        (f"Peak: {pk_khz:+.2f} kHz  SNR: {snr_fft:.1f} dB  Floor: {nf_fft:.1f} dB"
         if sig else f"No signal  Floor: {nf_fft:.1f} dB"))

    # ── Cross-spectrum phase panel ────────────────────────────────────────
    ln_xph.set_ydata(ph_s[::DS])
    vl_xph.set_xdata([pk_khz, pk_khz])
    vl_xph.set_visible(sig)
    if sig:
        pt_xph_r.set_data([pk_khz], [ph_peak_raw])
        pt_xph_r.set_visible(True)
        phi0 = _get_phase_correction()
        ph_cal_peak = float(np.angle(np.exp(1j*(ph_peak_raw - phi0)))) \
                      if cal_state == 'valid' else None
        if ph_cal_peak is not None:
            pt_xph_c.set_data([pk_khz], [ph_cal_peak])
            pt_xph_c.set_visible(True)
            doa_direct = float(np.rad2deg(np.arcsin(
                float(np.clip(ph_cal_peak*WAVELENGTH/(2*np.pi*D), -1.0, 1.0)))))
            txt_phase_info.set_text(
                f"Raw φ: {np.rad2deg(ph_peak_raw):+.1f}°   "
                f"Cal φ: {np.rad2deg(ph_cal_peak):+.1f}°   "
                f"Direct DOA = {doa_direct:+.1f}°")
            txt_phase_info.set_color(_GREEN)
        else:
            pt_xph_c.set_visible(False)
            txt_phase_info.set_text(
                f"φ @ peak: {np.rad2deg(ph_peak_raw):+.1f}°  — press SPACE to calibrate")
            txt_phase_info.set_color(_AMBER)
    else:
        pt_xph_r.set_visible(False)
        pt_xph_c.set_visible(False)
        txt_phase_info.set_text("No signal — noise phase is uniformly random (expected)")
        txt_phase_info.set_color(_GREY)

    # ── Banner ────────────────────────────────────────────────────────────
    freq_ready = _freq_accum_ptr >= _FREQ_EST_FRAMES
    if not freq_ready:
        txt_banner.set_text("STAGE 1: estimating frequency offset …")
        txt_banner.set_color(_AMBER)
        txt_banner.get_bbox_patch().set_facecolor("#1a1400")
        txt_banner.get_bbox_patch().set_edgecolor(_AMBER)
    elif cal_state == 'idle':
        txt_banner.set_text(
            f"FREQ OK (Δf={df_hz:+.1f} Hz)  —  "
            f"press SPACE to calibrate phase  (DOA unreliable until then)")
        txt_banner.set_color(_AMBER)
        txt_banner.get_bbox_patch().set_facecolor("#1a1400")
        txt_banner.get_bbox_patch().set_edgecolor(_AMBER)
    elif cal_state == 'valid':
        residual_deg = np.rad2deg(abs(phase_after_cal - REF_PHASE_GEO))
        if jammer_detected:
            col = _GREEN if residual_deg < 15 else (_AMBER if residual_deg < 30 else _RED)
            txt_banner.set_text(
                f"CALIBRATED  ·  JAMMER: DOA = {doa_cal:+.1f}°  "
                f"SNR={snr:.1f} dB  ·  Δf={df_hz:+.1f} Hz  "
                f"residual={residual_deg:.1f}°")
        else:
            col = _GREEN
            txt_banner.set_text(
                f"CALIBRATED  ·  no signal  ·  Δf={df_hz:+.1f} Hz  "
                f"({df_hz/FREQ*1e6:+.3f} ppm)  ·  press SPACE to recal")
        txt_banner.set_color(col)
        face = {_GREEN: "#001a00", _AMBER: "#1a1400", _RED: "#2a0000"}.get(col, "#001a00")
        txt_banner.get_bbox_patch().set_facecolor(face)
        txt_banner.get_bbox_patch().set_edgecolor(col)

    _update_plots(t_rel, df_hz, phase_after_freq, phase_after_cal,
                  sp_cal, doa_raw, doa_cal, cal_state == 'valid')


def _update_plots(t_rel, df_hz, phase_fc, phase_cal,
                  sp_cal, doa_raw, doa_cal, cal_valid):
    doa_raw_hist.append(doa_raw if doa_raw is not None else 0.0)
    doa_cal_hist.append(doa_cal if doa_cal is not None else 0.0)
    t_hist.append(t_rel)

    n_smooth = min(DOA_SMOOTH, len(doa_cal_hist))
    doa_smooth_hist.append(float(np.mean(doa_cal_hist[-n_smooth:])))

    while len(t_hist) > HIST_LEN:
        doa_raw_hist.pop(0)
        doa_cal_hist.pop(0)
        doa_smooth_hist.pop(0)
        t_hist.pop(0)

    if len(t_hist) > 1:
        xmin = max(0.0, t_hist[-1] - HIST_LEN * 0.1)
        xmax = max(xmin + 10, t_hist[-1])
        ax_doa.set_xlim(xmin, xmax)

    ln_doa_raw.set_data(t_hist, doa_raw_hist)
    ln_doa_cal.set_data(t_hist, doa_cal_hist)
    ln_doa_smooth.set_data(t_hist, doa_smooth_hist)

    if cal_valid and len(doa_smooth_hist):
        txt_doa_val.set_text(
            f"DOA: {doa_smooth_hist[-1]:+.1f}°  "
            f"(±{np.std(doa_cal_hist[-n_smooth:]):.1f}°)")

    fig.canvas.draw_idle()


# ── Run ───────────────────────────────────────────────────────────────────────
print("\n[INFO] Controls:")
print("  SPACE or 'c'  → calibrate phase (after freq offset converges)")
print("  q             → quit\n")
print("[INFO] Procedure:")
print("  1. Wait ~2 s for frequency offset to appear in panel 3")
print("  2. Aim array at your reference source (default: 0°/boresight)")
print("  3. Press SPACE — hold still 3 s")
print("  4. Green line in panel 2 = calibrated DOA\n")

plt.show(block=False)
fig.canvas.draw()
fig.canvas.flush_events()

print("[INFO] Window open — Ctrl+C or 'q' to stop.\n")
n = 0
try:
    while True:
        _animate(None)
        fig.canvas.draw()
        fig.canvas.flush_events()
        time.sleep(0.1)
        n += 1
        if n % 20 == 0:
            with _lock:
                got = (_frames[0] is not None, _frames[1] is not None)
            with _cal_lock:
                cst = _cal['state']
            with _freq_est_lock:
                df = _freq_offset_hz
            print(f"[INFO] rx={'ok' if all(got) else 'wait'}  "
                  f"Δf={df:+.1f}Hz  cal={cst}  frames={n}",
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
