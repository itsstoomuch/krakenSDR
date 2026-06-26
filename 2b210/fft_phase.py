#!/usr/bin/env python3
"""
fft_phase.py  —  Live dual FFT + cross-spectrum phase

Panel 1  Power spectrum: Ant 0 (teal) + Ant 1 (amber) overlaid
Panel 2  Cross-spectrum phase angle[ FFT(ant1) x conj(FFT(ant0)) ] per bin
           noise bins  → random scatter ±π
           signal bin  → single coherent dot (red=raw, green=calibrated→DOA)

Keys:  SPACE/c = calibrate    q = quit
"""
import sys, os, time, threading, argparse, traceback
import numpy as np

import matplotlib
matplotlib.use("TkAgg")          # TkAgg: no Wayland/Qt issues on Linux
import matplotlib.pyplot as plt

try:
    import uhd
except ImportError:
    sys.exit("[ERROR] python3-uhd not found.  sudo apt install python3-uhd uhd-host")

# ── CLI ───────────────────────────────────────────────────────────────────────
ap = argparse.ArgumentParser()
ap.add_argument("--freq",    type=float, default=1.575420e9)
ap.add_argument("--rate",    type=float, default=4e6)
ap.add_argument("--gain",    type=float, default=40.0)
ap.add_argument("--d",       type=float, default=0.095)
ap.add_argument("--frame",   type=int,   default=8192)
ap.add_argument("--dev0",    type=str,   default="num=0")
ap.add_argument("--dev1",    type=str,   default="num=1")
ap.add_argument("--cal-dur", type=float, default=3.0)
ap.add_argument("--list",    action="store_true")
args = ap.parse_args()

if args.list:
    for i, d in enumerate(uhd.find("")): print(f"[{i}] {d}")
    sys.exit(0)

FREQ  = args.freq
RATE  = args.rate
GAIN  = args.gain
D     = args.d
N     = args.frame
CAL_DUR    = args.cal_dur
WAVELENGTH = 3e8 / FREQ
FREQS_KHZ  = np.fft.fftshift(np.fft.fftfreq(N, 1.0/RATE)) / 1e3
DS         = 4        # display downsample
SIG_DB     = 12.0     # dB above noise floor to declare signal
EMA        = 0.3      # cross-spectrum smoothing (higher = faster)

def phase_to_doa(phi):
    return float(np.rad2deg(np.arcsin(
        float(np.clip(phi * WAVELENGTH / (2*np.pi*D), -1.0, 1.0)))))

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
print(f"  2×B210  FFT+PHASE   {FREQ/1e6:.3f} MHz  {RATE/1e6:.0f} MSPS  N={N}")
print("=" * 60)
usrp0, stream0 = open_usrp(args.dev0, "B210-0")
usrp1, stream1 = open_usrp(args.dev1, "B210-1")

_lock    = threading.Lock()
_frames  = [None, None]
_running = True

def reader(streamer, usrp, idx, label):
    chunk = 4096
    buf   = np.zeros((1, chunk), dtype=np.complex64)
    accum = np.zeros(N, dtype=np.complex64)
    ptr   = 0
    meta  = uhd.types.RXMetadata()
    cmd   = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)
    cmd.stream_now = False
    cmd.time_spec  = usrp.get_time_now() + uhd.types.TimeSpec(0.2)
    streamer.issue_stream_cmd(cmd)
    print(f"[{label}] Streaming started.")
    while _running:
        try:
            n = streamer.recv(buf, meta)
        except Exception as e:
            if _running: print(f"\n[{label}] recv: {e}")
            break
        if meta.error_code not in (uhd.types.RXMetadataErrorCode.none,
                                    uhd.types.RXMetadataErrorCode.overflow):
            continue
        if n <= 0: continue
        copy = min(n, N - ptr)
        accum[ptr:ptr+copy] = buf[0, :copy]
        ptr += copy
        if ptr >= N:
            with _lock: _frames[idx] = accum.copy()
            excess = n - copy
            accum[:excess] = buf[0, copy:copy+excess]
            ptr = excess

threading.Thread(target=reader, args=(stream0,usrp0,0,"B210-0"), daemon=True).start()
threading.Thread(target=reader, args=(stream1,usrp1,1,"B210-1"), daemon=True).start()

# ── Calibration ───────────────────────────────────────────────────────────────
_cal_lock = threading.Lock()
_cal = {'state':'idle', 'phi0':0.0, 'started_at':0.0, 'phasors':[]}

def start_cal():
    with _cal_lock:
        _cal.update(state='collecting', started_at=time.time(), phasors=[])
    print(f"\n[CAL] Collecting {CAL_DUR:.0f} s …")

# ── Figure ────────────────────────────────────────────────────────────────────
print("[INFO] Building figure…")
try:
    fig, (ax_fft, ax_ph) = plt.subplots(2, 1, figsize=(13, 8))
    fig.patch.set_facecolor("#0d0d0d")
    fig.suptitle(
        f"FFT + Cross-Spectrum Phase  |  {FREQ/1e6:.3f} MHz  "
        f"{RATE/1e6:.0f} MSPS  N={N}  |  SPACE=calibrate  q=quit",
        color="white", fontsize=10)

    for ax in (ax_fft, ax_ph):
        ax.set_facecolor("#111111")
        ax.tick_params(colors="#777777", labelsize=8)
        for sp in ax.spines.values(): sp.set_edgecolor("#444444")
        ax.grid(True, color="#333333", ls="--", alpha=0.5)
        ax.set_xlim(FREQS_KHZ[0], FREQS_KHZ[-1])

    ax_fft.set_title("Power Spectrum — Ant 0 (teal)  Ant 1 (amber)",
                     color="white", fontsize=9)
    ax_fft.set_xlabel("Offset from centre (kHz)", color="#aaaaaa", fontsize=8)
    ax_fft.set_ylabel("Power (dB)",                color="#aaaaaa", fontsize=8)
    ax_fft.set_ylim(-90, 10)

    ax_ph.set_title("Cross-spectrum phase  angle[FFT(ant1) × conj(FFT(ant0))]",
                    color="white", fontsize=9)
    ax_ph.set_xlabel("Offset from centre (kHz)", color="#aaaaaa", fontsize=8)
    ax_ph.set_ylabel("Phase (rad)",               color="#aaaaaa", fontsize=8)
    ax_ph.set_ylim(-np.pi, np.pi)
    ax_ph.set_yticks([-np.pi, -np.pi/2, 0, np.pi/2, np.pi])
    ax_ph.set_yticklabels(["-π", "-π/2", "0", "π/2", "π"])
    ax_ph.axhline(0, color="#444444", ls="--", lw=1)

    # DOA reference lines on phase panel
    for doa_ref in range(-75, 76, 15):
        phi_ref = 2*np.pi*D*np.sin(np.deg2rad(doa_ref))/WAVELENGTH
        if abs(phi_ref) <= np.pi:
            ax_ph.axhline(phi_ref, color="#1e1e1e", ls=":", lw=0.8)
            ax_ph.text(FREQS_KHZ[-1]*0.97, phi_ref,
                       f"{doa_ref:+.0f}°", color="#404040", fontsize=7, va="center")

    x_ds = FREQS_KHZ[::DS]
    npts = len(x_ds)

    ln0,  = ax_fft.plot(x_ds, np.full(npts, -80.), "#00ccaa", lw=1.2, label="Ant 0")
    ln1,  = ax_fft.plot(x_ds, np.full(npts, -80.), "#ffaa00", lw=1.0, alpha=0.8, label="Ant 1")
    ln_nf = ax_fft.axhline(-60, color="#555555", ls=":", lw=1, label="noise floor")
    vl_f  = ax_fft.axvline(0, color="#ff4444", ls="--", lw=1.5, visible=False)
    ax_fft.legend(loc="upper right", fontsize=8,
                  facecolor="#1a1a1a", labelcolor="white", edgecolor="#444444")

    ln_ph,  = ax_ph.plot(x_ds, np.zeros(npts), ".", color="#555555",
                          ms=1.5, alpha=0.5, label="all bins (noise = random ±π)")
    vl_ph   = ax_ph.axvline(0, color="#ff4444", ls="--", lw=1.5, visible=False)
    pt_raw, = ax_ph.plot([], [], "o", color="#ff4444", ms=12, zorder=5,
                          label="phase @ signal (raw)")
    pt_cal, = ax_ph.plot([], [], "o", color="#44ff88", ms=12, zorder=6,
                          label="phase @ signal (cal → DOA)")
    ax_ph.legend(loc="upper right", fontsize=8,
                 facecolor="#1a1a1a", labelcolor="white", edgecolor="#444444")

    txt_title = ax_fft.text(0.02, 0.96, "Waiting…",
                             transform=ax_fft.transAxes,
                             fontsize=9, color="white", va="top", fontweight="bold")
    txt_phase = ax_ph.text(0.02, 0.96, "No signal",
                            transform=ax_ph.transAxes,
                            fontsize=9, color="#aaaaaa", va="top", fontweight="bold")

    fig.subplots_adjust(top=0.88, bottom=0.08, hspace=0.48, left=0.09, right=0.96)
    print("[INFO] Figure built OK.")

except Exception:
    print("[ERROR] Figure creation crashed:")
    traceback.print_exc()
    sys.exit(1)

# ── Key handler ───────────────────────────────────────────────────────────────
def on_key(event):
    if event.key in (' ', 'c'):
        start_cal()
    elif event.key == 'q':
        plt.close('all')

fig.canvas.mpl_connect('key_press_event', on_key)

# ── DSP ───────────────────────────────────────────────────────────────────────
_cross_avg = np.zeros(N, dtype=np.complex128)
_win       = np.hanning(N)

def _animate():
    global _cross_avg

    with _lock:
        f0, f1 = _frames[0], _frames[1]
    if f0 is None or f1 is None:
        return

    f0c = f0.astype(np.complex128)
    f1c = f1.astype(np.complex128)

    F0 = np.fft.fft(f0c * _win)
    F1 = np.fft.fft(f1c * _win)

    p0s = np.fft.fftshift(20 * np.log10(np.abs(F0) / N + 1e-12))
    p1s = np.fft.fftshift(20 * np.log10(np.abs(F1) / N + 1e-12))

    _cross_avg[:] = _cross_avg * (1 - EMA) + (F1 * np.conj(F0)) * EMA
    ph_s = np.fft.fftshift(np.angle(_cross_avg))

    nf     = float(np.median(p0s))
    pk     = int(np.argmax(p0s))
    snr    = float(p0s[pk]) - nf
    pk_khz = float(FREQS_KHZ[pk])
    sig    = snr > SIG_DB

    # unshifted index for _cross_avg
    pk_raw = int(np.argmax(20 * np.log10(np.abs(F0) / N + 1e-12)))
    ph_val = float(np.angle(_cross_avg[pk_raw]))

    # calibration state machine
    t_now = time.time()
    with _cal_lock:
        cs   = _cal['state']
        t0c  = _cal['started_at']

    if cs == 'collecting':
        if sig:
            with _cal_lock:
                _cal['phasors'].append(complex(_cross_avg[pk_raw]))
        if t_now - t0c >= CAL_DUR:
            with _cal_lock:
                phasors = list(_cal['phasors'])
            if phasors:
                phi0 = float(np.angle(np.mean(phasors)))
                with _cal_lock:
                    _cal.update(phi0=phi0, state='valid')
                print(f"\n[CAL] Done  φ₀={np.rad2deg(phi0):+.1f}°")
            else:
                with _cal_lock:
                    _cal['state'] = 'idle'
                print("\n[CAL] No signal during window — retry")

    with _cal_lock:
        cs   = _cal['state']
        phi0 = _cal['phi0']

    ph_cal = float(np.angle(np.exp(1j * (ph_val - phi0)))) if cs == 'valid' else None
    doa    = phase_to_doa(ph_cal) if ph_cal is not None else None

    # ── update plot elements ──────────────────────────────────────────────
    ln0.set_ydata(p0s[::DS])
    ln1.set_ydata(p1s[::DS])
    ln_nf.set_ydata([nf, nf])
    ln_ph.set_ydata(ph_s[::DS])

    vl_f.set_xdata([pk_khz, pk_khz]);  vl_f.set_visible(sig)
    vl_ph.set_xdata([pk_khz, pk_khz]); vl_ph.set_visible(sig)

    if sig:
        pt_raw.set_data([pk_khz], [ph_val])
        pt_raw.set_visible(True)
        txt_title.set_text(
            f"Peak: {pk_khz:+.2f} kHz  ({FREQ/1e6:.3f}+{pk_khz/1e3:.5f} MHz)"
            f"   SNR: {snr:.1f} dB   Floor: {nf:.1f} dB")
    else:
        pt_raw.set_visible(False)
        txt_title.set_text(f"No signal above {SIG_DB} dB   Floor: {nf:.1f} dB")

    if cs == 'valid' and ph_cal is not None and sig:
        pt_cal.set_data([pk_khz], [ph_cal])
        pt_cal.set_visible(True)
        txt_phase.set_text(
            f"Raw φ: {np.rad2deg(ph_val):+.1f}°   "
            f"Cal φ: {np.rad2deg(ph_cal):+.1f}°   "
            f"DOA = {doa:+.1f}°")
        txt_phase.set_color("#44ff88")
    else:
        pt_cal.set_visible(False)
        if cs == 'collecting':
            rem = max(0, CAL_DUR - (t_now - t0c))
            txt_phase.set_text(f"Calibrating… {rem:.1f} s remaining")
            txt_phase.set_color("#ffaa00")
        elif sig:
            txt_phase.set_text(
                f"φ @ peak: {np.rad2deg(ph_val):+.1f}°   press SPACE to calibrate → DOA")
            txt_phase.set_color("#ffaa00")
        else:
            txt_phase.set_text("No signal — noise phase is uniformly random (expected)")
            txt_phase.set_color("#555555")

    fig.suptitle(
        f"FFT + Cross-Spectrum Phase  |  {FREQ/1e6:.3f} MHz  "
        + (f"JAMMER @ {pk_khz:+.2f} kHz  SNR={snr:.1f} dB"
           + (f"  DOA={doa:+.1f}°" if doa is not None else "  press SPACE to cal")
           if sig else "no signal")
        + "  |  SPACE=cal  q=quit",
        color="#44ff88" if (sig and cs=='valid') else
              "#ff4444" if sig else "white",
        fontsize=10)

# ── Run ───────────────────────────────────────────────────────────────────────
print("[INFO] Controls:  SPACE/c = calibrate   q = quit")
print("[INFO] Watch panel 2 — noise bins scatter ±π; jammer bin = coherent dot\n")

plt.show(block=False)
fig.canvas.draw()
fig.canvas.flush_events()
print("[INFO] Window launched — if not visible, check taskbar or try alt-tab.\n")

n = 0
try:
    while True:
        try:
            _animate()
        except Exception:
            traceback.print_exc()
        fig.canvas.draw()
        fig.canvas.flush_events()
        time.sleep(0.05)
        n += 1
        if n % 20 == 0:
            with _lock: ok = all(f is not None for f in _frames)
            with _cal_lock: cs = _cal['state']
            print(f"[INFO] rx={'ok' if ok else 'wait'}  cal={cs}  n={n}", end="\r")
except KeyboardInterrupt:
    print("\n[INFO] Stopped.")

_running = False
try:
    stop = uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont)
    stream0.issue_stream_cmd(stop)
    stream1.issue_stream_cmd(stop)
except Exception:
    pass
