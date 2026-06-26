"""
shawshank.py  —  KrakenSDR 2-antenna GPS L1 anti-jam  (2by1 build)

Operational flow
────────────────
1. gnss-sdr receives GPS L1 via UDP :1234 → writes NMEA to gnss/gnss_nmea.nmea
2. GPS lat/lon is displayed live in the main window
3. Operator turns on jammer → GPS lat/lon vanishes
4. Operator clicks [ANTI-JAMMING: ON] → MUSIC DOA → MVDR null → GPS recovers

DSP chain (NullingEngine, always running)
─────────────────────────────────────────
  Heimdall frame (2 ch, 2.4 MSPS)
    → polyphase decimate ×64/75 → 2.048 MSPS
    → JNR gate (20 dB hysteresis)
    → [AJ ON]  MUSIC DOA + MVDR weights → nulled IQ
    → [AJ OFF] passthrough (ch0+ch1)/2
    → UDP :1234 → gnss-sdr
"""

# ── Thread-pool fix — must be first ──────────────────────────────────────────
import os
os.environ["THREADPOOLCTL_SKIP_INSPECTION"] = "True"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import threadpoolctl
threadpoolctl.threadpool_limits(1)

import sys
import socket
import queue
import threading
import logging
import time

import numpy as np
from scipy.signal import resample_poly, firwin
import tkinter as tk
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from iq_source.b210_source import B210Source
from tkinter import ttk, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ── NMEA monitor (GPS) ────────────────────────────────────────────────────────
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO)
from gnss.nmea_monitor import start as _start_nmea, get_state as _gps_state

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

plt.rcParams.update({
    "font.size": 11, "font.weight": "bold",
    "axes.labelweight": "bold", "axes.titleweight": "bold",
    "axes.grid": True, "grid.linestyle": "--", "grid.alpha": 0.6,
})

# ═══════════════════════════════════════════════════════════════════════════════
#  PARAMETERS
# ═══════════════════════════════════════════════════════════════════════════════

CENTER_FREQ     = 1.57542e9          # GPS L1, Hz
NATIVE_FS       = 2.4e6              # Heimdall native sample rate
TARGET_FS       = 2.048e6            # GPS L1 C/A bandwidth
_DEC_UP         = 64                 # resample_poly up
_DEC_DOWN       = 75                 # resample_poly down  (2.4×64/75 = 2.048)
CENTER_MHZ      = CENTER_FREQ / 1e6

WAVELENGTH      = 3e8 / CENTER_FREQ  # ~0.19029 m
D_ANT           = WAVELENGTH / 2     #  0.09515 m  λ/2 at GPS L1
N_ARRAY         = 2
LOOK_AZ_DEG     = 0.0                # fixed broadside — GPS roughly overhead

# ── USRP B210 configuration ──────────────────────────────────────────────────
B210_DEVICE_ARGS = ""        # "" = auto-detect; or "serial=34D04E6"
B210_GAIN_DB     = 36.0
B210_FRAME_SIZE  = 131_072   # samples per channel per frame (~55 ms at 2.4 MSPS)

JNR_THRESHOLD_DB    = 12.0
DETECT_HOLD_FRAMES  = 3
RELEASE_HOLD_FRAMES = 5

UDP_HOST = "127.0.0.1"
UDP_PORT = 1234

# ── Calibration file ──────────────────────────────────────────────────────────
_HERE    = os.path.dirname(os.path.abspath(__file__))
CAL_FILE = os.path.join(_HERE, "cal_2by1.txt")


def load_cal() -> float:
    if not os.path.exists(CAL_FILE):
        return 0.0
    try:
        with open(CAL_FILE) as f:
            for line in reversed(f.readlines()):
                line = line.strip()
                if line and not line.startswith("#"):
                    v = float(line)
                    log.info("Phase cal loaded: %.2f°", v)
                    return v
    except Exception as exc:
        log.warning("Cal load error: %s", exc)
    return 0.0


# ═══════════════════════════════════════════════════════════════════════════════
#  SHARED STATE
# ═══════════════════════════════════════════════════════════════════════════════

shared = {
    "phase_offset":      load_cal(),
    "running":           True,
    "connected":         False,
    "rx_buffer":         None,      # (2, N) complex128, 2.048 MSPS after decimation
    "aj_enabled":        False,     # operator toggle
    # Engine outputs
    "engine_active":     False,
    "engine_doa":        None,
    "engine_supp":       0.0,
    "engine_null_depth": 0.0,
    "engine_p_before":   -120.0,
    "engine_p_after":    -120.0,
    "engine_floor":      -120.0,
    "engine_latency":    0.0,
    "engine_xf":         None,
    "engine_s_pre":      None,
    "engine_s_post":     None,
    "_udp_writer":       None,
    "_engine":           None,
}
_lock = threading.Lock()

# ── Polyphase decimation filter (built once) ──────────────────────────────────
_DEC_FILTER = firwin(128 + 1,
                     cutoff=TARGET_FS / 2,
                     window="hamming",
                     fs=NATIVE_FS)


def _decimate(x: np.ndarray) -> np.ndarray:
    """2.4 MSPS → 2.048 MSPS via polyphase resampling."""
    return resample_poly(x, _DEC_UP, _DEC_DOWN, window=_DEC_FILTER).astype(np.complex128)


# ═══════════════════════════════════════════════════════════════════════════════
#  B210 READER
# ═══════════════════════════════════════════════════════════════════════════════

_b210 = B210Source(
    freq_hz     = CENTER_FREQ,
    rate_sps    = NATIVE_FS,
    gain_db     = B210_GAIN_DB,
    frame_size  = B210_FRAME_SIZE,
    device_args = B210_DEVICE_ARGS,
    channels    = (0, 1),
)


def _b210_reader():
    _b210.start()
    shared["connected"] = True
    log.info("B210 streaming started (%.3f MSPS)", NATIVE_FS / 1e6)
    while shared["running"]:
        try:
            frame = _b210.read_frame(timeout=2.0)   # (2, N) complex64
            # Decimate: 2.4 MSPS → 2.048 MSPS
            ch0 = _decimate(frame[0])
            ch1 = _decimate(frame[1])
            buf = np.stack([ch0, ch1])
            with _lock:
                shared["rx_buffer"] = buf
        except Exception as exc:
            if shared["running"]:
                log.warning("B210: %s", exc)
    _b210.stop()
    shared["connected"] = False


threading.Thread(target=_b210_reader, daemon=True,
                 name="b210-reader").start()

# ═══════════════════════════════════════════════════════════════════════════════
#  UDP WRITER  (paced at 2.048 MSPS → gnss-sdr)
# ═══════════════════════════════════════════════════════════════════════════════

class _UdpWriter:
    _CHUNK = 8192
    _BYTES = _CHUNK * 8   # complex64

    def __init__(self, host=UDP_HOST, port=UDP_PORT):
        self._dest = (host, port)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setblocking(False)
        self._q = queue.Queue(maxsize=600)
        threading.Thread(target=self._loop, daemon=True,
                         name="udp-iq-out").start()

    def _loop(self):
        chunk_s  = self._CHUNK / TARGET_FS
        deadline = None
        while True:
            try:
                pkt = self._q.get(timeout=1.0)
            except queue.Empty:
                deadline = None
                continue
            now = time.perf_counter()
            if deadline is None or (now - deadline) > 0.5:
                deadline = now
            elif now < deadline:
                time.sleep(deadline - now)
            try:
                self._sock.sendto(pkt, self._dest)
            except OSError:
                pass
            deadline += chunk_s

    def write(self, data: np.ndarray):
        raw = data.astype(np.complex64).tobytes()
        for i in range(0, len(raw), self._BYTES):
            try:
                self._q.put_nowait(raw[i: i + self._BYTES])
            except queue.Full:
                pass

# ═══════════════════════════════════════════════════════════════════════════════
#  DSP HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _steering(theta_deg: float) -> np.ndarray:
    """2-element ULA steering vector with hardware phase-cal correction."""
    phase = -2 * np.pi * D_ANT * np.sin(np.deg2rad(theta_deg)) / WAVELENGTH
    cal   = np.deg2rad(shared["phase_offset"])
    return np.array([[1.0], [np.exp(1j * (phase + cal))]], dtype=np.complex128)


def _covariance(rxs: np.ndarray) -> np.ndarray:
    X = rxs - rxs.mean(axis=1, keepdims=True)
    return (X @ X.conj().T) / X.shape[1]


# Precompute steering table for MUSIC scan (rebuilt when cal offset changes)
_AZ_GRID = np.arange(-90.0, 90.5, 0.5)
_steer_table_cache = {}


def _get_steering_table() -> np.ndarray:
    """Returns (181, 2) steering table, keyed by current cal offset."""
    key = round(shared["phase_offset"], 4)
    if key not in _steer_table_cache:
        _steer_table_cache.clear()
        tbl = np.array([_steering(az).ravel() for az in _AZ_GRID],
                       dtype=np.complex128)   # shape (181, 2)
        _steer_table_cache[key] = tbl
    return _steer_table_cache[key]


def music_spectrum(R: np.ndarray) -> np.ndarray:
    """
    MUSIC pseudospectrum for 2-element array, 1 source.
    Noise subspace = eigenvector of smallest eigenvalue (2×2 R → 1 noise vec).
    Returns (181,) dB array, normalised to 0 dB at peak.
    """
    _, eigvecs = np.linalg.eigh(R)          # ascending eigenvalues
    En = eigvecs[:, :1]                      # noise subspace: (2, 1)
    tbl = _get_steering_table()              # (181, 2)
    proj = tbl @ En.conj()                   # (181, 1)
    denom = np.abs(proj[:, 0]) ** 2
    P = 1.0 / (denom + 1e-12)
    P_db = 10 * np.log10(P / P.max())
    return P_db


def mvdr_weights(R: np.ndarray) -> np.ndarray:
    """MVDR: min output power, distortionless at boresight (GPS look dir)."""
    a     = _steering(LOOK_AZ_DEG)
    delta = 1e-3 * np.trace(R).real / N_ARRAY
    R_dl  = R + delta * np.eye(N_ARRAY)
    R_inv = np.linalg.inv(R_dl)
    W     = R_inv @ a
    denom = float(abs((a.conj().T @ R_inv @ a).item()))
    return W / (denom + 1e-12)


def beam_pattern(W: np.ndarray) -> np.ndarray:
    """Array gain vs angle, normalised to 0 dB. Returns (181,) dB."""
    gains = np.array([
        20 * np.log10(abs((W.conj().T @ _steering(t)).item()) + 1e-15)
        for t in _AZ_GRID
    ])
    return gains - gains.max()


def power_spectrum(sig: np.ndarray):
    """Returns (xf_MHz, sdb, peak_idx, floor_db)."""
    N    = min(len(sig), 1024)
    win  = np.hamming(N)
    sp   = np.fft.fftshift(np.fft.fft(sig[:N] * win))
    smag = np.abs(sp) / (np.sum(win) / 2 + 1e-12)
    sdb  = 20 * np.log10(smag + 1e-15)
    xf   = (np.fft.fftshift(np.fft.fftfreq(N, 1 / TARGET_FS)) / 1e6 + CENTER_MHZ)
    pk   = int(np.argmax(sdb))
    return xf, sdb, pk, float(np.median(sdb))

# ═══════════════════════════════════════════════════════════════════════════════
#  NULLING ENGINE  (always running in background)
# ═══════════════════════════════════════════════════════════════════════════════

class NullingEngine(threading.Thread):

    def __init__(self):
        super().__init__(daemon=True, name="nulling-engine")
        self._last           = None
        self._detect_count   = 0
        self._release_count  = 0
        self._engaged        = False

    def run(self):
        while shared["running"]:
            with _lock:
                buf = shared.get("rx_buffer")
            if buf is None or buf is self._last:
                time.sleep(0.005)
                continue
            self._last = buf

            try:
                rxs = buf.copy()
                t0  = time.perf_counter()
                composite = rxs[0] + rxs[1]

                xf, s_pre, pk, floor = power_spectrum(composite)
                p_peak = float(s_pre[pk])
                jnr    = p_peak - floor

                # Hysteresis gate
                if jnr > JNR_THRESHOLD_DB:
                    self._detect_count  += 1
                    self._release_count  = 0
                    if self._detect_count >= DETECT_HOLD_FRAMES:
                        self._engaged = True
                else:
                    self._release_count += 1
                    self._detect_count   = 0
                    if self._release_count >= RELEASE_HOLD_FRAMES:
                        self._engaged = False

                aj_on = shared.get("aj_enabled", False)

                if self._engaged and aj_on:
                    R       = _covariance(rxs)
                    spec    = music_spectrum(R)
                    doa_est = float(_AZ_GRID[np.argmax(spec)])
                    W       = mvdr_weights(R)
                    y       = np.squeeze(W.conj().T @ rxs)
                    _, s_post, _, _ = power_spectrum(y)
                    p_after    = float(s_post[pk])
                    supp       = p_peak - p_after
                    bp         = beam_pattern(W)
                    null_depth = float(bp[np.argmin(np.abs(_AZ_GRID - doa_est))])
                    latency    = (time.perf_counter() - t0) * 1000

                    with _lock:
                        shared.update({
                            "engine_active":     True,
                            "engine_doa":        doa_est,
                            "engine_supp":       supp,
                            "engine_null_depth": null_depth,
                            "engine_p_before":   p_peak,
                            "engine_p_after":    p_after,
                            "engine_floor":      floor,
                            "engine_latency":    latency,
                            "engine_xf":         xf,
                            "engine_s_pre":      s_pre,
                            "engine_s_post":     s_post,
                        })
                    udp = shared.get("_udp_writer")
                    if udp:
                        udp.write(y)

                else:
                    passthrough = composite.astype(np.complex64)
                    with _lock:
                        shared.update({
                            "engine_active":     self._engaged,  # detected but AJ off
                            "engine_doa":        None,
                            "engine_supp":       0.0,
                            "engine_null_depth": 0.0,
                            "engine_p_before":   p_peak,
                            "engine_p_after":    p_peak,
                            "engine_floor":      floor,
                            "engine_latency":    0.0,
                            "engine_xf":         xf,
                            "engine_s_pre":      s_pre,
                            "engine_s_post":     None,
                        })
                    udp = shared.get("_udp_writer")
                    if udp:
                        udp.write(passthrough)

            except Exception as exc:
                log.error("NullingEngine: %s", exc, exc_info=True)

# ═══════════════════════════════════════════════════════════════════════════════
#  REAL-TIME SPECTRUM WINDOW
# ═══════════════════════════════════════════════════════════════════════════════

class SpectrumWindow:
    def __init__(self, root):
        self.root = root
        self.root.title("Real-Time Spectrum — KrakenSDR")
        self.root.geometry("860x520")

        main = ttk.Frame(root, padding=10)
        main.pack(fill="both", expand=True)

        # ── Metric strip ──────────────────────────────────────────────────
        info = ttk.Frame(main)
        info.pack(fill="x", pady=(0, 6))

        def _lbl(parent, title, col="black"):
            f = ttk.Frame(parent)
            f.pack(side="left", expand=True, fill="x", padx=8)
            ttk.Label(f, text=title, font=("Helvetica", 9, "bold"),
                      foreground="#666666").pack()
            v = ttk.Label(f, text="—", font=("Helvetica", 16, "bold"),
                          foreground=col)
            v.pack()
            return v

        self._lbl_jnr    = _lbl(info, "JNR  (dB)",       "brown")
        self._lbl_supp   = _lbl(info, "SUPPRESSION (dB)", "darkgreen")
        self._lbl_floor  = _lbl(info, "NOISE FLOOR (dB)", "black")
        self._lbl_status = _lbl(info, "STATUS",           "blue")

        # ── Plot ──────────────────────────────────────────────────────────
        self.fig, self.ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
        self.canvas = FigureCanvasTkAgg(self.fig, master=main)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        self._ln_pre,  = self.ax.plot([], [], color="red",    lw=2.0,
                                       label="Before nulling")
        self._ln_post, = self.ax.plot([], [], color="#0077cc", lw=2.0,
                                       label="After nulling",  visible=False)
        self._ln_floor = self.ax.axhline(-120, color="#888888",
                                          lw=1.0, ls="--", label="Noise floor")
        self.ax.set_ylim(-120, 10)
        self.ax.set_xlabel("Frequency (MHz)", fontsize=12)
        self.ax.set_ylabel("Power (dBFS)",    fontsize=12)
        self.ax.set_title("Real-Time Power Spectrum",
                           fontsize=13, fontweight="bold")
        self.ax.legend(loc="upper right", fontsize=9)
        self._update()

    def _update(self):
        if not self.root.winfo_exists():
            return

        xf     = shared.get("engine_xf")
        s_pre  = shared.get("engine_s_pre")
        s_post = shared.get("engine_s_post")
        floor  = shared.get("engine_floor", -120.0)
        p_pre  = shared.get("engine_p_before", -120.0)
        p_post = shared.get("engine_p_after",  -120.0)
        active = shared.get("engine_active", False)
        aj_on  = shared.get("aj_enabled", False)

        if xf is not None and s_pre is not None and len(xf):
            self._ln_pre.set_data(xf, s_pre)
            self._ln_floor.set_ydata([floor, floor])
            self.ax.set_xlim(xf.min(), xf.max())

            jnr = p_pre - floor
            self._lbl_jnr.config(text=f"{jnr:.1f}",
                                  foreground="red" if jnr > JNR_THRESHOLD_DB else "black")
            self._lbl_floor.config(text=f"{floor:.1f}")

            if active and aj_on and s_post is not None:
                self._ln_post.set_data(xf, s_post)
                self._ln_post.set_visible(True)
                supp = p_pre - p_post
                self._lbl_supp.config(text=f"{supp:.1f}", foreground="darkgreen")
                self._lbl_status.config(text="NULLING ACTIVE", foreground="darkgreen")
            elif active:
                self._ln_post.set_visible(False)
                self._lbl_supp.config(text="—")
                self._lbl_status.config(text="JAMMER DETECTED — AJ OFF",
                                         foreground="darkorange")
            else:
                self._ln_post.set_visible(False)
                self._lbl_supp.config(text="—")
                self._lbl_status.config(text="MONITORING", foreground="blue")

            h, l = self.ax.get_legend_handles_labels()
            self.ax.legend([hi for hi in h if hi.get_visible()],
                            [li for hi, li in zip(h, l) if hi.get_visible()],
                            loc="upper right", fontsize=9)
            self.canvas.draw_idle()

        self.root.after(100, self._update)

# ═══════════════════════════════════════════════════════════════════════════════
#  DOA + BEAMNULLING WINDOW
# ═══════════════════════════════════════════════════════════════════════════════

class DoAWindow:
    def __init__(self, root):
        self.root = root
        self.root.title("DOA + Beamnulling — MUSIC / MVDR")
        self.root.geometry("1100x520")

        main = ttk.Frame(root, padding=10)
        main.pack(fill="both", expand=True)

        top = ttk.Frame(main)
        top.pack(fill="x", pady=(0, 8))
        self._status = ttk.Label(top, text="Waiting for data…",
                                  font=("Helvetica", 11, "bold"),
                                  foreground="#555555")
        self._status.pack(side="left")
        ttk.Button(top, text="SAVE PNG",
                   command=self._save).pack(side="right")

        self.fig, (self.ax1, self.ax2) = plt.subplots(
            1, 2, figsize=(12, 5), constrained_layout=True)
        self.canvas = FigureCanvasTkAgg(self.fig, master=main)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        # DOA (MUSIC)
        self.ax1.set_title("MUSIC DOA Spectrum", fontsize=13, fontweight="bold")
        self.ax1.set_xlabel("Angle (°)", fontsize=11)
        self.ax1.set_ylabel("Pseudospectrum (dB)", fontsize=11)
        self.ax1.set_xlim(-90, 90)
        self.ax1.set_ylim(-60, 5)
        self.ax1.set_xticks(range(-90, 91, 15))
        self._ln_music, = self.ax1.plot(_AZ_GRID,
                                         np.zeros(len(_AZ_GRID)),
                                         lw=2.5, color="teal", label="MUSIC")
        self._vl_doa = self.ax1.axvline(x=0, color="red",   ls="--", lw=2,
                                         label="Est. DOA", visible=False)
        self.ax1.axvline(LOOK_AZ_DEG, color="green", ls=":", lw=1.5,
                          label="Look dir")
        self.ax1.legend(loc="upper right", fontsize=9)
        self._shade_doa = None

        # Beam pattern (MVDR)
        self.ax2.set_title("MVDR Beam/Null Pattern", fontsize=13, fontweight="bold")
        self.ax2.set_xlabel("Angle (°)", fontsize=11)
        self.ax2.set_ylabel("Gain (dB)",  fontsize=11)
        self.ax2.set_xlim(-90, 90)
        self.ax2.set_ylim(-50, 5)
        self.ax2.set_xticks(range(-90, 91, 15))
        self._ln_beam, = self.ax2.plot(_AZ_GRID,
                                        np.zeros(len(_AZ_GRID)),
                                        lw=2.5, color="maroon", label="Pattern")
        self._vl_null = self.ax2.axvline(x=0, color="red",   ls="--", lw=2,
                                          label="Null",    visible=False)
        self.ax2.axvline(LOOK_AZ_DEG, color="green", ls=":", lw=1.5,
                          label="Look dir")
        self.ax2.legend(loc="upper right", fontsize=9)
        self._shade_beam = None

        self._update()

    def _update(self):
        if not self.root.winfo_exists():
            return

        with _lock:
            buf = shared.get("rx_buffer")
        if buf is not None:
            try:
                rxs     = buf.copy()
                R       = _covariance(rxs)
                spec    = music_spectrum(R)
                doa_est = float(_AZ_GRID[np.argmax(spec)])

                self._ln_music.set_ydata(spec)
                self._vl_doa.set_xdata([doa_est])
                self._vl_doa.set_visible(True)

                # HPBW shading for MUSIC
                if self._shade_doa:
                    self._shade_doa.remove()
                pk  = np.argmax(spec)
                hp  = spec[pk] - 3.0
                il  = np.where(spec[:pk] <= hp)[0]
                ir  = np.where(spec[pk:] <= hp)[0]
                s   = _AZ_GRID[il[-1]]  if len(il) else _AZ_GRID[0]
                e   = _AZ_GRID[pk + ir[0]] if len(ir) else _AZ_GRID[-1]
                self._shade_doa = self.ax1.axvspan(s, e, color="teal", alpha=0.15)
                self.ax1.legend(loc="upper right", fontsize=9,
                                 title=f"DOA: {doa_est:.1f}°\nHPBW: {abs(e-s):.1f}°",
                                 title_fontsize=8)

                # Beam pattern
                W  = mvdr_weights(R)
                bp = beam_pattern(W)
                self._ln_beam.set_ydata(bp)
                self._vl_null.set_xdata([doa_est])
                self._vl_null.set_visible(True)

                if self._shade_beam:
                    self._shade_beam.remove()
                ms, me = s, e
                self._shade_beam = self.ax2.axvspan(ms, me, color="green", alpha=0.10)
                nd = float(bp[np.argmin(np.abs(_AZ_GRID - doa_est))])
                self.ax2.legend(loc="upper right", fontsize=9,
                                 title=(f"Null @ {doa_est:.1f}°\n"
                                        f"Null depth: {nd:.1f} dB"),
                                 title_fontsize=8)

                self._status.config(
                    text=f"DOA estimate: {doa_est:.1f}°  |  Null depth: {nd:.1f} dB",
                    foreground="red" if shared.get("engine_active") else "#555555")

                self.canvas.draw_idle()
            except Exception as exc:
                log.debug("DoAWindow: %s", exc)

        self.root.after(200, self._update)

    def _save(self):
        fn = f"doa_{int(time.time())}.png"
        try:
            self.fig.savefig(fn, dpi=300, bbox_inches="tight")
            messagebox.showinfo("Saved", fn)
        except Exception as e:
            messagebox.showerror("Error", str(e))

# ═══════════════════════════════════════════════════════════════════════════════
#  REALTIME MONITOR WINDOW  (dark mode, primary operator display)
# ═══════════════════════════════════════════════════════════════════════════════

_DARK    = "#0a0a0a"
_RED_A   = "#ff4444"
_GREEN_A = "#44ff88"

class RealtimeMonitorWindow:

    def __init__(self, root):
        self.root = root
        self.root.title("KrakenSDR — Realtime Jammer Nulling")
        self.root.geometry("920x620")
        self.root.configure(bg=_DARK)

        # ── Banner ────────────────────────────────────────────────────────
        self._bframe = tk.Frame(self.root, bg=_DARK, height=64)
        self._bframe.pack(fill="x", padx=10, pady=(10, 0))
        self._bframe.pack_propagate(False)

        self._dot = tk.Label(self._bframe, text="●",
                              font=("Helvetica", 22, "bold"),
                              fg="#555555", bg=_DARK)
        self._dot.pack(side="left", padx=(8, 4))

        self._slbl = tk.Label(self._bframe,
                               text="●  MONITORING  —  No Jammer Detected",
                               font=("Helvetica", 16, "bold"),
                               fg="#555555", bg=_DARK)
        self._slbl.pack(side="left")

        self._doa_badge = tk.Label(self._bframe, text="",
                                    font=("Helvetica", 16, "bold"),
                                    fg="#555555", bg=_DARK)
        self._doa_badge.pack(side="right", padx=12)

        # ── Metric tiles ──────────────────────────────────────────────────
        tiles = tk.Frame(self.root, bg=_DARK)
        tiles.pack(fill="x", padx=10, pady=6)

        def _tile(title):
            f = tk.Frame(tiles, bg="#111111",
                          highlightbackground="#333333", highlightthickness=1)
            f.pack(side="left", expand=True, fill="both", padx=4)
            tk.Label(f, text=title, font=("Helvetica", 9, "bold"),
                      fg="#888888", bg="#111111").pack(pady=(6, 0))
            v = tk.Label(f, text="—", font=("Helvetica", 24, "bold"),
                          fg="#aaaaaa", bg="#111111")
            v.pack(pady=(0, 6))
            return v

        self._t_doa   = _tile("JAMMER DOA")
        self._t_supp  = _tile("SUPPRESSION")
        self._t_null  = _tile("NULL DEPTH")
        self._t_lat   = _tile("LATENCY")
        self._t_floor = _tile("NOISE FLOOR")

        # ── Spectrum ──────────────────────────────────────────────────────
        self.fig, self.ax = plt.subplots(
            figsize=(9, 3.8), facecolor=_DARK, constrained_layout=True)
        self.ax.set_facecolor("#111111")
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas.get_tk_widget().pack(fill="both", expand=True,
                                          padx=10, pady=(0, 10))

        self._ln_pre,  = self.ax.plot([], [], color="#ff6666", lw=1.8,
                                       label="Before nulling")
        self._ln_post, = self.ax.plot([], [], color="#44aaff", lw=1.8,
                                       label="After nulling", visible=False)
        self._ln_fl    = self.ax.axhline(-120, color="#555555",
                                          lw=1.0, ls="--", label="Noise floor")
        self.ax.set_ylim(-120, 10)
        self.ax.set_xlabel("Frequency (MHz)", color="#aaaaaa", fontsize=11)
        self.ax.set_ylabel("Power (dB)",       color="#aaaaaa", fontsize=11)
        self.ax.tick_params(colors="#777777")
        for sp in self.ax.spines.values():
            sp.set_edgecolor("#333333")
        self.ax.legend(loc="upper right", fontsize=9,
                        facecolor="#1a1a1a", labelcolor="#cccccc")
        self._update()

    def _set_state(self, state, doa=None, supp=None, nd=None, lat=None, fl=None):
        if state == "nulled":
            bg, fg = "#0d2a0d", _GREEN_A
            txt = "▼  JAMMER  NULLED"
        elif state == "jammer":
            bg, fg = "#2a0d0d", _RED_A
            txt = "▲  JAMMER  DETECTED  —  AJ ENGAGED"
        elif state == "detected":
            bg, fg = "#2a1a0d", "#ffaa44"
            txt = "▲  JAMMER  DETECTED  —  AJ OFF"
        else:
            bg, fg = _DARK, "#555555"
            txt = "●  MONITORING  —  No Jammer Detected"

        self._bframe.config(bg=bg)
        self._dot.config(fg=fg, bg=bg)
        self._slbl.config(fg=fg, bg=bg, text=txt)
        self._doa_badge.config(bg=bg, fg=fg,
                                text=f"@ {doa:.1f}°" if doa is not None else "")

        def _ft(w, v, unit):
            w.config(fg=fg,
                      text=f"{v:.1f}{unit}" if v is not None else "—")

        _ft(self._t_doa,   doa,  "°")
        _ft(self._t_supp,  supp, " dB")
        _ft(self._t_null,  nd,   " dB")
        _ft(self._t_lat,   lat,  " ms")
        _ft(self._t_floor, fl,   " dB")

    def _update(self):
        if not self.root.winfo_exists():
            return

        active = shared.get("engine_active", False)
        doa    = shared.get("engine_doa")
        supp   = shared.get("engine_supp",       0.0)
        nd     = shared.get("engine_null_depth",  0.0)
        lat    = shared.get("engine_latency",     0.0)
        fl     = shared.get("engine_floor",      -120.0)
        xf     = shared.get("engine_xf")
        s_pre  = shared.get("engine_s_pre")
        s_post = shared.get("engine_s_post")
        aj_on  = shared.get("aj_enabled", False)

        if active and aj_on and doa is not None:
            self._set_state("nulled" if supp > 5 else "jammer",
                             doa, supp, nd, lat, fl)
        elif active:
            self._set_state("detected", doa, None, None, None, fl)
        else:
            self._set_state("monitor", fl=fl)

        if xf is not None and s_pre is not None and len(xf):
            self._ln_pre.set_data(xf, s_pre)
            self._ln_pre.set_visible(True)
            if s_post is not None and aj_on:
                self._ln_post.set_data(xf, s_post)
                self._ln_post.set_visible(True)
            else:
                self._ln_post.set_visible(False)
            self._ln_fl.set_ydata([fl, fl])
            self.ax.set_xlim(xf.min(), xf.max())
            self.canvas.draw_idle()

        self.root.after(100, self._update)

# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN WINDOW
# ═══════════════════════════════════════════════════════════════════════════════

class MainApp:

    def __init__(self, root):
        self.root = root
        self.root.title("KrakenSDR Anti-Jam Controller  —  2-Antenna")
        self.root.geometry("480x720")
        self.root.protocol("WM_DELETE_WINDOW", self._quit)

        s = ttk.Style()
        s.configure("Bold.TButton", font=("Helvetica", 11, "bold"), padding=6)
        s.configure("Warn.TButton", font=("Helvetica", 10, "bold"),
                    foreground="red", padding=6)
        s.configure("Big.TButton",  font=("Helvetica", 13, "bold"), padding=10)

        main = ttk.Frame(root, padding=18)
        main.pack(fill="both", expand=True)

        ttk.Label(main, text="KRAKENSDR ANTI-JAM — 2 ANTENNA",
                   font=("Helvetica", 14, "bold"),
                   foreground="#003366").pack(pady=(0, 6))

        # ── Connection status ──────────────────────────────────────────────
        cf = ttk.Frame(main); cf.pack(fill="x", pady=(0, 4))
        ttk.Label(cf, text="B210 SDR:",
                   font=("Helvetica", 11, "bold")).pack(side="left")
        self._dot = tk.Label(cf, text="●", font=("Helvetica", 14, "bold"),
                              fg="red", bg=root.cget("bg"))
        self._dot.pack(side="left", padx=4)
        self._conn_lbl = ttk.Label(cf, text="Connecting…", font=("Helvetica", 11))
        self._conn_lbl.pack(side="left")

        # ── Cal offset ────────────────────────────────────────────────────
        self._cal_lbl = ttk.Label(
            main,
            text=f"Phase Cal (ch1 vs ch0): {shared['phase_offset']:.2f}°",
            font=("Helvetica", 10, "bold"), foreground="#2c3e50")
        self._cal_lbl.pack(pady=2)

        ttk.Separator(main, orient="horizontal").pack(fill="x", pady=8)

        # ── GPS panel ─────────────────────────────────────────────────────
        gps_f = ttk.LabelFrame(main, text=" GPS STATUS ", padding=10)
        gps_f.pack(fill="x", pady=(0, 8))

        self._gps_status = tk.Label(gps_f, text="NO DATA",
                                     font=("Helvetica", 14, "bold"),
                                     fg="red", bg=root.cget("bg"))
        self._gps_status.pack()

        self._gps_lat = ttk.Label(gps_f, text="LAT  —",
                                   font=("Helvetica", 12, "bold"))
        self._gps_lat.pack()
        self._gps_lon = ttk.Label(gps_f, text="LON  —",
                                   font=("Helvetica", 12, "bold"))
        self._gps_lon.pack()

        gps_detail = ttk.Frame(gps_f); gps_detail.pack()
        self._gps_alt  = ttk.Label(gps_detail, text="Alt —",
                                    font=("Helvetica", 9))
        self._gps_alt.pack(side="left", padx=8)
        self._gps_sats = ttk.Label(gps_detail, text="Sats —",
                                    font=("Helvetica", 9))
        self._gps_sats.pack(side="left", padx=8)
        self._gps_cn0  = ttk.Label(gps_detail, text="C/N0 —",
                                    font=("Helvetica", 9))
        self._gps_cn0.pack(side="left", padx=8)

        ttk.Separator(main, orient="horizontal").pack(fill="x", pady=8)

        # ── Anti-jam button ───────────────────────────────────────────────
        self._aj_var = tk.BooleanVar(value=False)
        self._aj_btn = tk.Button(
            main,
            text="ANTI-JAMMING:  OFF",
            font=("Helvetica", 14, "bold"),
            bg="#333333", fg="#aaaaaa",
            activebackground="#555555",
            relief="raised", bd=3,
            command=self._toggle_aj,
            width=32, height=2,
        )
        self._aj_btn.pack(pady=6)

        ttk.Separator(main, orient="horizontal").pack(fill="x", pady=8)

        # ── Windows ───────────────────────────────────────────────────────
        def _btn(txt, cmd):
            ttk.Button(main, text=txt, style="Bold.TButton",
                        command=cmd, width=40).pack(pady=3)

        ttk.Button(main, text="▶  REALTIME MONITOR",
                   style="Big.TButton", width=40,
                   command=lambda: RealtimeMonitorWindow(
                       tk.Toplevel(self.root))).pack(pady=(0, 6))

        _btn("REAL-TIME SPECTRUM",
             lambda: SpectrumWindow(tk.Toplevel(self.root)))
        _btn("DOA + BEAMNULLING (MUSIC / MVDR)",
             lambda: DoAWindow(tk.Toplevel(self.root)))

        ttk.Separator(main, orient="horizontal").pack(fill="x", pady=8)

        _btn("UDP → gnss-sdr :1234  (toggle)",  self._toggle_udp)
        self._udp_lbl = ttk.Label(main, text="UDP output: OFF",
                                   font=("Helvetica", 9), foreground="grey")
        self._udp_lbl.pack()

        ttk.Separator(main, orient="horizontal").pack(fill="x", pady=8)

        ttk.Button(main, text="TERMINATE",
                   style="Warn.TButton", command=self._quit,
                   width=40).pack(pady=4)

        self._poll()

    # ── Periodic poll ──────────────────────────────────────────────────────

    def _poll(self):
        if not self.root.winfo_exists():
            return

        # Connection
        if shared["connected"]:
            self._dot.config(fg="green")
            self._conn_lbl.config(
                text=f"Connected  ({TARGET_FS/1e6:.3f} MSPS)")
        else:
            self._dot.config(fg="red")
            self._conn_lbl.config(text="Connecting…")

        # Cal label (sync after recalibration)
        self._cal_lbl.config(
            text=f"Phase Cal (ch1 vs ch0): {shared['phase_offset']:.2f}°")

        # GPS
        self._update_gps()

        self.root.after(1000, self._poll)

    def _update_gps(self):
        g = _gps_state()
        st = g.get("status", "NO DATA")
        fix = g.get("fix", False)
        lat = g.get("lat")
        lon = g.get("lon")

        if fix and lat is not None and lon is not None:
            color = "darkgreen"
            self._gps_lat.config(text=f"LAT  {lat:+.6f}°")
            self._gps_lon.config(text=f"LON  {lon:+.6f}°")
        else:
            color = "darkorange" if st == "ACQUIRING" else "red"
            self._gps_lat.config(text="LAT  —")
            self._gps_lon.config(text="LON  —")

        self._gps_status.config(text=st, fg=color)

        alt   = g.get("alt_m")
        n_sat = g.get("n_sats", 0)
        cn0   = g.get("cn0_avg", 0.0)
        self._gps_alt.config( text=f"Alt {alt:.0f} m" if alt else "Alt —")
        self._gps_sats.config(text=f"Sats {n_sat}")
        self._gps_cn0.config( text=f"C/N0 {cn0:.0f} dB-Hz" if cn0 else "C/N0 —")

    # ── Anti-jam toggle ────────────────────────────────────────────────────

    def _toggle_aj(self):
        new_state = not shared.get("aj_enabled", False)
        shared["aj_enabled"] = new_state
        if new_state:
            self._aj_btn.config(
                text="ANTI-JAMMING:  ON  ●",
                bg="#003300", fg=_GREEN_A)
        else:
            self._aj_btn.config(
                text="ANTI-JAMMING:  OFF",
                bg="#333333", fg="#aaaaaa")

    # ── UDP toggle ─────────────────────────────────────────────────────────

    def _toggle_udp(self):
        engine = shared.get("_engine")
        udp    = shared.get("_udp_writer")
        if engine is None or udp is None:
            return
        if engine._udp is None:
            engine._udp = udp
            self._udp_lbl.config(text="UDP output: ON → :1234", foreground="darkgreen")
        else:
            engine._udp = None
            self._udp_lbl.config(text="UDP output: OFF", foreground="grey")

    def _quit(self):
        shared["running"] = False
        self.root.quit()
        self.root.destroy()


# ═══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    _start_nmea()   # tail gnss/gnss_nmea.nmea in background

    _udp = _UdpWriter()
    shared["_udp_writer"] = _udp

    engine = NullingEngine()
    shared["_engine"] = engine
    engine._udp = None   # UDP off until user enables it
    engine.start()

    root = tk.Tk()
    app  = MainApp(root)
    RealtimeMonitorWindow(tk.Toplevel(root))
    root.mainloop()
