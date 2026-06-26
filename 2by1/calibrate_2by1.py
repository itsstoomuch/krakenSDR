"""
calibrate_2by1.py  —  Phase calibration for KrakenSDR 2-antenna array

PROCEDURE
─────────
1. Place the jammer 1 m from the array, centred on the baseline (boresight).
   Boresight = perpendicular to the line joining the two antennas.
2. Turn the jammer ON.
3. Run:  python 2by1/calibrate_2by1.py
4. Watch the live Δφ readout stabilise and the SNR bar go green.
5. Press S (or click Save) once the phase is steady.
6. cal_2by1.txt is written next to this script.

OUTPUT FORMAT
─────────────
# KrakenSDR 2-antenna phase calibration
# ch1 phase offset relative to ch0, degrees
# timestamp: 2026-06-25T14:30:00   SNR: 28.3 dB   std: 1.2 deg   frames: 30
-12.47

shawshank.py reads only the last non-comment line as a float.
"""

import os
import sys
import threading
import time
import logging

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.widgets import Button

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from iq_source.b210_source import B210Source

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────────
_HERE    = os.path.dirname(os.path.abspath(__file__))
CAL_FILE = os.path.join(_HERE, "cal_2by1.txt")

# ── B210 configuration ─────────────────────────────────────────────────────────
B210_DEVICE_ARGS = ""
B210_GAIN_DB     = 36.0
B210_FREQ_HZ     = 1_575_420_000.0
B210_RATE_SPS    = 2_400_000.0
B210_FRAME_SIZE  = 131_072

# ── Display constants ──────────────────────────────────────────────────────────
HISTORY_LEN     = 120    # frames kept in rolling plot
N_CAP_FRAMES    = 30     # frames averaged for final estimate
MIN_SNR_DB      = 15.0   # warn below this
STD_WARN_DEG    = 10.0   # warn if circular std exceeds this
REFRESH_MS      = 200    # plot refresh interval

BG    = "#0d0d0d"
PANEL = "#111111"
SPINE = "#2a2a2a"
TEXT  = "#c8c8c8"
GREEN = "#4caf76"
RED   = "#d9534f"
AMBER = "#e0a84d"
BLUE  = "#4d9de0"

plt.rcParams.update({
    "font.family":      "DejaVu Sans",
    "font.size":        9,
    "axes.facecolor":   PANEL,
    "axes.edgecolor":   SPINE,
    "axes.labelcolor":  TEXT,
    "axes.titlecolor":  TEXT,
    "axes.grid":        True,
    "grid.color":       "#1e1e1e",
    "grid.linewidth":   0.6,
    "xtick.color":      TEXT,
    "ytick.color":      TEXT,
    "figure.facecolor": BG,
    "text.color":       TEXT,
})

# ── Shared IQ buffer ───────────────────────────────────────────────────────────
_buf_lock = threading.Lock()
_shared   = {"rx": None, "running": True, "connected": False}

# ── B210 reader thread ─────────────────────────────────────────────────────────

_b210 = B210Source(
    freq_hz     = B210_FREQ_HZ,
    rate_sps    = B210_RATE_SPS,
    gain_db     = B210_GAIN_DB,
    frame_size  = B210_FRAME_SIZE,
    device_args = B210_DEVICE_ARGS,
    channels    = (0, 1),
)


def _reader():
    _b210.start()
    _shared["connected"] = True
    log.info("B210 streaming started")
    while _shared["running"]:
        try:
            frame = _b210.read_frame(timeout=2.0)   # (2, N) complex64
            with _buf_lock:
                _shared["rx"] = frame[:2].astype(np.complex128)
        except Exception as exc:
            if _shared["running"]:
                log.warning("B210: %s", exc)
    _b210.stop()


# ── DSP helpers ────────────────────────────────────────────────────────────────

def _measure(rx: np.ndarray):
    """
    Returns (phase_deg, snr_db) for one frame.
    phase_deg : ch1 phase relative to ch0 at the dominant bin of ch0
    snr_db    : peak-to-median SNR of ch0 spectrum (dB)
    """
    N    = min(rx.shape[1], 4096)
    ch0  = rx[0, :N]
    ch1  = rx[1, :N]
    F0   = np.fft.fft(ch0)
    F1   = np.fft.fft(ch1)
    peak = int(np.argmax(np.abs(F0)))
    phi  = float(np.rad2deg(np.angle(F1[peak] * np.conj(F0[peak]))))
    mag  = np.abs(F0).copy()
    pk_db = 20 * np.log10(mag[peak] + 1e-15)
    mag[peak] = 0.0
    floor_db  = float(np.median(20 * np.log10(mag + 1e-15)))
    return phi, pk_db - floor_db


def _circular_stats(angles_deg):
    """Returns (mean_deg, std_deg) using circular statistics (no wrap artifacts)."""
    r    = np.deg2rad(np.array(angles_deg, dtype=float))
    mean = float(np.rad2deg(np.arctan2(np.mean(np.sin(r)), np.mean(np.cos(r)))))
    rho  = float(np.abs(np.mean(np.exp(1j * r))))
    std  = float(np.rad2deg(np.sqrt(max(0.0, -2.0 * np.log(rho + 1e-12)))))
    return mean, std


# ── Calibration tool ──────────────────────────────────────────────────────────

class CalibrationTool:

    def __init__(self):
        self._phase_hist = []   # rolling live history
        self._capturing  = False
        self._cap_buf    = []   # (phase, snr) collected during capture
        self._result     = None  # (mean, std, avg_snr) after capture
        self._saved      = False
        self._last_rx    = None

        self._build_figure()
        self._timer = self.fig.canvas.new_timer(interval=REFRESH_MS)
        self._timer.add_callback(self._update)
        self._timer.start()

    # ── Figure ────────────────────────────────────────────────────────────────

    def _build_figure(self):
        self.fig = plt.figure(figsize=(12, 6), facecolor=BG)
        self.fig.canvas.manager.set_window_title(
            "KrakenSDR 2-Antenna Phase Calibration")
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)

        gs = gridspec.GridSpec(
            2, 3, figure=self.fig,
            hspace=0.55, wspace=0.32,
            left=0.06, right=0.97, top=0.82, bottom=0.10,
        )

        # ── Phase history plot (spans top 2 cols) ─────────────────────────
        self.ax_hist = self.fig.add_subplot(gs[0, :2])
        self.ax_hist.set_facecolor(PANEL)
        self.ax_hist.set_ylim(-185, 185)
        self.ax_hist.set_yticks(range(-180, 181, 45))
        self.ax_hist.set_xlabel("Frame", color=TEXT)
        self.ax_hist.set_ylabel("Δφ  ch1 − ch0  (°)", color=TEXT)
        self.ax_hist.set_title("Live Phase Difference", color=TEXT)
        self.ax_hist.axhline(0, color=SPINE, lw=0.8, ls="--")
        self._ln_live, = self.ax_hist.plot(
            [], [], color=BLUE, lw=1.2, marker="o", ms=3, label="Per-frame")
        self._ln_mean = self.ax_hist.axhline(
            y=0, color=GREEN, lw=2, ls="--", label="Captured mean", visible=False)
        self.ax_hist.legend(loc="upper right", fontsize=8,
                             facecolor=PANEL, labelcolor=TEXT)

        # ── SNR bar (top-right) ───────────────────────────────────────────
        self.ax_snr = self.fig.add_subplot(gs[0, 2])
        self.ax_snr.set_facecolor(PANEL)
        self.ax_snr.set_xlim(0, 1)
        self.ax_snr.set_ylim(0, 50)
        self.ax_snr.set_yticks([0, 10, 15, 20, 30, 40, 50])
        self.ax_snr.set_xticks([])
        self.ax_snr.set_ylabel("Tone SNR (dB)", color=TEXT)
        self.ax_snr.set_title("Signal Quality", color=TEXT)
        self.ax_snr.axhline(MIN_SNR_DB, color=AMBER, lw=1.2, ls="--",
                             label=f"Min {MIN_SNR_DB} dB")
        self.ax_snr.legend(fontsize=7, facecolor=PANEL, labelcolor=TEXT)
        self._snr_bar = self.ax_snr.bar([0.5], [0], width=0.6,
                                         color=RED, align="center")[0]

        # ── Progress bar area (bottom-left) ──────────────────────────────
        self.ax_prog = self.fig.add_subplot(gs[1, :2])
        self.ax_prog.set_facecolor(PANEL)
        self.ax_prog.set_xlim(0, N_CAP_FRAMES)
        self.ax_prog.set_ylim(0, 1)
        self.ax_prog.set_yticks([])
        self.ax_prog.set_xlabel("Frames captured", color=TEXT)
        self.ax_prog.set_title("Capture Progress", color=TEXT)
        self._prog_bar = self.ax_prog.barh(
            [0.5], [0], height=0.6, color=GREEN, align="center")[0]
        self._prog_lbl = self.ax_prog.text(
            N_CAP_FRAMES / 2, 0.5, "Ready — press S to capture",
            ha="center", va="center", color=TEXT, fontsize=10,
            fontfamily="DejaVu Sans Mono")

        # ── Result panel (bottom-right) ───────────────────────────────────
        self.ax_res = self.fig.add_subplot(gs[1, 2])
        self.ax_res.set_facecolor(PANEL)
        self.ax_res.axis("off")
        self._res_txt = self.ax_res.text(
            0.5, 0.5, "—", ha="center", va="center",
            color=TEXT, fontsize=11, fontfamily="DejaVu Sans Mono",
            transform=self.ax_res.transAxes)

        # ── Status bar ─────────────────────────────────────────────────────
        self.ax_stat = self.fig.add_axes(
            [0.05, 0.88, 0.65, 0.05], facecolor="#0a0a0a")
        self.ax_stat.set_xticks([]); self.ax_stat.set_yticks([])
        self._stat_txt = self.ax_stat.text(
            0.01, 0.35, "Starting B210…",
            transform=self.ax_stat.transAxes,
            color="#888888", fontsize=9.5, fontfamily="DejaVu Sans Mono")

        # ── Buttons ────────────────────────────────────────────────────────
        ax_save = self.fig.add_axes([0.72, 0.88, 0.12, 0.05])
        self.btn_save = Button(ax_save, "Save  (S)",
                               color="#1a2a1a", hovercolor="#2a4a2a")
        self.btn_save.label.set_color(GREEN)
        self.btn_save.label.set_fontfamily("DejaVu Sans Mono")
        self.btn_save.on_clicked(lambda _: self._save())

        ax_cap = self.fig.add_axes([0.85, 0.88, 0.12, 0.05])
        self.btn_cap = Button(ax_cap, "Capture",
                              color="#1a1a2a", hovercolor="#2a2a4a")
        self.btn_cap.label.set_color(BLUE)
        self.btn_cap.label.set_fontfamily("DejaVu Sans Mono")
        self.btn_cap.on_clicked(lambda _: self._start_capture())

    # ── Update (called by timer) ───────────────────────────────────────────

    def _update(self):
        with _buf_lock:
            rx = _shared.get("rx")

        if rx is None:
            conn = _shared.get("connected", False)
            self._stat_txt.set_text(
                "B210: connected — waiting for data…" if conn
                else "B210: starting…")
            self.fig.canvas.draw_idle()
            return

        if rx is self._last_rx:
            return
        self._last_rx = rx

        phi, snr = _measure(rx)
        self._phase_hist.append(phi)
        if len(self._phase_hist) > HISTORY_LEN:
            self._phase_hist.pop(0)

        # If capturing, feed the capture buffer
        if self._capturing:
            self._cap_buf.append((phi, snr))
            n = len(self._cap_buf)
            self._prog_bar.set_width(n)
            self._prog_lbl.set_text(f"Capturing…  {n}/{N_CAP_FRAMES}")
            if n >= N_CAP_FRAMES:
                self._finish_capture()

        # Phase history line
        xs = list(range(len(self._phase_hist)))
        self._ln_live.set_data(xs, self._phase_hist)
        self.ax_hist.set_xlim(0, max(50, len(self._phase_hist)))

        # SNR bar colour
        snr_col = GREEN if snr >= MIN_SNR_DB else AMBER if snr >= 8 else RED
        self._snr_bar.set_height(snr)
        self._snr_bar.set_color(snr_col)

        # Status line
        snr_tag = "✓" if snr >= MIN_SNR_DB else "!"
        status = (
            f"Δφ = {phi:+7.2f}°    SNR = {snr:5.1f} dB [{snr_tag}]   "
            f"Heimdall {'●' if _shared['connected'] else '○'}"
        )
        self._stat_txt.set_text(status)
        self._stat_txt.set_color(GREEN if snr >= MIN_SNR_DB else AMBER)

        self.fig.canvas.draw_idle()

    # ── Capture ────────────────────────────────────────────────────────────

    def _start_capture(self):
        if self._capturing:
            return
        self._cap_buf    = []
        self._result     = None
        self._capturing  = True
        self._prog_bar.set_width(0)
        self._prog_lbl.set_text(f"Capturing…  0/{N_CAP_FRAMES}")
        self._ln_mean.set_visible(False)
        self._res_txt.set_text("—")
        log.info("Capture started (%d frames)", N_CAP_FRAMES)

    def _finish_capture(self):
        self._capturing = False
        phases  = [p for p, _ in self._cap_buf]
        snrs    = [s for _, s in self._cap_buf]
        mean, std = _circular_stats(phases)
        avg_snr   = float(np.mean(snrs))
        self._result = (mean, std, avg_snr)

        col = GREEN if (std < STD_WARN_DEG and avg_snr >= MIN_SNR_DB) else AMBER

        self._ln_mean.set_ydata([mean, mean])
        self._ln_mean.set_visible(True)
        self._ln_mean.set_color(col)

        warn = []
        if avg_snr < MIN_SNR_DB:
            warn.append(f"SNR {avg_snr:.1f} dB < {MIN_SNR_DB} dB")
        if std > STD_WARN_DEG:
            warn.append(f"std {std:.1f}° > {STD_WARN_DEG}°")

        warn_str = f"\nWARN: {', '.join(warn)}" if warn else ""

        self._res_txt.set_text(
            f"mean  {mean:+.2f}°\n"
            f" std  ±{std:.2f}°\n"
            f" SNR  {avg_snr:.1f} dB"
            f"{warn_str}"
        )
        self._res_txt.set_color(col)

        self._prog_lbl.set_text(
            f"Done  {N_CAP_FRAMES}/{N_CAP_FRAMES} frames — press S to save")
        self._prog_lbl.set_color(col)

        log.info("Capture done: mean=%.2f°  std=%.2f°  SNR=%.1f dB",
                 mean, std, avg_snr)

    # ── Save ───────────────────────────────────────────────────────────────

    def _save(self):
        if self._result is None:
            log.warning("Nothing captured yet — press Capture first")
            self._stat_txt.set_text("Nothing captured yet — press Capture first")
            self._stat_txt.set_color(AMBER)
            self.fig.canvas.draw_idle()
            return

        mean, std, avg_snr = self._result
        ts = time.strftime("%Y-%m-%dT%H:%M:%S")
        lines = [
            "# KrakenSDR 2-antenna phase calibration",
            "# ch1 phase offset relative to ch0, degrees",
            f"# timestamp: {ts}   SNR: {avg_snr:.1f} dB   "
            f"std: {std:.2f} deg   frames: {N_CAP_FRAMES}",
            f"{mean:.6f}",
        ]
        os.makedirs(os.path.dirname(CAL_FILE) or ".", exist_ok=True)
        with open(CAL_FILE, "w") as f:
            f.write("\n".join(lines) + "\n")

        self._saved = True
        msg = f"Saved  {mean:+.2f}°  →  {CAL_FILE}"
        log.info(msg)
        self._stat_txt.set_text(msg)
        self._stat_txt.set_color(GREEN)
        self.fig.canvas.draw_idle()

    def _on_key(self, event):
        if event.key in ("s", "S"):
            self._save()
        elif event.key in ("c", "C"):
            self._start_capture()

    def run(self):
        plt.show()


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    print("─" * 60)
    print("  USRP B210 2-Antenna Phase Calibration")
    print(f"  Output : {CAL_FILE}")
    print(f"  B210   : {B210_FREQ_HZ/1e6:.3f} MHz, {B210_RATE_SPS/1e6:.1f} MSPS, {B210_GAIN_DB} dB")
    print("─" * 60)
    print("  1. Place jammer 1 m from array at BORESIGHT (0°)")
    print("     Boresight = perpendicular to the line joining the two antennas")
    print("  2. Turn jammer ON")
    print("  3. Watch Δφ stabilise and SNR go green")
    print("  4. Press C to capture, then S to save")
    print("─" * 60)

    t = threading.Thread(target=_reader, daemon=True, name="heimdall-cal")
    t.start()

    tool = CalibrationTool()
    tool.run()

    _shared["running"] = False


if __name__ == "__main__":
    main()
