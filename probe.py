#!/usr/bin/env python3
"""
probe.py — KrakenSDR 2-channel IQ probe (Heimdall DAQ firmware)

Connects to a running Heimdall DAQ instance (TCP port 5000), reads frames
from ch0 and ch1, and prints per-channel signal stats. Optionally saves
raw IQ to a .npy file for offline inspection.

Requirements
------------
  Heimdall DAQ must be running with  out_data_iface_type = eth
  Start it with:
    cd ~/heimdall_daq_fw/Firmware && sudo ./daq_start_sm.sh

Usage
-----
  python probe.py                          # 20 frames, no save
  python probe.py --frames 100            # collect more frames
  python probe.py --save capture.npy      # save IQ arrays to .npy
  python probe.py --host 192.168.1.10     # remote Heimdall host
  python probe.py --port 5000             # custom port (default: 5000)
  python probe.py --channels 0 1         # channel indices to display

Environment variables
---------------------
  HEIMDALL_HOST   overrides --host default (localhost)
  HEIMDALL_PORT   overrides --port default (5000)
"""

import argparse
import os
import socket
import struct
import sys
import time

import numpy as np

# ── Heimdall DAQ TCP frame constants (heimdall_daq_fw ≥ 1.0) ─────────────
_HEADER_SIZE = 1024
_SYNC_WORD   = 0x2BF7B95A
_FRAME_DATA  = 0        # frame_type == 0 means real ADC data
_PORT_DEFAULT = 5000

# Struct format exactly matching iq_header_struct in iq_header.h
# Native byte order with natural alignment — struct.calcsize == 1024
_HDR_FMT = "II16sIIIQQQIQIIQIII" + "I" * 32 + "IIII" + "I" * 192 + "I"


# ── Low-level helpers ──────────────────────────────────────────────────────

def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Socket closed unexpectedly")
        buf += chunk
    return bytes(buf)


def _decode_header(raw: bytes) -> dict:
    """Unpack the 1024-byte IQ header into a dict."""
    vals = struct.unpack(_HDR_FMT, raw)
    # Pull out the fields we actually care about
    return {
        "sync_word":         vals[0],
        "frame_type":        vals[1],
        "hardware_id":       vals[2].rstrip(b'\x00').decode(errors='replace'),
        "unit_id":           vals[3],
        "active_ant_chs":    vals[4],
        "rf_center_freq":    vals[6],
        "adc_sampling_freq": vals[7],
        "sampling_freq":     vals[8],
        "cpi_length":        vals[9],
        "cpi_index":         vals[12],
        "sample_bit_depth":  vals[15],
        "adc_overdrive_flags": vals[16],
        "delay_sync_flag":   vals[49],
        "iq_sync_flag":      vals[50],
        "sync_state":        vals[51],
        "noise_source_state": vals[52],
    }


def _read_frame(sock: socket.socket, first: bool = False):
    """
    Read one Heimdall frame.

    Returns
    -------
    hdr : dict       — decoded header fields
    X   : np.ndarray — shape (n_ch, n_samp), complex64

    The server pushes the first frame automatically after the 'streaming'
    handshake. Every subsequent frame requires an 'IQDownload' request.
    """
    if not first:
        sock.sendall(b"IQDownload")

    raw_hdr = _recv_exact(sock, _HEADER_SIZE)
    hdr = _decode_header(raw_hdr)

    if hdr["sync_word"] != _SYNC_WORD:
        raise ValueError(f"Bad sync word: 0x{hdr['sync_word']:08x}")

    n_ch    = hdr["active_ant_chs"]
    n_samp  = hdr["cpi_length"]
    depth   = hdr["sample_bit_depth"]     # bits per component (32 for CF32)
    n_bytes = (n_samp * n_ch * 2 * depth) // 8

    raw_iq = _recv_exact(sock, n_bytes)
    # Layout: (n_ch * n_samp) complex64 samples, channel-major order
    X = np.frombuffer(raw_iq, dtype=np.complex64).reshape(n_ch, n_samp).copy()
    return hdr, X


# ── Per-channel stats ──────────────────────────────────────────────────────

def _channel_stats(x: np.ndarray, fs: float) -> dict:
    n    = len(x)
    pwr  = float(np.mean(np.abs(x) ** 2))
    pwr_dbfs = 10 * np.log10(pwr + 1e-15)

    win  = np.blackman(n)
    spec = np.fft.fftshift(np.fft.fft(x * win))
    mag  = np.abs(spec) / (np.sum(win) / 2 + 1e-12)
    db   = 20 * np.log10(mag + 1e-15)

    peak_idx    = int(np.argmax(db))
    peak_dbfs   = float(db[peak_idx])
    freqs       = np.fft.fftshift(np.fft.fftfreq(n, 1.0 / fs))
    peak_offset = float(freqs[peak_idx])
    dc_mag      = float(np.abs(np.mean(x)))

    return dict(power_dbfs=pwr_dbfs, peak_dbfs=peak_dbfs,
                peak_offset=peak_offset, dc_mag=dc_mag)


# ── Pretty print helpers ───────────────────────────────────────────────────

def _bar(db_val: float, lo: float = -60.0, hi: float = 0.0, width: int = 30) -> str:
    frac   = max(0.0, min(1.0, (db_val - lo) / (hi - lo)))
    filled = int(frac * width)
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def _sync_label(hdr: dict) -> str:
    d = hdr["delay_sync_flag"]
    q = hdr["iq_sync_flag"]
    if d == 1 and q == 1:
        return "SYNC OK"
    if d == 0 and q == 0:
        return "NO SYNC (delay+IQ)"
    if d == 0:
        return "NO SYNC (delay)"
    return "NO SYNC (IQ)"


def _print_frame(hdr: dict, stats: list, ch_labels: list):
    sync = _sync_label(hdr)
    ns   = hdr["noise_source_state"]
    print(f"\n  Frame #{hdr['cpi_index']:>6d}  |"
          f"  fc={hdr['rf_center_freq']/1e6:.4f} MHz"
          f"  fs={hdr['sampling_freq']/1e6:.3f} MSPS"
          f"  ch={hdr['active_ant_chs']}"
          f"  [{sync}]"
          + (f"  [NOISE SRC ON]" if ns else ""))
    print("  " + "-" * 74)
    hdr_line = f"  {'CH':<6}{'Power (dBFS)':>14}  {'Bar':^32}  {'Peak offset':>12}  DC"
    print(hdr_line)
    print("  " + "-" * 74)
    for label, st in zip(ch_labels, stats):
        bar = _bar(st["power_dbfs"])
        dc  = "high" if st["dc_mag"] > 0.05 else "ok"
        pk  = st["peak_offset"] / 1e3
        print(f"  {label:<6}{st['power_dbfs']:>10.1f} dBFS  {bar}  {pk:>+9.2f} kHz  {dc}")
    print("  " + "-" * 74)


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="KrakenSDR 2-channel IQ probe via Heimdall DAQ"
    )
    parser.add_argument("--host",     default=None,
                        help="Heimdall host (default: HEIMDALL_HOST or localhost)")
    parser.add_argument("--port",     type=int, default=None,
                        help=f"Heimdall port (default: HEIMDALL_PORT or {_PORT_DEFAULT})")
    parser.add_argument("--frames",   type=int, default=20,
                        help="Number of frames to capture (default: 20)")
    parser.add_argument("--save",     default=None,
                        help="Save captured IQ to .npy  shape=(n_ch, total_samp)")
    parser.add_argument("--timeout",  type=float, default=60.0,
                        help="Socket timeout in seconds (default: 60)")
    parser.add_argument("--channels", type=int, nargs="+", default=[0, 1],
                        help="Channel indices to display (default: 0 1)")
    parser.add_argument("--all-frames", action="store_true",
                        help="Print all frame types (default: skip non-data frames)")
    args = parser.parse_args()

    host = args.host or os.getenv("HEIMDALL_HOST", "localhost")
    port = args.port or int(os.getenv("HEIMDALL_PORT", str(_PORT_DEFAULT)))

    # ── Connect ───────────────────────────────────────────────────────────
    print(f"\n  KrakenSDR Probe  —  connecting to Heimdall at {host}:{port} ...")
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(args.timeout)
        sock.connect((host, port))
    except OSError as exc:
        print(f"\n  ERROR: cannot connect to Heimdall — {exc}")
        print("  Is Heimdall running with out_data_iface_type = eth?")
        print("  Start it:  cd ~/heimdall_daq_fw/Firmware && sudo ./daq_start_sm.sh")
        sys.exit(1)

    # Heimdall handshake: send 'streaming', server then pushes the first frame
    sock.sendall(b"streaming")
    print(f"  Connected. Reading {args.frames} frames ...\n")

    # ── Capture ───────────────────────────────────────────────────────────
    collected = {ch: [] for ch in args.channels}
    frame_count   = 0
    skipped_count = 0
    first_frame   = True
    t_start       = time.time()

    try:
        while frame_count < args.frames:
            try:
                hdr, X = _read_frame(sock, first=first_frame)
                first_frame = False
            except (ConnectionError, ValueError, struct.error) as exc:
                print(f"  Warning: frame error ({exc}), aborting")
                break

            # Skip calibration / dummy frames unless --all-frames requested
            if hdr["frame_type"] != _FRAME_DATA and not args.all_frames:
                skipped_count += 1
                first_frame = False
                continue

            n_rx = X.shape[0]
            for ch in args.channels:
                if ch < n_rx:
                    collected[ch].append(X[ch].copy())

            stats = []
            for ch in args.channels:
                if ch < n_rx:
                    stats.append(_channel_stats(X[ch], float(hdr["sampling_freq"])))
                else:
                    print(f"  Warning: frame has only {n_rx} channels — CH{ch} not available")

            if stats:
                _print_frame(hdr, stats, [f"CH{ch}" for ch in args.channels if ch < n_rx])

            frame_count += 1

    except KeyboardInterrupt:
        print("\n  Interrupted.")
    finally:
        sock.sendall(b"q")
        sock.close()

    elapsed = time.time() - t_start
    print(f"\n  Captured {frame_count} data frames in {elapsed:.2f}s"
          + (f"  ({skipped_count} non-data frames skipped)" if skipped_count else ""))

    # ── Summary stats ─────────────────────────────────────────────────────
    print("\n  === Summary ===")
    for ch in args.channels:
        bufs = collected[ch]
        if not bufs:
            print(f"  CH{ch}: no data")
            continue
        flat     = np.concatenate(bufs)
        pwr_mean = 10 * np.log10(np.mean(np.abs(flat) ** 2) + 1e-15)
        dc       = float(np.abs(np.mean(flat)))
        print(f"  CH{ch}: mean power = {pwr_mean:.1f} dBFS,  DC offset = {dc:.4f}")

    # ── Save ──────────────────────────────────────────────────────────────
    if args.save and any(collected[ch] for ch in args.channels):
        arrays = []
        for ch in args.channels:
            if collected[ch]:
                arrays.append(np.concatenate(collected[ch]))
        if arrays:
            min_len = min(a.shape[0] for a in arrays)
            out = np.stack([a[:min_len] for a in arrays])  # (n_ch, total_samp)
            os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
            np.save(args.save, out)
            print(f"\n  IQ saved → {args.save}  shape={out.shape}  dtype={out.dtype}")
            print(f"  Load with:  X = np.load('{args.save}')   # X[0]=ch0, X[1]=ch1")

    print()


if __name__ == "__main__":
    main()
