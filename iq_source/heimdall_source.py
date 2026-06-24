"""
iq_source/heimdall_source.py

KrakenSDR / Heimdall DAQ IQ source.
Reads coherent 5-channel IQ from the Heimdall DAQ firmware over TCP and
exposes the requested channels to the DSP pipeline via shared_data.

──────────────────────────────────────────────────────────────────────────
Heimdall DAQ TCP frame format  (heimdall_daq_fw ≥ 1.0, native byte order):

  Handshake : client sends b'streaming' after connect
  Per frame : client sends b'IQDownload', server sends:
                1024-byte iq_header_struct  (see iq_header.h)
                n_ch × n_samp complex64 payload  (channel-major C order)
  Close     : client sends b'q'

Default host/port matches the Heimdall DAQ ethernet server defaults.
Set out_data_iface_type = eth  in  daq_chain_config.ini  before starting.
──────────────────────────────────────────────────────────────────────────
"""

import os
import socket
import struct
import threading
import logging
import time
import numpy as np

from iq_source.synthetic_source import shared_data, _lock

log = logging.getLogger(__name__)

_HEADER_SIZE  = 1024
_SYNC_WORD    = 0x2BF7B95A
_FRAME_DATA   = 0           # frame_type == 0 → real ADC data
_PORT_DEFAULT = 5000
_RETRY_DELAY  = 2.0
_MAX_RETRIES  = 0           # 0 = retry forever

_HDR_FMT = "II16sIIIQQQIQIIQIII" + "I" * 32 + "IIII" + "I" * 192 + "I"


class HeimdallSource:
    """
    Reads coherent multi-channel IQ from a running Heimdall DAQ instance.

    Parameters
    ----------
    host        : Heimdall host  (default: env HEIMDALL_HOST or "localhost")
    port        : Heimdall port  (default: env HEIMDALL_PORT or 5000)
    n_use_ch    : how many channels to pass downstream
    timeout_s   : socket read timeout
    """

    def __init__(
        self,
        host:      str   = None,
        port:      int   = None,
        n_use_ch:  int   = 4,
        timeout_s: float = 10.0,
    ):
        self.host      = host or os.getenv("HEIMDALL_HOST", "localhost")
        self.port      = int(port or os.getenv("HEIMDALL_PORT", str(_PORT_DEFAULT)))
        self.n_use_ch  = n_use_ch
        self.timeout_s = timeout_s
        self._sock     = None
        self._thread   = None
        self._running  = False

    # ── Socket helpers ─────────────────────────────────────────────────────

    def _recv_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self._sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("Heimdall socket closed unexpectedly")
            buf += chunk
        return bytes(buf)

    def _connect(self) -> bool:
        attempt = 0
        while shared_data["running"] and self._running:
            attempt += 1
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.settimeout(self.timeout_s)
                sock.connect((self.host, self.port))
                self._sock = sock
                self._sock.sendall(b"streaming")   # Heimdall handshake
                log.info("Heimdall: connected to %s:%d", self.host, self.port)
                shared_data["source_type"] = "heimdall"
                return True
            except OSError as exc:
                log.warning("Heimdall: connect attempt %d failed — %s", attempt, exc)
                if _MAX_RETRIES and attempt >= _MAX_RETRIES:
                    return False
                time.sleep(_RETRY_DELAY)
        return False

    def _close_socket(self):
        if self._sock:
            try:
                self._sock.sendall(b"q")
            except Exception:
                pass
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None

    # ── Frame parser ───────────────────────────────────────────────────────

    def _decode_header(self, raw: bytes) -> dict:
        vals = struct.unpack(_HDR_FMT, raw)
        return {
            "sync_word":          vals[0],
            "frame_type":         vals[1],
            "active_ant_chs":     vals[4],
            "rf_center_freq":     vals[6],
            "sampling_freq":      vals[8],
            "cpi_length":         vals[9],
            "sample_bit_depth":   vals[15],
            "delay_sync_flag":    vals[49],
            "iq_sync_flag":       vals[50],
            "noise_source_state": vals[52],
        }

    def _read_frame(self, first: bool = False) -> np.ndarray:
        """
        Read one Heimdall frame.
        Returns (n_use_ch, n_samp) complex64 array, or None for non-data frames.
        """
        if not first:
            self._sock.sendall(b"IQDownload")

        raw_hdr = self._recv_exact(_HEADER_SIZE)
        hdr = self._decode_header(raw_hdr)

        if hdr["sync_word"] != _SYNC_WORD:
            raise ValueError(f"Bad sync word: 0x{hdr['sync_word']:08x}")

        n_ch    = hdr["active_ant_chs"]
        n_samp  = hdr["cpi_length"]
        depth   = hdr["sample_bit_depth"]
        n_bytes = (n_samp * n_ch * 2 * depth) // 8

        raw_iq = self._recv_exact(n_bytes)

        # Skip calibration / noise-source frames — not real ADC data
        if hdr["frame_type"] != _FRAME_DATA:
            return None

        X = np.frombuffer(raw_iq, dtype=np.complex64).reshape(n_ch, n_samp).copy()
        return X[: self.n_use_ch]

    # ── Main thread ────────────────────────────────────────────────────────

    def _run(self):
        if not self._connect():
            log.error("Heimdall: could not connect — source thread exiting")
            return

        first = True
        while shared_data["running"] and self._running:
            try:
                frame = self._read_frame(first=first)
                first = False
                if frame is None:
                    continue  # calibration / dummy frame — skip
                with _lock:
                    shared_data["rx_buffer"] = frame
            except (ConnectionError, OSError) as exc:
                log.warning("Heimdall: read error — %s  (reconnecting…)", exc)
                self._close_socket()
                first = True
                if not self._connect():
                    break
            except (struct.error, ValueError) as exc:
                log.warning("Heimdall: protocol error — %s", exc)
                first = False
            except Exception as exc:
                log.error("Heimdall: unexpected error — %s", exc)
                time.sleep(0.1)

    def start(self):
        self._running = True
        self._thread  = threading.Thread(target=self._run, daemon=True,
                                         name="heimdall-source")
        self._thread.start()

    def stop_source(self):
        self._running = False
        self._close_socket()

    def stop(self):
        self._running = False
        shared_data["running"] = False
        self._close_socket()
