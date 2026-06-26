"""
USRP B210 IQ source — drop-in replacement for Heimdall TCP reader.

Delivers frames of shape (2, frame_size) dtype=complex64 via an internal queue.
Both channels share the AD9361 LO: hardware phase-coherent, no firmware sync needed.
"""

import threading
import queue

import numpy as np

try:
    import uhd
except ImportError as e:
    raise ImportError(
        "UHD Python bindings not found. Install with:\n"
        "  sudo apt install python3-uhd uhd-host\n"
        "  sudo uhd_images_downloader\n"
        f"Original error: {e}"
    )


class B210Source:
    """
    Dual-channel IQ capture from a USRP B210 via UHD.

    Parameters
    ----------
    freq_hz      : Centre frequency in Hz (default GPS L1 = 1575.42e6)
    rate_sps     : Sample rate in samples/sec (default 2.4e6)
    gain_db      : RX gain in dB (default 36)
    frame_size   : Samples per channel per delivered frame (default 131072)
    queue_depth  : Max queued frames before dropping oldest (default 8)
    device_args  : UHD device args string, e.g. "serial=34D04E6" or "" for auto
    channels     : Tuple of channel indices to capture (default (0, 1))
    """

    def __init__(
        self,
        freq_hz: float = 1_575_420_000.0,
        rate_sps: float = 2_400_000.0,
        gain_db: float = 36.0,
        frame_size: int = 131_072,
        queue_depth: int = 8,
        device_args: str = "",
        channels: tuple = (0, 1),
    ):
        self.freq_hz    = freq_hz
        self.rate_sps   = rate_sps
        self.gain_db    = gain_db
        self.frame_size = frame_size
        self.channels   = list(channels)
        self.n_channels = len(channels)

        self._q: queue.Queue = queue.Queue(maxsize=queue_depth)
        self._running = False
        self._thread: threading.Thread | None = None
        self._usrp    = None
        self._streamer = None

        print(f"[B210Source] Opening USRP (args='{device_args}')...")
        self._usrp = uhd.usrp.MultiUSRP(device_args)

        self._usrp.set_rx_rate(rate_sps)
        actual_rate = self._usrp.get_rx_rate()
        print(f"[B210Source] Sample rate: {actual_rate/1e6:.3f} MSPS")

        tune_req = uhd.types.TuneRequest(freq_hz)
        for ch in self.channels:
            self._usrp.set_rx_freq(tune_req, ch)
            self._usrp.set_rx_gain(gain_db, ch)
            print(
                f"[B210Source] CH{ch}: "
                f"freq={self._usrp.get_rx_freq(ch)/1e6:.3f} MHz, "
                f"gain={self._usrp.get_rx_gain(ch):.1f} dB"
            )

        st_args = uhd.usrp.StreamArgs("fc32", "sc16")
        st_args.channels = self.channels
        self._streamer = self._usrp.get_rx_stream(st_args)
        print(f"[B210Source] Streamer ready for channels {self.channels}")

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        stream_cmd = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)
        stream_cmd.stream_now = False
        stream_cmd.time_spec = self._usrp.get_time_now() + uhd.types.TimeSpec(0.1)
        self._streamer.issue_stream_cmd(stream_cmd)
        self._thread = threading.Thread(
            target=self._recv_loop, daemon=True, name="B210RxThread"
        )
        self._thread.start()
        print("[B210Source] Streaming started.")

    def stop(self) -> None:
        self._running = False
        try:
            stop_cmd = uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont)
            self._streamer.issue_stream_cmd(stop_cmd)
        except Exception:
            pass
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        print("[B210Source] Stopped.")

    def read_frame(self, timeout: float = 2.0) -> np.ndarray:
        """
        Block until a frame is available, then return it.

        Returns
        -------
        np.ndarray, shape (n_channels, frame_size), dtype=complex64
        """
        return self._q.get(timeout=timeout)

    def close(self) -> None:
        self.stop()
        self._usrp = None

    # ------------------------------------------------------------------
    # Internal receive loop
    # ------------------------------------------------------------------

    def _recv_loop(self) -> None:
        chunk    = 4096
        buf      = np.zeros((self.n_channels, chunk), dtype=np.complex64)
        accum    = np.zeros((self.n_channels, self.frame_size), dtype=np.complex64)
        accum_ptr = 0
        metadata  = uhd.types.RXMetadata()

        while self._running:
            try:
                n = self._streamer.recv(buf, metadata)
            except Exception as exc:
                if self._running:
                    print(f"[B210Source] recv() exception: {exc}")
                break

            if metadata.error_code not in (
                uhd.types.RXMetadataErrorCode.none,
                uhd.types.RXMetadataErrorCode.overflow,
            ):
                print(f"[B210Source] RX error: {metadata.strerror()}")
                continue

            if n <= 0:
                continue

            remaining = self.frame_size - accum_ptr
            copy_n = min(n, remaining)
            accum[:, accum_ptr: accum_ptr + copy_n] = buf[:, :copy_n]
            accum_ptr += copy_n

            if accum_ptr >= self.frame_size:
                frame = accum.copy()
                try:
                    self._q.put_nowait(frame)
                except queue.Full:
                    try:
                        self._q.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        self._q.put_nowait(frame)
                    except queue.Full:
                        pass

                excess = n - copy_n
                if excess > 0:
                    accum[:, :excess] = buf[:, copy_n: copy_n + excess]
                    accum_ptr = excess
                else:
                    accum_ptr = 0
