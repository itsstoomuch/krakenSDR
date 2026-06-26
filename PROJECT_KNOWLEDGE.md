# KrakenSDR Anti-Jam Project — Complete Knowledge Document

> Generated 2026-06-25. This document contains everything needed to understand, operate, debug, and continue this project from scratch.

---

## Table of Contents

1. [Project Goal](#1-project-goal)
2. [Hardware](#2-hardware)
3. [System Layout](#3-system-layout)
4. [Two Active Pipelines](#4-two-active-pipelines)
5. [Heimdall DAQ Firmware](#5-heimdall-daq-firmware)
6. [2by1 Pipeline — shawshank.py](#6-2by1-pipeline--shawshankpy)
7. [DSP Methodology](#7-dsp-methodology)
8. [Phase Calibration](#8-phase-calibration)
9. [GPS Integration](#9-gps-integration)
10. [4-Element URA Pipeline](#10-4-element-ura-pipeline)
11. [Full Startup Sequence](#11-full-startup-sequence)
12. [Known Bugs Fixed](#12-known-bugs-fixed)
13. [Known Gotchas](#13-known-gotchas)
14. [Checkpoints & Current Status](#14-checkpoints--current-status)
15. [Output Expectations](#15-output-expectations)

---

## 1. Project Goal

Build a real-time GPS anti-jamming system using a **KrakenSDR 5-channel coherent SDR**. The system:

1. Receives GPS L1 (1575.42 MHz) IQ data from 2 antennas via the KrakenSDR
2. Detects GPS jammers using JNR (Jammer-to-Noise Ratio) thresholding
3. Estimates jammer direction of arrival (DOA) using the **MUSIC algorithm**
4. Nulls the jammer using **MVDR beamforming** while preserving the GPS look direction (boresight/zenith)
5. Feeds the nulled IQ stream to **gnss-sdr** via UDP loopback
6. gnss-sdr acquires GPS satellites and produces NMEA position output
7. The operator sees all of this live in a Tkinter GUI with spectrum, DOA, and GPS panels

**Demo sequence:** GPS locked → jammer turned ON (GPS lock lost) → operator clicks ANTI-JAMMING ON → MVDR null placed on jammer → GPS re-acquires.

---

## 2. Hardware

### KrakenSDR
- 5 × RTL2838 DVB-T dongles with R820T/2 tuner, coherently clocked
- All 5 pre-programmed at factory: serial numbers **1000** (control), **1001, 1002, 1003, 1004**
- USB: single USB connector, appears as 5 separate USB devices
- Host: HP Laptop 15 (Ubuntu, x86_64, kernel 7.0.0-15-generic)

### Active antenna configuration (2by1 / shawshank pipeline)
- **2 antennas**: ch0 (serial 1000) and ch1 (serial 1001)
- Layout: 1D ULA (uniform linear array), antenna spacing **λ/2 = 0.09515 m** at GPS L1
- Boresight (0°) = perpendicular to the line joining the two antennas = GPS overhead direction

### Broader config (4-element URA, not currently used in shawshank)
- 4 antennas in 2×2 URA, positions in `config.yaml`
- ch0=(0,0), ch1=(1,0), ch2=(0,1), ch3=(1,1), spacing λ/2

### RTL-SDR dongles — lsusb
```
Bus 001 Device 019-023: ID 0bda:2838 Realtek RTL2838 DVB-T  (×5)
```

---

## 3. System Layout

```
~/krekanSDR/              ← Main project (this repo)
~/heimdall_daq_fw/        ← Heimdall DAQ firmware (C binaries + Python control)
~/librtlsdr/              ← krakenrf librtlsdr (built, installed to /usr/local)
~/kfr/                    ← krakenrf KFR DSP library (built, vec.hpp patched, installed)
```

### krekanSDR directory tree
```
krekanSDR/
├── 2by1/
│   ├── shawshank.py          ← PRIMARY: 2-antenna anti-jam app (Tkinter GUI)
│   ├── calibrate_2by1.py     ← Phase calibration tool (matplotlib GUI)
│   └── cal_2by1.txt          ← Written by calibration tool, read by shawshank.py
├── calibration/
│   ├── calibrate.py          ← 4-element calibration (not used in 2by1)
│   └── cal_shawshank.txt     ← LEGACY/UNUSED leftover, not read by any current code
├── config.yaml               ← 4-element URA config (not used by shawshank.py)
├── dsp/
│   ├── beamform.py           ← MVDR beamformer (4-element)
│   ├── covariance.py         ← Covariance matrix estimation
│   ├── geometry.py           ← Array geometry / steering vectors
│   └── music.py              ← MUSIC DOA algorithm (4-element)
├── gnss/
│   ├── antijam.conf          ← gnss-sdr config (Custom_UDP_Signal_Source, port 1234)
│   ├── gnss_nmea.nmea        ← Written by gnss-sdr at runtime
│   └── nmea_monitor.py       ← Daemon thread tailing NMEA file, parses GGA/GSV
├── iq_source/
│   ├── heimdall_source.py    ← Heimdall TCP reader (rewritten to correct protocol)
│   ├── file_source.py        ← Offline IQ file reader
│   ├── recorder.py           ← IQ recorder
│   └── synthetic_source.py   ← Synthetic jammer simulation
├── pipeline/
│   ├── realtime.py           ← RealtimeEngine + _UdpWriter (4-element, not used in shawshank)
│   └── offline.py            ← Offline processing pipeline
├── dashboard/
│   └── app.py                ← Dash/Flask web dashboard (4-element, separate from shawshank GUI)
├── plots/                    ← Plot utilities
├── probe.py                  ← Heimdall diagnostic tool (rewritten to correct protocol)
└── tests/
    └── test_synthetic.py     ← Synthetic pipeline tests
```

---

## 4. Two Active Pipelines

### Pipeline A — 2by1 / shawshank (PRIMARY, currently in use)
- **Entry point**: `python 2by1/shawshank.py`
- 2 antennas, self-contained Tkinter GUI
- All DSP is inside `shawshank.py` — does NOT use `dsp/`, `pipeline/`, or `config.yaml`
- Has its own Heimdall reader, decimator, MUSIC, MVDR, UDP writer, GPS display

### Pipeline B — 4-element URA (built but not currently being demoed)
- **Entry point**: `python dashboard/app.py`
- Uses `iq_source/heimdall_source.py` → `pipeline/realtime.py` → dashboard
- Config via `config.yaml`
- gnss-sdr integration same as Pipeline A (same `gnss/antijam.conf`)

---

## 5. Heimdall DAQ Firmware

### What it is
Heimdall is the KrakenSDR DAQ firmware. It runs as a chain of C processes + Python control scripts that reads IQ from all 5 RTL-SDR dongles simultaneously (coherently clocked), performs decimation and delay synchronization, then serves IQ frames over TCP on port 5000.

### Process chain
```
rtl_daq.out → rebuffer.out → decimate.out → delay_sync.py → iq_server.out
                                           → hw_controller.py (parallel)
```

### Key paths
```
~/heimdall_daq_fw/Firmware/          ← run scripts from here
~/heimdall_daq_fw/Firmware/_daq_core/ ← C binaries + Python DAQ scripts
~/heimdall_daq_fw/Firmware/_logs/    ← per-process logs (check here on failure)
~/heimdall_daq_fw/Firmware/daq_chain_config.ini  ← Heimdall config
```

### Config changes made to daq_chain_config.ini
| Parameter | Old | New |
|---|---|---|
| `center_freq` | 700000000 | 1575420000 (GPS L1) |
| `adpis_gains_init` | 0,0,0,0,0 | 14,14,14,14,14 (≈36 dB) |
| `out_data_iface_type` | shmem | eth |

### Start / stop
```bash
# Stop
cd ~/heimdall_daq_fw/Firmware && sudo ./daq_stop.sh

# Start
cd ~/heimdall_daq_fw/Firmware && sudo ./daq_start_sm.sh
```

Success output ends with:
```
Have a coffee watch radar
```

### Verify running
```bash
ss -tlnp | grep 5000
# Should show: LISTEN 0 5 0.0.0.0:5000 0.0.0.0:*
```

### CRITICAL — usbfs fix (required after every reboot)
Without this, the RTL dongles fail with `Failed to submit transfer 0` and `-4 (LIBUSB_ERROR_NO_DEVICE)` errors:
```bash
echo 0 | sudo tee /sys/module/usbcore/parameters/usbfs_memory_mb
```
This resets on every reboot. Always run before `daq_start_sm.sh`.

### If dongles are in a bad state
If all 5 show in `lsusb` but Heimdall still fails with `-4` I2C errors: **physically unplug and replug the KrakenSDR USB**, then restart.

### TCP Protocol (CORRECT — do not change)
| Field | Value |
|---|---|
| Port | **5000** |
| Connect handshake | Client sends `b"streaming"` immediately |
| First frame | Server auto-pushes after handshake |
| Subsequent frames | Client sends `b"IQDownload"` → server sends frame |
| Header size | **1024 bytes** |
| Sync word | **`0x2BF7B95A`** |
| Payload dtype | **complex64** (float32 I + float32 Q) |
| Payload shape | `(n_ch, cpi_length)` complex64, channel-major |

Header struct:
```python
_HDR_FMT = "II16sIIIQQQIQIIQIII" + "I"*32 + "IIII" + "I"*192 + "I"
# struct.calcsize == 1024
```

Key header fields (tuple indices):
- `[0]` sync_word — must be `0x2BF7B95A`
- `[1]` frame_type — 0=DATA, skip non-zero
- `[4]` active_ant_chs — number of channels
- `[9]` cpi_length — samples per channel per frame
- `[15]` sample_bit_depth — 32 for CF32

---

## 6. 2by1 Pipeline — shawshank.py

**File**: `2by1/shawshank.py`  
**Run**: `cd ~/krekanSDR && source .venv/bin/activate && python 2by1/shawshank.py`

### Parameters
```python
CENTER_FREQ   = 1.57542e9      # GPS L1, Hz
NATIVE_FS     = 2.4e6          # Heimdall native sample rate
TARGET_FS     = 2.048e6        # After decimation (GPS L1 C/A bandwidth)
_DEC_UP       = 64             # resample_poly up factor
_DEC_DOWN     = 75             # resample_poly down factor (2.4×64/75 = 2.048)
WAVELENGTH    = 3e8 / CENTER_FREQ   # ~0.19029 m
D_ANT         = WAVELENGTH / 2      # λ/2 antenna spacing
N_ARRAY       = 2              # 2 antennas
LOOK_AZ_DEG   = 0.0            # GPS look direction = boresight

HEIMDALL_HOST = "127.0.0.1"
HEIMDALL_PORT = 5000
UDP_HOST      = "127.0.0.1"
UDP_PORT      = 1234           # gnss-sdr receives here

JNR_THRESHOLD_DB    = 12.0     # Jammer detection threshold (peak-to-median SNR)
DETECT_HOLD_FRAMES  = 3        # Frames above threshold before declaring jammer
RELEASE_HOLD_FRAMES = 5        # Frames below threshold before clearing jammer

CAL_FILE = "2by1/cal_2by1.txt"  # Phase calibration file
```

### Data flow
```
Heimdall TCP :5000
  → _reader() thread
  → np.frombuffer(payload, complex64).reshape(n_ch, n_samp)
  → _decimate() [2.4 MSPS → 2.048 MSPS via resample_poly with 129-tap FIR]
  → shared["rx_buffer"]  (2, N) complex128
  → NullingEngine thread
      → _covariance(rxs)          # (2,2) spatial covariance matrix
      → power_spectrum(composite) # JNR gate
      → [jammer detected + AJ ON]
          → music_spectrum(R)     # MUSIC DOA
          → mvdr_weights(R)       # MVDR null weights
          → y = W^H @ rxs         # Apply beamformer
          → _UdpWriter → UDP :1234 → gnss-sdr
      → [passthrough]
          → composite = (ch0 + ch1)
          → _UdpWriter → UDP :1234 → gnss-sdr
```

### Steering vector (CRITICAL — sign convention)
```python
def _steering(theta_deg):
    phase = -2 * np.pi * D_ANT * np.sin(np.deg2rad(theta_deg)) / WAVELENGTH
    cal   = np.deg2rad(shared["phase_offset"])
    return np.array([[1.0], [np.exp(1j * (phase + cal))]], dtype=np.complex128)
    # NOTE: phase + cal  (NOT phase - cal)
    # cal is the measured ch1 phase relative to ch0 at boresight
    # The steering vector must match what the array actually sees
```

**Why `+ cal`**: The calibration tool measures `phi_cal = angle(F1 * conj(F0))` at boresight, which IS the hardware phase offset of ch1 relative to ch0. The steering vector element for ch1 must equal `exp(j*(geometric_phase + phi_hw))` so MUSIC finds the peak at the true angle. Using `- cal` was a bug that shifted DOA by ~-33° for this array.

### MUSIC algorithm
```python
def music_spectrum(R):
    _, eigvecs = np.linalg.eigh(R)    # ascending eigenvalues
    En = eigvecs[:, :1]               # noise subspace: smallest eigenvector (2×2 → 1 noise vec)
    tbl = _get_steering_table()       # (181, 2) precomputed steering vectors, -90° to +90°
    proj = tbl @ En.conj()            # (181, 1)
    denom = np.abs(proj[:, 0]) ** 2
    P = 1.0 / (denom + 1e-12)
    P_db = 10 * np.log10(P / P.max())
    return P_db   # (181,) dB, 0 dB at peak
```

### MVDR beamformer
```python
def mvdr_weights(R):
    a     = _steering(LOOK_AZ_DEG)       # steering vector to GPS (boresight)
    delta = 1e-3 * np.trace(R).real / N_ARRAY   # diagonal loading
    R_dl  = R + delta * np.eye(N_ARRAY)
    R_inv = np.linalg.inv(R_dl)
    W     = R_inv @ a
    denom = float(abs((a.conj().T @ R_inv @ a).item()))
    return W / (denom + 1e-12)
    # Minimises total output power while constraining distortionless response at boresight
```

### JNR gate (hysteresis)
```python
# JNR = peak_spectrum_dB - median_spectrum_dB
if jnr > JNR_THRESHOLD_DB:   # currently 12.0 dB
    detect_count += 1
    release_count = 0
    if detect_count >= DETECT_HOLD_FRAMES:   # 3 frames
        self._engaged = True
else:
    release_count += 1
    detect_count = 0
    if release_count >= RELEASE_HOLD_FRAMES:  # 5 frames
        self._engaged = False
```

### UDP writer (_UdpWriter)
- Sends complex64 IQ to `127.0.0.1:1234` for gnss-sdr
- Rate-limited to 2.048 MSPS — paced by `deadline` clock
- **Critical**: deadline initialised to `None`, set on first packet (not at thread spawn)
- Chunk size: 8192 samples = 64 kB UDP packets, ~250 pkt/s
- Queue: 600 packets max (≈2.4 s buffer)

### GUI windows
1. **Main window** (`MainApp`) — connection status, phase cal display, GPS panel, AJ toggle, UDP toggle
2. **Realtime Monitor** (`RealtimeMonitorWindow`) — dark mode, jammer state banner, tiles (DOA, suppression, null depth, latency, noise floor), spectrum
3. **Real-Time Spectrum** (`SpectrumWindow`) — JNR dB, suppression dB, before/after nulling overlay
4. **DOA + Beamnulling** (`DoAWindow`) — MUSIC pseudospectrum, MVDR beam/null pattern, HPBW shading

### GPS display
- Reads from `gnss/nmea_monitor.py` via `_gps_state()` call in `_poll()` (1 Hz)
- Shows: status (LOCKED/ACQUIRING/NO DATA), lat, lon, alt, sats, C/N0
- Updates when gnss-sdr writes $GPGGA to `gnss/gnss_nmea.nmea`

---

## 7. DSP Methodology

### Sample rate chain
```
RTL-SDR ADC: 2.4 MSPS (complex)
  → Heimdall decimate.out: configured decimation (output 2.4 MSPS at GPS L1)
  → shawshank _decimate(): 2.4 → 2.048 MSPS (polyphase, 129-tap FIR, hamming window)
  → MUSIC/MVDR processing at 2.048 MSPS
  → UDP to gnss-sdr at 2.048 MSPS
```

The 2.048 MSPS target rate provides exactly 2 samples per GPS L1 C/A chip (chip rate = 1.023 Mchips/s), which is optimal for acquisition correlation.

### Covariance matrix
```python
def _covariance(rxs):   # rxs: (2, N) complex128
    X = rxs - rxs.mean(axis=1, keepdims=True)   # remove DC
    return (X @ X.conj().T) / X.shape[1]         # (2,2) spatial covariance
```

### Power spectrum (JNR measurement)
```python
def power_spectrum(sig):
    N = min(len(sig), 1024)
    win = np.hamming(N)
    sp = np.fft.fftshift(np.fft.fft(sig[:N] * win))
    smag = np.abs(sp) / (np.sum(win) / 2 + 1e-12)
    sdb = 20 * np.log10(smag + 1e-15)
    xf = np.fft.fftshift(np.fft.fftfreq(N, 1/TARGET_FS)) / 1e6 + CENTER_MHZ
    pk = int(np.argmax(sdb))
    return xf, sdb, pk, float(np.median(sdb))   # JNR = sdb[pk] - median
```

### MUSIC for 2-element array
With only 2 elements, the covariance matrix is 2×2. For 1 source (jammer), there is exactly 1 signal eigenvector and 1 noise eigenvector. MUSIC uses the smallest eigenvalue's eigenvector as the noise subspace. The MUSIC pseudospectrum has a peak at the jammer DOA.

### MVDR (Capon beamformer)
Minimises total output power subject to distortionless response at the GPS look direction (boresight, 0°). Automatically places a null in the direction of the dominant interference (jammer). Diagonal loading (`δ = 1e-3 × trace(R)/N`) regularises the matrix inversion.

---

## 8. Phase Calibration

### What it measures
The hardware phase offset of ch1 relative to ch0 caused by cable length differences, connector parasitics, etc. Must be measured and corrected so that MUSIC/MVDR uses accurate array manifold.

### Calibration tool
**File**: `2by1/calibrate_2by1.py`  
**Run**: `cd ~/krekanSDR && source .venv/bin/activate && python 2by1/calibrate_2by1.py`

**Procedure**:
1. Place a CW signal source (jammer, signal generator, or any narrowband emitter) **exactly 1 m from the array at boresight** — boresight = perpendicular to the line joining the two antennas
2. Turn source on
3. Watch live Δφ readout stabilise and SNR bar go green (>15 dB)
4. Press **C** to capture 30 frames (~6 seconds)
5. Press **S** to save

**How it measures**:
```python
F0 = np.fft.fft(ch0[:4096])
F1 = np.fft.fft(ch1[:4096])
peak = np.argmax(np.abs(F0))
phi = np.rad2deg(np.angle(F1[peak] * np.conj(F0[peak])))
# phi = phase of ch1 relative to ch0 at the signal's frequency
```

At boresight, geometric phase = 0, so phi is purely the hardware offset.

Uses **circular statistics** to average phases without wrap-around artifacts:
```python
r = np.deg2rad(angles)
mean = np.rad2deg(np.arctan2(np.mean(np.sin(r)), np.mean(np.cos(r))))
```

### Calibration result (2026-06-25)
- **Phase offset**: +46.32° (ch1 leads ch0 by 46.32°)
- std: 3.99° (well under 10° warning threshold)
- SNR: 36.1 dB
- **Cal file**: `/home/ghost/krekanSDR/2by1/cal_2by1.txt`

Format:
```
# KrakenSDR 2-antenna phase calibration
# ch1 phase offset relative to ch0, degrees
# timestamp: 2026-06-25T...   SNR: 36.1 dB   std: 3.99 deg   frames: 30
46.320000
```

### How shawshank loads it
```python
CAL_FILE = os.path.join(_HERE, "cal_2by1.txt")   # 2by1/cal_2by1.txt

def load_cal() -> float:
    with open(CAL_FILE) as f:
        for line in reversed(f.readlines()):
            line = line.strip()
            if line and not line.startswith("#"):
                return float(line)
    return 0.0

shared = {"phase_offset": load_cal(), ...}
```

### Sign convention in steering vector
```python
# CORRECT (as of 2026-06-25 fix):
np.exp(1j * (phase + cal))

# WRONG (caused ~-33° DOA error for boresight source):
np.exp(1j * (phase - cal))
```

The wrong sign was shifting the apparent DOA by approximately `arcsin(-2*phi_hw/pi) ≈ -33°` for phi_hw = +46.32°.

---

## 9. GPS Integration

### Architecture
```
shawshank.py _UdpWriter
  → UDP 127.0.0.1:1234  (complex64, 2.048 MSPS)
  → gnss-sdr Custom_UDP_Signal_Source (pcap on lo)
  → 8 × GPS_L1_CA_PCPS_Acquisition channels
  → GPS_L1_CA_DLL_PLL_Tracking
  → GPS_L1_CA_Telemetry_Decoder
  → Hybrid_Observables
  → RTKLIB_PVT (Single positioning mode)
  → gnss/gnss_nmea.nmea ($GPGGA, $GPGSV sentences)
  → gnss/nmea_monitor.py (daemon thread)
  → shawshank GPS panel
```

### gnss-sdr config (`gnss/antijam.conf`)
```ini
[GNSS-SDR]
GNSS-SDR.internal_fs_sps=2048000        ; must match shawshank TARGET_FS

SignalSource.implementation=Custom_UDP_Signal_Source
SignalSource.item_type=gr_complex
SignalSource.origin_address=127.0.0.1
SignalSource.capture_device=lo
SignalSource.port=1234
SignalSource.sample_type=cfloat
SignalSource.IQ_swap=false
SignalSource.RF_channels=1

Channels_1C.count=8                     ; track up to 8 GPS L1 C/A sats
Acquisition_1C.pfa=0.01
Acquisition_1C.doppler_max=5000
Acquisition_1C.doppler_step=250

Tracking_1C.pll_bw_hz=40.0
Tracking_1C.dll_bw_hz=4.0

PVT.implementation=RTKLIB_PVT
PVT.positioning_mode=Single
PVT.nmea_dump_filename=gnss/gnss_nmea.nmea   ; relative path — must run from ~/krekanSDR/
PVT.flag_nmea_dump_file=true
```

### Run gnss-sdr
```bash
# Fix NMEA file permissions (once):
touch ~/krekanSDR/gnss/gnss_nmea.nmea && chmod 666 ~/krekanSDR/gnss/gnss_nmea.nmea

# Run (needs sudo for pcap on loopback):
cd ~/krekanSDR && sudo gnss-sdr --config_file=gnss/antijam.conf
```

Or grant persistent capability (no sudo needed after):
```bash
sudo setcap cap_net_raw+eip $(which gnss-sdr)
cd ~/krekanSDR && gnss-sdr --config_file=gnss/antijam.conf
```

### Overflow ("ooooo...") — this is normal
gnss-sdr 0.0.20 pcap ring buffer = 10 MB. At 19.2 MB/s (2.048 MSPS cfloat), buffer is ~500 ms. During first 5–10 s all 8 acquisition channels run heavy FFT correlation simultaneously → temporary overflow. Once channels settle into tracking, overflow stops. In confirmed live test, 3 satellites (PRN 29, 3, 5) acquired within 6 s despite continuous overflow.

### GPS fix timeline
- First satellite track: 5–15 s
- 3D position fix (4+ sats): **60–90 s minimum**
- Requires **clear sky view** outdoors — GPS signal is ~20 dB below thermal noise floor, antenna must see satellites

### UDP toggle in shawshank
In the main window, click **"UDP → gnss-sdr :1234 (toggle)"**. Label must show **"UDP output: ON → :1234"** for IQ to flow to gnss-sdr. The engine always runs — this toggle only gates the UDP writes.

### NMEA monitor (`gnss/nmea_monitor.py`)
Daemon thread that tails `gnss/gnss_nmea.nmea` and parses $GPGGA (position) and $GPGSV (C/N0). Exposes state via `get_state()`:
```python
{
  "status": "LOCKED" | "ACQUIRING" | "NO DATA",
  "fix": bool,
  "lat": float | None,   # decimal degrees
  "lon": float | None,
  "alt_m": float | None,
  "n_sats": int,
  "cn0_avg": float,      # average C/N0 in dB-Hz
}
```

---

## 10. 4-Element URA Pipeline

Not currently in use for the demo but fully built.

### config.yaml (key fields)
```yaml
rf:
  center_freq_hz: 1575420000.0
  sample_rate_hz: 2400000.0
  gain_db: 35

array:
  n_elements: 4
  layout: "2x2_URA"
  spacing_m: 0.09515
  element_positions: [[0,0],[1,0],[0,1],[1,1]]

dsp:
  n_snapshots: 256
  n_signals: 1
  diag_load_factor: 10
  az_scan_start_deg: -180.0
  az_scan_stop_deg: 180.0
  az_scan_step_deg: 0.5
  interference_threshold_dbfs: -66.0
  music_threshold_db: 3.0

look_direction:
  azimuth_deg: 0.0
  elevation_deg: 90.0    # zenith (GPS overhead)
```

### Entry point
```bash
cd ~/krekanSDR && source .venv/bin/activate && python dashboard/app.py
```

---

## 11. Full Startup Sequence

### After every reboot
```bash
# Terminal 1 — usbfs fix + Heimdall
echo 0 | sudo tee /sys/module/usbcore/parameters/usbfs_memory_mb
cd ~/heimdall_daq_fw/Firmware && sudo ./daq_start_sm.sh
# Wait for "Have a coffee watch radar", verify: ss -tlnp | grep 5000

# Terminal 2 — shawshank (main app)
cd ~/krekanSDR && source .venv/bin/activate && python 2by1/shawshank.py
# In GUI: click "UDP → gnss-sdr :1234 (toggle)" → confirm "UDP output: ON → :1234"

# Terminal 3 — gnss-sdr
touch ~/krekanSDR/gnss/gnss_nmea.nmea && chmod 666 ~/krekanSDR/gnss/gnss_nmea.nmea
cd ~/krekanSDR && sudo gnss-sdr --config_file=gnss/antijam.conf
```

### Recalibration (when needed)
```bash
# Terminal 1 — Heimdall must be running first
# Terminal 2:
cd ~/krekanSDR && source .venv/bin/activate && python 2by1/calibrate_2by1.py
# Place signal source 1m at boresight → press C (capture 30 frames) → press S (save)
```

### Diagnostic — probe
```bash
cd ~/krekanSDR && source .venv/bin/activate
unset HEIMDALL_PORT   # important — env var may be set to wrong port 5555
python3 probe.py --channels 0 1
```

---

## 12. Known Bugs Fixed

### A. Heimdall TCP protocol — completely wrong (rewritten)
Original `probe.py` and `heimdall_source.py` invented a protocol (port 5555, sync word `0x11223344`, 28-byte header, int8 payload, no handshake) that has nothing to do with the actual Heimdall firmware. Both files completely rewritten to correct protocol after reading `iq_server.c`, `iq_header.h`, `eth_server.h` in `~/heimdall_daq_fw/Firmware/_daq_core/`.

### B. Dashboard/calibrate.py — wrong default port
Both had `Port = 5555`. Changed to `5000`.

### C. _UdpWriter deadline initialisation bug (pipeline/realtime.py)
`deadline = time.perf_counter()` was set at thread spawn time. If the queue was empty for seconds, deadline was stale and all packets burst at once on first use. Fixed: `deadline = None`, initialised lazily on first packet dequeued, reset to `None` after any idle gap > 1 s.

### D. KFR vec.hpp Clang 21 bug (~/kfr/include/kfr/simd/vec.hpp:391-396)
`set(csize_t<index>)` overload used `this->s[index]` but `vec<T,N>` has no `s` member. Fixed to use local union pattern identical to sibling `set(size_t index)` overload.

### E. Dashboard null depth color check inverted
`fg=ACCENT_G if nd < -30` was never True. Null depth is returned as positive dB. Fixed to `nd > 30`.

### F. shawshank beam_pattern — float() on complex
`float((W.conj().T @ _steering(t)).item())` fails — result is complex. Fixed by removing `float()`: `abs((W.conj().T @ _steering(t)).item())` — `abs()` of a complex gives a real float.

### G. Steering vector sign error — DOA shifted by -33°
`_steering` used `phase - cal` instead of `phase + cal`. With cal = +46.32°, this caused the MUSIC DOA peak to appear at ~-33° for a boresight source instead of 0°. Also caused MVDR to null the wrong direction. Fixed to `phase + cal`.

### H. gnss-sdr internal_fs_sps mismatch
Config had `2400000` but shawshank decimates to `2048000`. Fixed to `2048000`.

---

## 13. Known Gotchas

| Issue | Fix |
|---|---|
| `Failed to submit transfer 0` on Heimdall start | `echo 0 \| sudo tee /sys/module/usbcore/parameters/usbfs_memory_mb` then replug KrakenSDR |
| Heimdall `-4 (LIBUSB_ERROR_NO_DEVICE)` errors | Physically replug KrakenSDR USB, then restart |
| `HEIMDALL_PORT=5555` in environment | `unset HEIMDALL_PORT` before running probe/shawshank |
| RTL tool (rtl_test, kraken_test) left running | Kills with `usb_claim_interface error -6` — always kill test processes first |
| gnss-sdr `Error opening Ethernet device lo` | Needs CAP_NET_RAW — run with `sudo` or `setcap cap_net_raw+eip $(which gnss-sdr)` |
| gnss-sdr `NMEA file cannot be saved` | `touch gnss/gnss_nmea.nmea && chmod 666 gnss/gnss_nmea.nmea` |
| gnss-sdr must run from `~/krekanSDR/` | `PVT.nmea_dump_filename` is a relative path |
| `calibration/cal_shawshank.txt` | Unused legacy file — shawshank reads `2by1/cal_2by1.txt` |
| JNR threshold too low → false jammer detection | Currently 12.0 dB; measure baseline JNR with jammer off and set +2 dB above it |
| bgerror Tkinter on shawshank restart | Harmless — `after()` callback fires after window destroyed |

---

## 14. Checkpoints & Current Status

### Completed ✅
- [x] All 5 RTL-SDR dongles visible and correctly serialised (1000–1004)
- [x] KFR DSP library built, vec.hpp patched, installed (`/usr/local/lib/libkfr_capi.so`)
- [x] Heimdall DAQ all C binaries compiled and running
- [x] Heimdall config: GPS L1, 2.4 MSPS, eth mode, gain 36 dB
- [x] Probe confirmed: CH0 = -30.2 dBFS, CH1 = -31.7 dBFS, DC offset = 0.0
- [x] Heimdall TCP protocol reverse-engineered and correctly implemented
- [x] 2by1 pipeline (shawshank.py) built: Heimdall reader, polyphase decimation, JNR gate, MUSIC, MVDR, UDP writer, full Tkinter GUI
- [x] Phase calibration tool (calibrate_2by1.py) built and run
- [x] **Phase calibration completed**: +46.32°, std 3.99°, SNR 36.1 dB (2026-06-25)
- [x] gnss-sdr antijam.conf configured (Custom_UDP_Signal_Source, port 1234, 2048000 sps)
- [x] NMEA monitor built and integrated
- [x] GPS panel in shawshank GUI
- [x] Steering vector sign bug fixed (`phase + cal`)
- [x] beam_pattern float(complex) bug fixed
- [x] gnss-sdr sample rate corrected to 2048000
- [x] 3 GPS satellites acquired live (PRN 29, 3, 5) in earlier dashboard test

### Pending ❌
- [ ] Full GPS position fix confirmed (need 60–90 s outdoor run with antenna sky view)
- [ ] End-to-end anti-jam demo: GPS locked → jammer on → AJ engages → GPS recovers
- [ ] JNR threshold tuned precisely (measure baseline JNR with jammer off, set +2 dB)
- [ ] DOA accuracy verified at 0° after steering sign fix
- [ ] MVDR null depth measured vs jammer-on suppression
- [ ] gnss-sdr C/N0 comparison: baseline vs jammed vs anti-jammed
- [ ] Phase 1.6 coherence verification (delay_sync_flag and iq_sync_flag both = 1)
- [ ] 4-element URA pipeline end-to-end run

---

## 15. Output Expectations

### Normal operation (no jammer)
- STATUS: **MONITORING**
- JNR: varies ~5–12 dB (spectral peak-to-median of combined signal)
- SUPPRESSION: — (dashes)
- GPS: **ACQUIRING** → **LOCKED** after 60–90 s outdoors, lat/lon/alt populated

### Jammer detected, AJ OFF
- STATUS: **JAMMER DETECTED — AJ OFF** (orange)
- JNR: > 12 dB (typically 14–30+ dB for a real jammer)
- MUSIC DOA panel: peak visible at jammer angle
- GPS: may show NO DATA or lose fix

### Jammer detected, AJ ON (MVDR nulling)
- STATUS: **JAMMER NULLED** (green)
- SUPPRESSION: typically 15–25 dB for a 2-element array
- NULL DEPTH: typically -10 to -20 dB at jammer angle
- LATENCY: < 50 ms per frame
- GPS: should re-acquire after null engages (allow 60–90 s)
- MUSIC DOA: peak at jammer angle (unchanged — DOA is computed pre-null)
- MVDR beam pattern: deep null visible at jammer angle, maintained gain at 0°

### gnss-sdr terminal
- Normal: `o` characters during first 10 s (overflow, expected), then quiet
- Tracking: `Tracking of GPS L1 C/A signal started on channel X` messages
- Position: RTKLIB outputs position lines every 500 ms

### shawshank GPS panel (after fix)
```
LOCKED
LAT  +XX.XXXXXX°
LON  +XX.XXXXXX°
Alt  XXX m   Sats 6   C/N0 38 dB-Hz
```
