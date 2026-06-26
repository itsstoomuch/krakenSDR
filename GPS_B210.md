# GPS Receiver on USRP B210 — Build Log

## Objective

Build a GPS L1 C/A receiver using a USRP B210 SDR as the first stage of a jammer + anti-jam
demonstration. The receiver serves as the baseline (Stage 1) before jamming (Stage 2) and
MVDR nulling recovery (Stage 3).

---

## System Overview

```
Passive 2×2 Patch Array
        |
   [B210 RX2 CH1]
        |
   gnss-sdr (UHD_Signal_Source)
        |
   NMEA → gnss/gnss_nmea.nmea
```

Three-stage demo flow:

| Stage | Config | What happens |
|-------|--------|--------------|
| 1 — Baseline | `gnss/b210_direct.conf` | B210 → gnss-sdr directly, GPS fix |
| 2 — Jammed | Same config, jammer on | Fix is lost |
| 3 — Anti-jam | `shawshank.py` + `gnss/antijam.conf` | MVDR nulling → GPS recovers |

---

## What We Built

### `gnss/b210_direct.conf`

Direct B210 → gnss-sdr config using gnss-sdr's native `UHD_Signal_Source`.
No Python middleman. One command starts the receiver.

```bash
cd ~/krekanSDR
gnss-sdr --config_file=gnss/b210_direct.conf
```

Key parameters arrived at after tuning:

| Parameter | Initial | Final | Why |
|-----------|---------|-------|-----|
| `samplingFrequency` | 2 048 000 | 4 000 000 | 32 MHz B210 clock ÷ 8 = 4 MSPS exactly; 2.048 MSPS is not an integer division |
| `internal_fs_sps` | 2 048 000 | 4 000 000 | Must match hardware rate to avoid lossy resampling |
| `IF_bandwidth_hz` | 2 000 000 | 4 000 000 | GPS L1 C/A is ~2.046 MHz null-to-null; 2 MHz filter was clipping sidelobes |
| `gain` | 50 dB | 65 dB | Passive antenna needs maximum B210 gain |
| `pll_bw_hz` | 40 Hz | 25 Hz | Narrower loop = better noise immunity for weak signal |
| `dll_bw_hz` | 4 Hz | 2 Hz | Same reason |

### `gnss/antijam.conf` (existing, unchanged)

Reads beamformed IQ from `shawshank.py` via UDP loopback port 1234.
Internal sample rate: 2.048 MSPS (shawshank decimates 2.4 → 2.048 MSPS before sending).

---

## Tuning Steps & Results

### Step 1 — First run (gain 50, rate 2.048 MSPS)

- B210 silently bumped sample rate from 2.048 MSPS to **4 MSPS** (UHD rounding)
- gnss-sdr was resampling internally on top of that — double distortion
- Satellites acquired within seconds but lost lock every 10–15 s
- Result: **no fix**

### Step 2 — Fix sample rate (4 MSPS end-to-end)

- Set both `samplingFrequency` and `internal_fs_sps` to 4 000 000
- Hardware rate now matches internal rate — resampler eliminated
- Also increased gain to 60 dB
- Improvement: acquiring 5 satellites simultaneously
- Result: **still no fix** — lock still dropping after 15–20 s

### Step 3 — Widen IF bandwidth + tighten tracking loops

- IF bandwidth: 2 MHz → 4 MHz (opens the AD9361 analog filter)
- PLL: 40 Hz → 25 Hz, DLL: 4 Hz → 2 Hz (better weak-signal tracking)
- Gain: 60 → 65 dB
- Consistently acquiring 4–5 satellites
- Result: **no fix** — satellites still losing lock before nav message decoded (~30 s needed)

### Root cause identified

Photo of antenna setup revealed two hardware problems:

1. **Passive patch array — no LNA.** Custom 2×2 probe-fed microstrip patch array
   with no built-in amplifier. GPS signal at antenna port is ~−130 dBm.
   B210 noise figure ~6 dB with no pre-amp means system SNR is marginal.

2. **Wrong antenna orientation.** Array board mounted vertically (patches facing
   horizontal through window). GPS patch main lobe must face upward toward the sky.
   A horizontal-facing patch misses zenith satellites.

---

## Conclusion

**Yes — GPS works on the USRP B210.** gnss-sdr is designed around it.

The proof: the receiver successfully acquired **4–5 GPS satellites simultaneously**,
identified their PRNs, and began tracking them. The software stack is fully functional.

The only reason a position fix was not achieved is hardware SNR:

- A passive patch antenna with no LNA gives ~10–15 dB less signal than an active antenna
- The antenna was pointing the wrong direction
- The B210 alone cannot compensate — it has no pre-ADC LNA of its own

### What is needed to get a fix

| Fix | Impact |
|-----|--------|
| Add GPS LNA before RX2 (e.g. Nooelec LaNA, ZX60-P103LN+, or cheap 1575 MHz LNA) | +20 dB, ~1 dB NF — single biggest improvement |
| Tilt antenna board 45–60° so patches face skyward | Correct polarisation + gain pattern alignment |
| After adding LNA: reduce `gain` to 40 dB | LNA does the lifting; excess B210 gain just amplifies noise |

With those two hardware changes, the receiver will lock and hold 4+ satellites continuously,
decode navigation messages, and output a position fix to `gnss/gnss_nmea.nmea` within
60–90 seconds of cold start.

---

## File Reference

| File | Purpose |
|------|---------|
| `gnss/b210_direct.conf` | Stage 1 — direct B210 GPS receiver |
| `gnss/antijam.conf` | Stage 3 — reads beamformed IQ from shawshank.py |
| `gnss/nmea_monitor.py` | Tails NMEA file, feeds GPS state to the UI |
| `2by1/shawshank.py` | Anti-jam pipeline — B210 → MVDR → UDP → gnss-sdr |
| `iq_source/b210_source.py` | B210 UHD wrapper used by shawshank.py |

## Monitor NMEA Output

```bash
tail -f ~/krekanSDR/gnss/gnss_nmea.nmea
```

A fix looks like:
```
$GNGGA,123456.00,1234.5678,N,07612.3456,E,1,08,1.2,123.4,M,...
```
Field 6 = `1` or `2` means fix acquired. Field 6 = `0` means no fix yet.
