"""
=============================================================================
GNSS-RO BATCH RETRIEVAL PIPELINE  —  VS Code / local Python (Each satellite separately)
=============================================================================

USAGE:
  1. Set the 4 folder paths in SECTION 0 below.
  2. Run:  python gnss_ro_batch.py
  3. One 5-panel PNG per occultation event is saved in OUTPUT_DIR.

FILENAME FORMAT:
  gnss_ro_G01_001.png   ← first G01 occultation of the day
  gnss_ro_G01_002.png   ← second G01 occultation (different time/location)
  gnss_ro_G08_001.png
  ...

WHAT EACH EVENT IS:
  Each GPS satellite (G01-G32) is occulted MULTIPLE times per day as the LEO
  satellite orbits.  Each event is a separate atmospheric sounding at a
  different geographic location and UTC time.  G01 appearing 100+ times in
  the scan output is completely normal — it means 100+ soundings.

FOLDER LAYOUT EXPECTED:
  podTc2_dir/  — podTc2_*.nc  (multiple files per PRN, one per occultation)
  conPhs_dir/  — conPhs_*.nc  (multiple files per PRN)
  leoOrb_dir/  — one SP3 file  (covers the full LEO orbital day)
  atmPrf_dir/  — atmPrf_*.nc  (multiple files per PRN, CDAAC ground truth)

PROCESSING PER EVENT:
  Step 1  : podTc2      → LEO + GPS positions, TEC at 1 Hz
  Step 2  : leoOrb SP3  → LEO velocity at 60 s, cubic-spline to 1 Hz
                          (fallback: finite-diff of podTc2 if SP3 out of range)
  Step 3  : conPhs      → ionosphere-free excess phase at 100 Hz
  Step 4  : TEC         → computed IF excess phase (Panel 1 only)
  Step 5  : Bending angle → d(phi_IF)/dt / V_perp
  Step 6  : atmPrf      → CDAAC ground-truth N, P, T, bending angle
  Step 7  : Abel inversion → refractivity N  (uses GT bending angle)
  Step 8  : Hydrostatic → pressure P, temperature T
  Step 9  : Validation  → RMS & bias vs GT over 8-30 km UTLS
  Step 10 : 5-panel PNG → gnss_ro_<PRN>_<NNN>.png
=============================================================================
"""

import os
import re
import sys
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from datetime import datetime, timezone
from scipy.io import netcdf_file
from scipy.interpolate import CubicSpline, interp1d
from scipy.signal import savgol_filter
from scipy.integrate import cumulative_trapezoid

import matplotlib
matplotlib.use('Agg')          # headless — no display window needed
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


# =============================================================================
# SECTION 0 — CONFIGURE PATHS  (edit these 5 lines)
# =============================================================================

podTc2_dir = r"C:\Users\Admin\Downloads\Testing_folders\podTc2_nrt_2022_185"
conPhs_dir = r"C:\Users\Admin\Downloads\Testing_folders\conPhs_nrt_2022_185"
leoOrb_dir = r"C:\Users\Admin\Downloads\Testing_folders\leoOrb_nrt_2022_185-20260311T100358Z-1-001\leoOrb_nrt_2022_185"
atmPrf_dir = r"C:\Users\Admin\Downloads\Testing_folders\atmPrf_nrt_2022_185"

OUTPUT_DIR = r"C:\Users\Admin\Downloads\Testing_folders\Results"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# =============================================================================
# SECTION A — PHYSICAL CONSTANTS
# =============================================================================

C         = 299_792_458.0
F1        = 1_575.42e6
F2        = 1_227.60e6
LAM1      = C / F1                           # 0.19029 m
LAM2      = C / F2                           # 0.24421 m
GAMMA     = (F2 / F1) ** 2                   # 0.60719  ionosphere-free weight
GPS2UNIX  = 315_964_800                      # GPS epoch -> Unix seconds
LEAP      = 18                               # GPS - UTC leap seconds (2022)
RE        = 6_371_000.0                      # Earth mean radius [m]
K1        = 77.6                             # Smith-Weintraub [K/hPa]
G0        = 9.80665                          # surface gravity [m/s^2]
H_SCALE   = 7_000.0                          # Abel tail scale height [m]
R_GAS     = 8.3144621
M_DRY     = 0.02897
RHO_COEFF = M_DRY / ((K1 / 100.0) * R_GAS)  # density from N [kg/m^3/N-unit]
UTLS_MIN  = 8.0
UTLS_MAX  = 30.0
VAL_GRID  = np.arange(UTLS_MIN, UTLS_MAX + 0.5, 0.5)


# =============================================================================
# SECTION B — HELPERS: PRN extraction + time-window readers
# =============================================================================

def extract_prn(fname):
    """Return e.g. 'G08' from a CDAAC filename, or None."""
    m = re.search(r'G\d{2}', fname)
    return m.group() if m else None


def read_time_podtc2(path):
    """UTC unix (min, max) from a podTc2 NetCDF file."""
    try:
        nc     = netcdf_file(path, 'r', mmap=False)
        offset = float(nc.variables['time'].add_offset)
        t      = nc.variables['time'].data.copy().astype(float) + offset + GPS2UNIX - LEAP
        nc.close()
        return float(t.min()), float(t.max())
    except:
        return None, None


def read_time_conphs(path):
    """UTC unix (min, max) from a conPhs NetCDF file."""
    try:
        nc = netcdf_file(path, 'r', mmap=False)
        t0 = float(nc.variables['startTime'].data[0])
        t  = (t0 + nc.variables['time'].data.copy().astype(float)) + GPS2UNIX - LEAP
        nc.close()
        return float(t.min()), float(t.max())
    except:
        return None, None


def read_time_atmprf(path):
    """UTC unix (min, max) from an atmPrf NetCDF file."""
    try:
        nc = netcdf_file(path, 'r', mmap=False)
        t0 = float(nc.start_time) + GPS2UNIX - LEAP
        t1 = float(nc.stop_time)  + GPS2UNIX - LEAP
        nc.close()
        return t0, t1
    except:
        return None, None


def read_time_sp3(path):
    """UTC unix (min, max) parsed from a leoOrb SP3 file."""
    times = []
    try:
        with open(path) as f:
            for ln in f:
                if ln.startswith('*'):
                    p  = ln.split()
                    dt = datetime(int(p[1]), int(p[2]), int(p[3]),
                                  int(p[4]), int(p[5]), int(float(p[6])),
                                  tzinfo=timezone.utc)
                    times.append(dt.timestamp() - LEAP)
        if times:
            return min(times), max(times)
    except:
        pass
    return None, None


# =============================================================================
# SECTION C — SCAN FOLDERS  →  build `events` list
# =============================================================================

def scan_folders():
    """
    Returns a list of matched occultation events.

    Each event dict contains:
      prn      : e.g. 'G01'
      t_start  : UTC unix  (common window start)
      t_end    : UTC unix  (common window end)
      event_idx: per-PRN counter (set in main, used in filename)
      podTc2   : path to the podTc2 file for this sounding
      conPhs   : path to the best-matching conPhs file
      atmPrf   : path to the best-matching atmPrf file
      leoOrb   : path to the SP3 file (shared by all events)

    Matching logic:
      - For each podTc2 file (one per occultation), find the conPhs and
        atmPrf file that overlaps it most (maximum overlap in seconds).
      - Common window = intersection of the matched trio.
      - leoOrb SP3 is NOT part of the intersection — it covers the full
        LEO orbital day and is passed unchanged to every event.
    """

    # Collect ALL files per (data-type, PRN)
    # bins[label][prn] = [ {'path', 't0', 't1'}, ... ]
    bins = {'podTc2': {}, 'conPhs': {}, 'atmPrf': {}}

    for folder, label, reader in [
        (podTc2_dir, 'podTc2', read_time_podtc2),
        (conPhs_dir, 'conPhs', read_time_conphs),
        (atmPrf_dir, 'atmPrf', read_time_atmprf),
    ]:
        if not os.path.isdir(folder):
            print(f"  X  Folder not found: {folder}")
            continue
        for fname in sorted(os.listdir(folder)):
            path = os.path.join(folder, fname)
            if not os.path.isfile(path):
                continue
            prn = extract_prn(fname)
            if prn is None:
                continue
            t0, t1 = reader(path)
            if t0 is None:
                continue
            bins[label].setdefault(prn, []).append(
                {'path': path, 't0': t0, 't1': t1}
            )

        total = sum(len(v) for v in bins[label].values())
        print(f"  {label:8s}: {total:4d} files  |  "
              f"{len(bins[label])} PRNs: {sorted(bins[label].keys())}")

    # Find leoOrb SP3 file (shared velocity source — not time-filtered)
    sp3_path = None
    sp3_t0 = sp3_t1 = None
    if os.path.isdir(leoOrb_dir):
        for fname in sorted(os.listdir(leoOrb_dir)):
            fpath = os.path.join(leoOrb_dir, fname)
            if not os.path.isfile(fpath):
                continue
            t0_try, t1_try = read_time_sp3(fpath)
            if t0_try is not None:
                sp3_path = fpath
                sp3_t0, sp3_t1 = t0_try, t1_try
                print(f"  leoOrb  : {fname}")
                print(f"            SP3 UTC "
                      f"{datetime.fromtimestamp(sp3_t0, tz=timezone.utc).strftime('%H:%M:%S')}"
                      f" -> "
                      f"{datetime.fromtimestamp(sp3_t1, tz=timezone.utc).strftime('%H:%M:%S')}"
                      f"  (velocity source, not used for time intersection)")
                break

    if sp3_path is None:
        print("  X  No readable SP3 file found in leoOrb_dir")
        return []

    # Find PRNs present in all three data-type folders
    common_prns = (set(bins['podTc2'])
                   & set(bins['conPhs'])
                   & set(bins['atmPrf']))
    #print(f"\n  PRNs common to all 3 folders: {sorted(common_prns)}\n")

    events = []

    for prn in sorted(common_prns):
        for pod in bins['podTc2'][prn]:

            # Best-matching conPhs = maximum time overlap with this podTc2
            best_con, best_ov_con = None, 0
            for con in bins['conPhs'][prn]:
                ov = min(pod['t1'], con['t1']) - max(pod['t0'], con['t0'])
                if ov > best_ov_con:
                    best_ov_con = ov
                    best_con    = con

            # Best-matching atmPrf = maximum time overlap with this podTc2
            best_prf, best_ov_prf = None, 0
            for prf in bins['atmPrf'][prn]:
                ov = min(pod['t1'], prf['t1']) - max(pod['t0'], prf['t0'])
                if ov > best_ov_prf:
                    best_ov_prf = ov
                    best_prf    = prf

            if best_con is None or best_prf is None:
                continue

            # Common window = intersection of the matched trio
            t_start = max(pod['t0'], best_con['t0'], best_prf['t0'])
            t_end   = min(pod['t1'], best_con['t1'], best_prf['t1'])

            if t_end - t_start < 10:   # need at least 10 s of overlap
                continue

            t0s = datetime.fromtimestamp(t_start, tz=timezone.utc).strftime('%H:%M:%S')
            t1s = datetime.fromtimestamp(t_end,   tz=timezone.utc).strftime('%H:%M:%S')

            # Print matched event + all 3 filenames so user can trace them
            print(f"  ok {prn}  {t0s} -> {t1s}  ({t_end - t_start:.0f} s)")
            print(f"       pod: {os.path.basename(pod['path'])}")
            print(f"       con: {os.path.basename(best_con['path'])}")
            print(f"       prf: {os.path.basename(best_prf['path'])}")

            events.append({
                'prn'    : prn,
                't_start': t_start,
                't_end'  : t_end,
                'podTc2' : pod['path'],
                'conPhs' : best_con['path'],
                'atmPrf' : best_prf['path'],
                'leoOrb' : sp3_path,
                'sp3_t0' : sp3_t0,
                'sp3_t1' : sp3_t1,
            })

    print(f"\n  {len(events)} occultation event(s) matched and ready.\n")
    return events


# =============================================================================
# SECTION D — PROCESS ONE OCCULTATION EVENT
# =============================================================================

def process_one(ev):

    prn     = ev['prn']
    t_start = ev['t_start']
    t_end   = ev['t_end']
    idx     = ev.get('event_idx', 1)    # per-PRN counter set in main

    t0s = datetime.fromtimestamp(t_start, tz=timezone.utc).strftime('%H:%M:%S')
    t1s = datetime.fromtimestamp(t_end,   tz=timezone.utc).strftime('%H:%M:%S')

    print(f"\n{'='*65}")
    print(f"  {prn} #{idx:03d}  |  {t0s} -> {t1s} UTC")
    print(f"  pod: {os.path.basename(ev['podTc2'])}")
    print(f"  con: {os.path.basename(ev['conPhs'])}")
    print(f"  prf: {os.path.basename(ev['atmPrf'])}")
    print(f"{'='*65}")

    # ------------------------------------------------------------------
    # STEP 1 : podTc2  ->  positions, TEC, occH at 1 Hz
    # ------------------------------------------------------------------
    print("  [1] podTc2 ...")
    try:
        nc   = netcdf_file(ev['podTc2'], 'r', mmap=False)
        off  = float(nc.variables['time'].add_offset)
        ut   = nc.variables['time'].data.copy().astype(float) + off + GPS2UNIX - LEAP
        rx   = nc.variables['x_LEO'].data.copy() * 1e3
        ry   = nc.variables['y_LEO'].data.copy() * 1e3
        rz   = nc.variables['z_LEO'].data.copy() * 1e3
        gx   = nc.variables['x_GPS'].data.copy() * 1e3
        gy   = nc.variables['y_GPS'].data.copy() * 1e3
        gz   = nc.variables['z_GPS'].data.copy() * 1e3
        TEC  = nc.variables['TEC'].data.copy().astype(float)
        occH = nc.variables['occheight'].data.copy().astype(float)
        nc.close()
    except Exception as e:
        print(f"  X  podTc2 load failed: {e}"); return None

    # Slice to common window
    wm = (ut >= t_start) & (ut <= t_end)
    if wm.sum() < 5:
        print(f"  X  Only {wm.sum()} epochs in window — skipping"); return None
    ut   = ut[wm]; rx=rx[wm]; ry=ry[wm]; rz=rz[wm]
    gx   = gx[wm]; gy=gy[wm]; gz=gz[wm]
    TEC  = TEC[wm]; occH=occH[wm]

    # Guard fill values in occH
    occH[occH < -990] = np.nan
    if np.isfinite(occH).sum() < 5:
        print("  X  All occH values are fill (-999) — skipping"); return None
    print(f"     {len(ut)} epochs @ 1 Hz  |  "
          f"occH {np.nanmin(occH):.1f}-{np.nanmax(occH):.1f} km")

    # ------------------------------------------------------------------
    # STEP 2 : leoOrb SP3  ->  LEO velocity at 1 Hz
    # ------------------------------------------------------------------
    print("  [2] leoOrb SP3 ...")
    sp3_t, sp3_vx, sp3_vy, sp3_vz = [], [], [], []
    velocity_source = "unknown"
    try:
        cur = None
        with open(ev['leoOrb']) as f:
            for ln in f:
                if ln.startswith('*'):
                    p   = ln.split()
                    cur = datetime(int(p[1]), int(p[2]), int(p[3]),
                                   int(p[4]), int(p[5]), int(float(p[6])),
                                   tzinfo=timezone.utc).timestamp() - LEAP
                elif ln.startswith('V') and cur is not None:
                    p = ln.split()
                    sp3_t.append(cur)
                    sp3_vx.append(float(p[1]) * 0.1)   # dm/s -> m/s
                    sp3_vy.append(float(p[2]) * 0.1)
                    sp3_vz.append(float(p[3]) * 0.1)

        sp3_t  = np.array(sp3_t)
        sp3_vx = np.array(sp3_vx)
        sp3_vy = np.array(sp3_vy)
        sp3_vz = np.array(sp3_vz)

        # Guard: CubicSpline must NOT extrapolate — produces ~1000 km/s garbage
        margin = 120   # allow 2-min margin at SP3 edges
        if (ut[0]  < sp3_t[0]  - margin or
                ut[-1] > sp3_t[-1] + margin):
            raise ValueError(
                f"event {t0s}-{t1s} outside SP3 range "
                f"{datetime.fromtimestamp(sp3_t[0],  tz=timezone.utc).strftime('%H:%M:%S')}"
                f"-"
                f"{datetime.fromtimestamp(sp3_t[-1], tz=timezone.utc).strftime('%H:%M:%S')}"
            )

        vx = CubicSpline(sp3_t, sp3_vx)(ut)
        vy = CubicSpline(sp3_t, sp3_vy)(ut)
        vz = CubicSpline(sp3_t, sp3_vz)(ut)
        velocity_source = f"SP3 cubic spline ({len(sp3_t)} epochs)"

    except ValueError as ve:
        # SP3 does not cover this event — fall back to finite-diff on podTc2 positions
        print(f"     SP3 out of range: {ve}")
        print(f"     -> Falling back to finite-diff velocity from podTc2 positions")
        vx = np.gradient(rx, ut)
        vy = np.gradient(ry, ut)
        vz = np.gradient(rz, ut)
        velocity_source = "finite-diff from podTc2 positions"

    except Exception as e:
        print(f"  X  leoOrb failed: {e}"); return None

    spd = np.sqrt(vx**2 + vy**2 + vz**2)
    if spd.mean() > 15e3:
        print(f"  X  Unrealistic LEO speed {spd.mean()/1e3:.1f} km/s — skipping")
        return None
    print(f"     {velocity_source}  |  LEO speed {spd.mean()/1e3:.3f} km/s")

    # ------------------------------------------------------------------
    # STEP 3 : conPhs  ->  ionosphere-free excess phase at 100 Hz
    # ------------------------------------------------------------------
    print("  [3] conPhs ...")
    try:
        nc   = netcdf_file(ev['conPhs'], 'r', mmap=False)
        t0c  = float(nc.variables['startTime'].data[0])
        utc  = (t0c + nc.variables['time'].data.copy().astype(float)) + GPS2UNIX - LEAP
        ohc  = nc.variables['occheight'].data.copy().astype(float)
        exL1 = nc.variables['exL1'].data.copy().astype(float)
        exL2 = nc.variables['exL2'].data.copy().astype(float)
        nc.close()
        ohc [ohc  < -990] = np.nan
        exL1[exL1 < -990] = np.nan
        exL2[exL2 < -990] = np.nan
    except Exception as e:
        print(f"  X  conPhs load failed: {e}"); return None

    # Ionosphere-free combination
    phi_if_raw = ((exL1/LAM1 - GAMMA*exL2/LAM2) / (1.0 - GAMMA)) * LAM1

    # Vacuum detrend: remove linear drift measured above 60 km
    vac = np.isfinite(ohc) & (ohc > 60)
    if vac.sum() > 100:
        poly = np.polyfit(utc[vac], phi_if_raw[vac], 1)
        phi_if_raw -= np.polyval(poly, utc)

    phi_smooth = savgol_filter(phi_if_raw, window_length=51, polyorder=3)

    # Atmosphere window at 100 Hz
    atm_100hz = np.isfinite(ohc) & (ohc >= 0) & (ohc <= 80)
    if atm_100hz.sum() < 20:
        print(f"  X  Too few conPhs atm samples ({atm_100hz.sum()}) — skipping")
        return None

    # Interpolate smoothed 100 Hz phase onto 1 Hz podTc2 grid
    phi_1hz = interp1d(utc, phi_smooth, kind='cubic',
                       bounds_error=False, fill_value=np.nan)(ut)
    print(f"     {atm_100hz.sum()} atm samples @ 100 Hz  |  "
          f"occH {ohc[atm_100hz].min():.1f}-{ohc[atm_100hz].max():.1f} km")

    # ------------------------------------------------------------------
    # STEP 4 : TEC  ->  computed IF excess phase  (Panel 1 only)
    # ------------------------------------------------------------------
    STEC    = TEC * 1e16
    dL1     = (40.3 / F1**2) * STEC
    dL2     = (40.3 / F2**2) * STEC
    phi_tec = ((dL1/LAM1 - GAMMA*dL2/LAM2) / (1.0 - GAMMA)) * LAM1

    above60 = occH > 60
    if above60.sum() > 10:
        poly_tec = np.polyfit(ut[above60], phi_tec[above60], 1)
        phi_tec -= np.polyval(poly_tec, ut)

    # ------------------------------------------------------------------
    # STEP 5 : Bending angle  ->  d(phi_IF)/dt / V_perp
    # ------------------------------------------------------------------
    print("  [5] Bending angle ...")

    dx = gx-rx; dy = gy-ry; dz = gz-rz
    dist = np.sqrt(dx**2+dy**2+dz**2)
    kx = dx/dist; ky = dy/dist; kz = dz/dist   # LOS unit vector

    gvx = np.gradient(gx, ut)   # GPS velocity from finite-diff
    gvy = np.gradient(gy, ut)
    gvz = np.gradient(gz, ut)

    def perp_speed(ax, ay, az):
        """Speed component perpendicular to the LOS direction."""
        dot = ax*kx + ay*ky + az*kz
        px = ax - dot*kx; py = ay - dot*ky; pz = az - dot*kz
        return np.sqrt(px**2+py**2+pz**2)

    VP = perp_speed(vx, vy, vz) + perp_speed(gvx, gvy, gvz)

    # Impact parameter  a = |r_LEO x k|
    cpx = ry*kz - rz*ky
    cpy = rz*kx - rx*kz
    cpz = rx*ky - ry*kx
    imp   = np.sqrt(cpx**2+cpy**2+cpz**2)
    imp_h = imp/1e3 - RE/1e3           # height above MSL [km]

    dphi     = np.gradient(phi_1hz, ut)
    BA       = dphi / np.where(VP < 1., np.nan, VP)
    valid_ba = (np.isfinite(BA) & np.isfinite(imp_h) &
                (imp_h >= 2) & (imp_h <= 60) & (np.abs(BA) < 0.1))

    # Integrated excess phase from BA (Panel 1)
    da_dt  = np.gradient(imp, ut)
    dphi_c = BA * da_dt
    phi_c  = np.zeros_like(ut)
    phi_c[1:] = cumulative_trapezoid(dphi_c, ut)
    phi_c = -phi_c

    if valid_ba.sum() < 3:
        print(f"  X  Only {valid_ba.sum()} valid BA epochs — skipping"); return None
    print(f"     {valid_ba.sum()} valid BA epochs  |  "
          f"imp_h {imp_h[valid_ba].min():.1f}-{imp_h[valid_ba].max():.1f} km  |  "
          f"BA {BA[valid_ba].min()*1e3:.3f}-{BA[valid_ba].max()*1e3:.3f} mrad")

    # ------------------------------------------------------------------
    # STEP 6 : atmPrf  ->  CDAAC ground truth N, P, T, bending angle
    # ------------------------------------------------------------------
    print("  [6] atmPrf ...")
    try:
        nc    = netcdf_file(ev['atmPrf'], 'r', mmap=False)
        gt_h  = nc.variables['MSL_alt'].data.copy().astype(float)
        gt_N  = nc.variables['Ref'].data.copy().astype(float)
        gt_P  = nc.variables['Pres'].data.copy().astype(float)
        gt_T  = nc.variables['Temp'].data.copy().astype(float)
        gt_BA = nc.variables['Bend_ang'].data.copy().astype(float)
        gt_ih = nc.variables['Impact_height'].data.copy().astype(float)
        nc.close()
        for arr in [gt_h, gt_N, gt_P, gt_T, gt_BA, gt_ih]:
            arr[arr < -990] = np.nan
    except Exception as e:
        print(f"  X  atmPrf load failed: {e}"); return None

    gt_ba_ok = (np.isfinite(gt_BA) & (gt_BA > 1e-6) &
                np.isfinite(gt_ih) & (gt_ih >= 1))
    if gt_ba_ok.sum() < 5:
        print(f"  X  Too few GT bending angle levels ({gt_ba_ok.sum()}) — skipping")
        return None
    print(f"     {gt_ba_ok.sum()} valid GT bending angle levels")

    # ------------------------------------------------------------------
    # STEP 7 : Abel inversion  (GT bending angle -> refractivity N)
    # ------------------------------------------------------------------
    print("  [7] Abel inversion ...")
    a_in  = (gt_ih[gt_ba_ok] + RE/1e3) * 1e3
    ba_in = gt_BA[gt_ba_ok]
    so    = np.argsort(a_in)
    a_s   = a_in[so]; ba_s = ba_in[so]

    N_abel = np.zeros(len(a_s))
    a_top  = a_s[-1]; ba_top = float(ba_s[-1])
    tail   = ba_top * np.sqrt(np.pi * H_SCALE / (2.0 * a_top))

    for i in range(len(a_s) - 1):
        denom       = np.sqrt(np.maximum(a_s**2 - a_s[i]**2, 1e-10))
        intgd       = ba_s / denom
        intgd[:i+1] = 0.0
        I        =           np.trapezoid(intgd[i:], a_s[i:])
        N_abel[i]   = (np.exp((I + tail) / np.pi) - 1.0) * 1e6

    h_abel  = a_s/1e3 - RE/1e3
    abel_ok = (N_abel > 0) & np.isfinite(h_abel)
    print(f"     N {N_abel[abel_ok].min():.3f}-{N_abel[abel_ok].max():.1f} N-units")

    # ------------------------------------------------------------------
    # STEP 8 : Hydrostatic integration  ->  P, T
    # ------------------------------------------------------------------
    print("  [8] Hydrostatic integration ...")
    use = (N_abel > 0.01) & np.isfinite(h_abel) & (h_abel >= 0) & (h_abel <= 60)
    hm  = h_abel[use] * 1e3
    Nu  = N_abel[use]

    if len(hm) < 3:
        print("  X  Too few levels for hydrostatic — skipping"); return None

    srt = np.argsort(hm)[::-1]   # sort top -> bottom
    hm  = hm[srt]; Nu = Nu[srt]
    g_  = G0 * (RE / (RE + hm))**2

    # Top boundary: borrow GT pressure at profile top
    pv    = np.isfinite(gt_h) & np.isfinite(gt_P)
    P_top = float(interp1d(gt_h[pv], gt_P[pv],
                           bounds_error=False, fill_value=np.nan)(hm[0]/1e3))
    if not np.isfinite(P_top):
        P_top = 1013.25 * np.exp(-hm[0] / 7400.0)   # standard atmosphere fallback

    P_out    = np.zeros_like(hm); P_out[0] = P_top
    for i in range(1, len(hm)):
        Nm = 0.5*(Nu[i-1]+Nu[i]); gm = 0.5*(g_[i-1]+g_[i])
        dz = hm[i-1] - hm[i]
        P_out[i] = P_out[i-1] + RHO_COEFF*Nm*gm*dz/100.0

    Ns   = np.where(Nu > 0.1, Nu, np.nan)
    T_K  = K1 * P_out / Ns
    T_C  = T_K - 273.15
    h_km = hm / 1e3
    print(f"     P {np.nanmin(P_out):.2f}-{np.nanmax(P_out):.1f} hPa  |  "
          f"T {np.nanmin(T_C):.1f}-{np.nanmax(T_C):.1f} degC")

    # ------------------------------------------------------------------
    # STEP 9 : Validation  (UTLS 8-30 km)
    # ------------------------------------------------------------------
    print("  [9] Validation ...")

    def igrid(h_src, v_src):
        ok = np.isfinite(h_src) & np.isfinite(v_src)
        if ok.sum() < 3:
            return np.full_like(VAL_GRID, np.nan)
        return interp1d(h_src[ok], v_src[ok],
                        bounds_error=False, fill_value=np.nan)(VAL_GRID)

    gtN_g = igrid(gt_h, gt_N);                 cN_g = igrid(h_abel[abel_ok], N_abel[abel_ok])
    gtP_g = igrid(gt_h, gt_P);                 cP_g = igrid(h_km, P_out)
    gtT_g = igrid(gt_h, gt_T);                 cT_g = igrid(h_km, T_C)

    def stat_frac(c, r):
        ok = np.isfinite(c) & np.isfinite(r) & (r != 0)
        if ok.sum() < 3: return np.nan, np.nan
        e = (c[ok]-r[ok])/r[ok]
        return float(np.sqrt(np.mean(e**2))*100), float(np.mean(e)*100)

    def stat_abs(c, r):
        ok = np.isfinite(c) & np.isfinite(r)
        if ok.sum() < 3: return np.nan, np.nan
        e = c[ok]-r[ok]
        return float(np.sqrt(np.mean(e**2))), float(np.mean(e))

    rms_N, bias_N = stat_frac(cN_g, gtN_g)
    rms_P, bias_P = stat_frac(cP_g, gtP_g)
    rms_T, bias_T = stat_abs (cT_g, gtT_g)

    def _fs(v, fmt): return f"{v:{fmt}}" if np.isfinite(v) else "N/A"
    print(f"     N  RMS={_fs(rms_N,'6.2f')}%   bias={_fs(bias_N,'+.2f')}%")
    print(f"     P  RMS={_fs(rms_P,'6.2f')}%   bias={_fs(bias_P,'+.2f')}%")
    print(f"     T  RMS={_fs(rms_T,'6.2f')} K  bias={_fs(bias_T,'+.2f')} K")

    # ------------------------------------------------------------------
    # STEP 10 : 5-panel figure
    # ------------------------------------------------------------------
    print("  [10] Plotting ...")

    CB   = '#1255a0'   # CDAAC blue
    CR   = '#c0392b'   # computed red
    YLIM = (0, 65)

    # UTC time labels for right margin (every 2 s along the occultation)
    atm_idx = np.where(atm_100hz)[0]
    t_atm   = utc[atm_idx]; oh_atm = ohc[atm_idx]
    so_t    = np.argsort(t_atm)
    t_atm_s = t_atm[so_t]; oh_atm_s = oh_atm[so_t]
    t2alt   = interp1d(t_atm_s, oh_atm_s, bounds_error=False, fill_value=np.nan)

    utc_labels = []
    for step in range(17):
        tt  = t_atm_s[0] + step * 2
        alt = float(t2alt(tt))
        if np.isfinite(alt) and 0 <= alt <= 65:
            utc_labels.append(
                (datetime.fromtimestamp(tt, tz=timezone.utc).strftime('%H:%M:%S'), alt)
            )

    def add_time_labels(ax):
        for lbl, alt in utc_labels:
            ax.annotate('', xy=(1.0, alt), xycoords=('axes fraction', 'data'),
                        xytext=(4, 0), textcoords='offset points',
                        annotation_clip=False,
                        arrowprops=dict(arrowstyle='-', color='#b45309', lw=1.0))
            ax.annotate(lbl, xy=(1.0, alt), xycoords=('axes fraction', 'data'),
                        xytext=(8, 0), textcoords='offset points',
                        fontsize=7, color='#92400e', va='center', ha='left',
                        annotation_clip=False, fontfamily='monospace')

    def style(ax, title, xlabel):
        ax.set_facecolor('#f9fafb')
        for sp in ax.spines.values():
            sp.set_color('#d1d5db'); sp.set_linewidth(0.8)
        ax.tick_params(labelsize=8, direction='out', length=3)
        ax.grid(axis='x', color='#e5e7eb', lw=0.8, ls="--")
        ax.grid(axis='y', color='#e5e7eb', lw=0.8)
        ax.set_ylim(YLIM)
        ax.set_ylabel('Altitude (km MSL)', fontsize=9)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_title(title, fontsize=10, fontweight='bold', pad=6)
        ax.axhspan(10, 17, color='#dbeafe', alpha=0.4, zorder=0)
        ax.yaxis.set_major_locator(plt.MultipleLocator(10))
        ax.yaxis.set_minor_locator(plt.MultipleLocator(5))

    def stats_box(ax, line1, line2):
        ax.text(0.97, 0.04, f"{line1}\n{line2}\n(8-30 km)",
                transform=ax.transAxes, ha='right', va='bottom', fontsize=7.5,
                bbox=dict(boxstyle='round,pad=0.3', fc='#f0fdf4', ec='#86efac'))

    fig, axs = plt.subplots(1, 5, figsize=(32, 12), facecolor='white')
    fig.subplots_adjust(left=0.05, right=0.86, top=0.87, bottom=0.10, wspace=0.75)

    # Figure title — includes PRN, event number, and UTC window
    fig.text(0.5, 0.960,
             f'GNSS-RO Atmospheric Retrieval  --  {prn} #{idx:03d}  |  {t0s} -> {t1s} UTC',
             ha='center', fontsize=13, fontweight='bold', color='#111827')
    fig.text(0.5, 0.925,
             'Blue = CDAAC Ground Truth (conPhs + atmPrf)          '
             'Red = This pipeline (podTc2 + leoOrb SP3)',
             ha='center', fontsize=10, color='#444444')
    # Source filenames shown in the figure so the PNG is self-documenting
    fig.text(0.5, 0.897,
             f"pod: {os.path.basename(ev['podTc2'])}     "
             f"con: {os.path.basename(ev['conPhs'])}     "
             f"prf: {os.path.basename(ev['atmPrf'])}",
             ha='center', fontsize=6.5, color='#6b7280', fontfamily='monospace')
    fig.text(0.5, 0.018,
             'Y-axis: altitude above MSL  |  '
             'Right margin: UTC time at each altitude (2 s steps)  |  '
             'Shaded: tropical tropopause 10-17 km',
             ha='center', fontsize=8, color='#6b7280', style='italic')

    # Panel 1 : Excess Phase
    ax = axs[0]; style(ax, 'Excess Phase', 'Excess Phase (m)')
    phi_plot = phi_smooth[atm_100hz]; oh_plot = ohc[atm_100hz]
    so_oh    = np.argsort(oh_plot)
    ax.plot(phi_plot[so_oh],        oh_plot[so_oh],
            color=CB,        lw=2.0,
        marker="*", markersize=8, label='GT phi_IF  (conPhs)')
    
    ax.plot(exL1[atm_100hz][so_oh], oh_plot[so_oh],
            color='#f97316', lw=1.4,
        marker="*", markersize=8, ls="--", label='GT exL1  (raw L1)')
    
    ax.plot(exL2[atm_100hz][so_oh], oh_plot[so_oh],
            color='#7c3aed', lw=1.2,
        marker="*", markersize=8, ls=':', label='GT exL2  (raw L2)')
    
    ax.plot(phi_c, imp_h,
            color=CR,        lw=1.8, ls="--",
        marker="*", markersize=8, label='Computed (integral BA)')
    
    ax.set_xlim(-5, 110)
    ax.xaxis.set_major_locator(plt.MultipleLocator(20))
    ax.legend(fontsize=7, loc='upper left', framealpha=0.95)
    add_time_labels(ax)
    for alt_km, lbl in [(50, 'Stratosphere'), (13, 'Tropopause'), (4, 'Troposphere')]:
        ax.text(-0.30, alt_km, lbl, transform=ax.get_yaxis_transform(),
                fontsize=8, color='#6b7280', ha='left', style='italic', va='center')

    # Panel 2 : Bending Angle
    ax = axs[1]; style(ax, 'Bending Angle', 'Bending Angle (mrad)')
    gt_bp = np.isfinite(gt_BA) & (gt_BA > 1e-5) & np.isfinite(gt_ih)
    ax.semilogx(gt_BA[gt_bp]*1e3, gt_ih[gt_bp],
                color=CB, lw=2.0,
        marker="*", markersize=8, label='GT (atmPrf)')
    if valid_ba.sum() > 2:
        ax.semilogx(np.abs(BA[valid_ba])*1e3, imp_h[valid_ba],
                    color=CR, lw=1.8,
        marker="*", markersize=8, ls="--", label='Computed (1 Hz)')
    ax.set_xlim(1e-4, 200)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(
        lambda x, _: {1e-4: '0.0001', 1e-3: '0.001', 1e-2: '0.01',
                      0.1: '0.1', 1: '1', 10: '10', 100: '100'}.get(x, '')))
    ax.tick_params(axis='x', labelsize=8)
    ax.legend(fontsize=8, loc='upper left', framealpha=0.95)
    add_time_labels(ax)

    # Panel 3 : Refractivity
    ax = axs[2]; style(ax, 'Refractivity N', 'Refractivity (N-units)')
    gt_Np = np.isfinite(gt_N) & (gt_N > 0) & np.isfinite(gt_h) & (gt_h >= 0)
    ax.semilogx(gt_N[gt_Np],     gt_h[gt_Np],
                color=CB, lw=2.0,
        marker="*", markersize=8, label='GT (atmPrf)')
    ax.semilogx(N_abel[abel_ok], h_abel[abel_ok],
                color=CR, lw=1.8,
        marker="*", markersize=8, ls="--", label='Computed (Abel)')
    ax.set_xlim(0.05, 600)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(
        lambda x, _: {0.1: '0.1', 1: '1', 10: '10', 100: '100'}.get(x, '')))
    ax.tick_params(axis='x', labelsize=8)
    ax.legend(fontsize=8, loc='upper left', framealpha=0.95)
    add_time_labels(ax)
    if np.isfinite(rms_N):
        stats_box(ax, f'RMS = {rms_N:.1f}%', f'bias = {bias_N:+.1f}%')

    # Panel 4 : Temperature
    ax = axs[3]; style(ax, 'Temperature', 'Temperature (degC)')
    gt_Tp = np.isfinite(gt_T) & np.isfinite(gt_h) & (gt_h >= 0)
    ax.plot(gt_T[gt_Tp], gt_h[gt_Tp],
            color=CB, lw=2.0,
        marker="*", markersize=8, label='GT (atmPrf)')
    Tok = np.isfinite(T_C) & np.isfinite(h_km)
    ax.plot(T_C[Tok], h_km[Tok],
            color=CR, lw=1.8,
        marker="*", markersize=8, ls="--", label='Computed (hydrostatic)')
    ax.set_xlim(-110, 30)
    ax.xaxis.set_major_locator(plt.MultipleLocator(20))
    ax.axvline(0, color='#9ca3af', lw=0.8, ls=':')
    T_vals = gt_T[gt_Tp]; h_vals = gt_h[gt_Tp]
    if len(T_vals) > 0:
        cp_i = np.nanargmin(T_vals)
        ax.annotate(
            f'Cold point\n{T_vals[cp_i]:.1f} degC @ {h_vals[cp_i]:.0f} km',
            xy=(T_vals[cp_i], h_vals[cp_i]),
            xytext=(T_vals[cp_i]+45, h_vals[cp_i]+8),
            fontsize=8, color='#1d4ed8',
            arrowprops=dict(arrowstyle='->', color='#3b82f6', lw=1.0),
            bbox=dict(boxstyle='round,pad=0.3', fc='#eff6ff', ec='#bfdbfe', alpha=0.95))
    ax.legend(fontsize=8, loc='upper left', framealpha=0.95)
    add_time_labels(ax)
    if np.isfinite(rms_T):
        stats_box(ax, f'RMS = {rms_T:.1f} K', f'bias = {bias_T:+.1f} K')

    # Panel 5 : Pressure
    ax = axs[4]; style(ax, 'Pressure', 'Pressure (hPa)')
    gt_Pp = np.isfinite(gt_P) & (gt_P > 0) & np.isfinite(gt_h) & (gt_h >= 0)
    ax.semilogx(gt_P[gt_Pp], gt_h[gt_Pp],
                color=CB, lw=2.0,
        marker="*", markersize=8, label='GT (atmPrf)')
    Pok = (P_out > 0) & np.isfinite(h_km)
    ax.semilogx(P_out[Pok], h_km[Pok],
                color=CR, lw=1.8,
        marker="*", markersize=8, ls="--", label='Computed (hydrostatic)')
    ax.set_xlim(0.1, 2000)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(
        lambda x, _: f'{x:.0f}' if x >= 1 else f'{x:.1f}'))
    ax.tick_params(axis='x', labelsize=8)
    ax.legend(fontsize=8, loc='upper left', framealpha=0.95)
    add_time_labels(ax)
    if np.isfinite(rms_P):
        stats_box(ax, f'RMS = {rms_P:.1f}%', f'bias = {bias_P:+.1f}%')

    # Save
    out = os.path.join(OUTPUT_DIR, f'gnss_ro_{prn}_{idx:03d}.png')
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"     Saved -> {out}")

    return dict(prn=prn, idx=idx,
                t_start=t_start, t_end=t_end,
                rms_N=rms_N,  bias_N=bias_N,
                rms_P=rms_P,  bias_P=bias_P,
                rms_T=rms_T,  bias_T=bias_T,
                outfile=out)


# =============================================================================
# SECTION E — MAIN
# =============================================================================

if __name__ == '__main__':

    print("=" * 65)
    print("  GNSS-RO BATCH PIPELINE")
    print("=" * 65)

    # 1. Scan folders and build event list
    print("\n[SCAN] Scanning folders ...")
    events = scan_folders()

    if not events:
        print("No matching occultations found. Check folder paths.")
        sys.exit(1)

    # 2. Assign per-PRN event index  (G01 -> 001, 002, 003, ...)
    #    This makes output filenames unique: gnss_ro_G01_001.png etc.
    counters = {}
    for ev in events:
        prn = ev['prn']
        counters[prn] = counters.get(prn, 0) + 1
        ev['event_idx'] = counters[prn]

    print(f"[PROCESS] {len(events)} events across {len(counters)} PRNs\n")
    for prn in sorted(counters):
        print(f"  {prn} : {counters[prn]} occultation(s)")
    print()

    # 3. Process each event
    results = []
    for ev in events:
        r = process_one(ev)
        if r:
            results.append(r)

    # 4. Final summary table
    print("\n" + "=" * 78)
    print("  BATCH VALIDATION SUMMARY  --  UTLS (8-30 km)")
    print("=" * 78)
    print(f"  {'PRN':>4}  {'#':>3}  {'UTC start':>8}  "
          f"{'N_RMS%':>7}  {'N_bias%':>7}  "
          f"{'P_RMS%':>7}  {'P_bias%':>7}  "
          f"{'T_RMS_K':>7}  {'T_bias_K':>8}")
    print("  " + "-" * 74)
    for r in results:
        def _f(v, fmt): return f"{v:{fmt}}" if np.isfinite(v) else "    N/A"
        t0s = datetime.fromtimestamp(r['t_start'], tz=timezone.utc).strftime('%H:%M:%S')
        print(f"  {r['prn']:>4}  {r['idx']:>3}  {t0s:>8}  "
              f"{_f(r['rms_N'],'7.2f')}  {_f(r['bias_N'],'+7.2f')}  "
              f"{_f(r['rms_P'],'7.2f')}  {_f(r['bias_P'],'+7.2f')}  "
              f"{_f(r['rms_T'],'7.2f')}  {_f(r['bias_T'],'+8.2f')}")
    print("=" * 78)
    print(f"\n  Successfully processed : {len(results)} / {len(events)} events")
    print(f"  Skipped / failed       : {len(events) - len(results)} events")
    print(f"  Figures saved in       : {OUTPUT_DIR}")