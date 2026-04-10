"""
GNSS-RO Dashboard  —  2022 Day 185
Generates ONE self-contained HTML file with three tabs.

  Tab 1 · By Variable      — select variable → grid of one card per GPS PRN (best arc).
                              Each card: variable vs altitude, dots at 1 Hz, UTC time
                              labels on right aligned 1-to-1 with each dot.

  Tab 2 · By Satellite     — full 5-panel plot per PRN (best arc).
                              Excess Phase / Bending Angle / Refractivity /
                              Temperature / Pressure.  Same dot+time approach.

  Tab 3 · By Occultation   — select GPS PRN → all arcs that day as cards.
                              Select variable → instant switch (all pre-rendered).

Dot philosophy
--------------
  conPhs is sampled at ~100 Hz but the occultation lasts only ~30–60 s.
  We thin to exactly 1 sample per whole UTC second → typically 30–60 dots.
  Each dot is a real GPS measurement moment.
  T / N / P / BA are interpolated from the atmPrf retrieved profile at that
  altitude so every dot carries a physically meaningful value.
  The UTC label on the right axis is placed at the exact altitude of that dot
  (strictly 1-to-1, no skipping, no offset).

Usage:
    python3 plot_185_dashboard.py

Output:
    ./gnss_ro_185_dashboard.html
"""

import os, re, sys, io, base64
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from datetime import datetime, timezone
from scipy.io import netcdf_file
from scipy.interpolate import interp1d
import warnings; warnings.filterwarnings('ignore')

# ════════════════════════════════════════════════════════════════════════════
# CONFIG
# ════════════════════════════════════════════════════════════════════════════
DATA_ROOT  = r'C:\Users\Admin\Downloads\Testing_folders'
ATMPRF_DIR = os.path.join(DATA_ROOT, 'atmPrf_nrt_2022_185')
CONPHS_DIR = os.path.join(DATA_ROOT, 'conPhs_nrt_2022_185')
OUT_HTML   = './_gnss_ro_185_dashboard_.html'

# ════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ════════════════════════════════════════════════════════════════════════════
GPS_EPOCH_UNIX = 315964800
LEAP  = 18
C     = 299792458.0
F1    = 1575.42e6;  F2    = 1227.60e6
LAM1  = C / F1;    LAM2  = C / F2
GAMMA = (F2 / F1) ** 2
YLIM  = (0, 65)

PALETTE = [
    '#1d4ed8','#dc2626','#16a34a','#d97706','#7c3aed','#0891b2','#be185d',
    '#065f46','#92400e','#1e3a5f','#b45309','#166534','#991b1b','#1e40af',
    '#5b21b6','#047857','#b91c1c','#0369a1','#4d7c0f','#c2410c','#0f766e',
    '#7e22ce','#a16207','#0e7490','#15803d','#b45309','#1d4ed8','#9333ea',
    '#0284c7','#ea580c','#16a34a',
]

def prn_color(prn, prn_list):
    try:    return PALETTE[prn_list.index(prn) % len(PALETTE)]
    except: return '#64748b'

# ════════════════════════════════════════════════════════════════════════════
# FILE INDEXING
# ════════════════════════════════════════════════════════════════════════════
ATM_RE = re.compile(
    r'^atmPrf_(C2E\d)[\._]2022[\._]185[\._](\d{2})[\._](\d{2})[\._](G\d{2,3}).*nc$')
CON_RE = re.compile(
    r'^conPhs_(C2E\d)[\._]2022[\._]185[\._](\d{2})[\._](\d{2})[\._](G\d{2,3}).*nc$')
GPS_RE = re.compile(r'^G\d{2,3}$')

def index_dir(folder, pattern):
    idx = {}
    if not os.path.isdir(folder):
        sys.exit(f"Folder not found: {folder}")
    for fname in sorted(os.listdir(folder)):
        m = pattern.match(fname)
        if not m: continue
        recv, hh, mm, prn = m.groups()
        if not GPS_RE.match(prn): continue
        key = (recv, hh, mm, prn)
        if key not in idx:
            idx[key] = os.path.join(folder, fname)
    return idx

print("Scanning folders...")
atm_idx = index_dir(ATMPRF_DIR, ATM_RE)
con_idx = index_dir(CONPHS_DIR, CON_RE)
matched = sorted(set(atm_idx) & set(con_idx))
print(f"  Total matched pairs : {len(matched)}")

prn_all_arcs = defaultdict(list)
for recv, hh, mm, prn in matched:
    prn_all_arcs[prn].append((recv, hh, mm))

all_prns         = sorted(prn_all_arcs.keys())
total_arcs_count = sum(len(v) for v in prn_all_arcs.values())
print(f"  Unique GPS PRNs     : {len(all_prns)}")
print(f"  Total arcs          : {total_arcs_count}")

# ════════════════════════════════════════════════════════════════════════════
# BEST ARC SELECTION
# ════════════════════════════════════════════════════════════════════════════
def quick_score(path):
    try:
        nc = netcdf_file(path, 'r', mmap=False)
        h  = nc.variables['MSL_alt'].data.copy().astype(float); h[h<-990] = np.nan
        T  = nc.variables['Temp'].data.copy().astype(float);    T[T<-990] = np.nan
        nc.close()
        return int(np.sum(np.isfinite(h) & np.isfinite(T)))
    except: return 0

print("\nSelecting best arc per PRN...")
best_per_prn = {}
for prn in all_prns:
    best_score, best_key = -1, None
    for recv, hh, mm in prn_all_arcs[prn]:
        s = quick_score(atm_idx[(recv, hh, mm, prn)])
        if s > best_score:
            best_score, best_key = s, (recv, hh, mm)
    best_per_prn[prn] = best_key
    recv, hh, mm = best_key
    print(f"  {prn:<5}  {recv} {hh}:{mm}  score={best_score}  "
          f"[{len(prn_all_arcs[prn])} arcs]")

# ════════════════════════════════════════════════════════════════════════════
# LOAD EVENT
# Returns a dict with:
#   h, N, P, T, BA, IH  — atmPrf retrieved profile arrays (altitude-indexed)
#   h_dots, L1_dots, L2_dots, pIF_dots  — conPhs at 1 Hz (one per UTC second)
#   T_dots, N_dots, P_dots, BA_dots     — atmPrf values interpolated to h_dots
#   labels   — UTC string for each dot  (same length as h_dots)
#   lat_s, lon_s, t0, t1, dur, lat, lon
# ════════════════════════════════════════════════════════════════════════════
def make_h2v(h_arr, v_arr):
    """Build a height→variable linear interpolator from an atmPrf array."""
    mask = np.isfinite(h_arr) & np.isfinite(v_arr)
    h_m  = h_arr[mask]; v_m = v_arr[mask]
    idx  = np.argsort(h_m); h_s = h_m[idx]; v_s = v_m[idx]
    _, uniq = np.unique(h_s, return_index=True)
    return interp1d(h_s[uniq], v_s[uniq], kind='linear',
                    bounds_error=False, fill_value=np.nan)

def load_event(atm_path, con_path):
    # ── atmPrf ──────────────────────────────────────────────────────────────
    nc = netcdf_file(atm_path, 'r', mmap=False)
    d  = {}
    for k, v in [('h','MSL_alt'),('N','Ref'),('P','Pres'),('T','Temp'),
                 ('BA','Bend_ang'),('IH','Impact_height')]:
        arr = nc.variables[v].data.copy().astype(float)
        arr[arr < -990] = np.nan
        d[k] = arr
    d['lat'] = float(nc.variables['Lat'].data[0])
    d['lon'] = float(nc.variables['Lon'].data[0])
    nc.close()

    # ── conPhs ──────────────────────────────────────────────────────────────
    nc = netcdf_file(con_path, 'r', mmap=False)
    start_gps = float(nc.variables['startTime'].data[0])
    rel  = nc.variables['time'].data.copy()
    oh   = nc.variables['occheight'].data.copy().astype(float)  # km
    exL1 = nc.variables['exL1'].data.copy().astype(float)
    exL2 = nc.variables['exL2'].data.copy().astype(float)
    nc.close()

    t_utc = start_gps + rel + GPS_EPOCH_UNIX - LEAP

    # atmospheric window
    atm_mask = (oh >= 0) & (oh <= 80)
    oh_a  = oh[atm_mask];  t_a  = t_utc[atm_mask]
    L1_a  = exL1[atm_mask]; L2_a = exL2[atm_mask]

    # iono-free phase + vacuum detrend
    phi_all = ((exL1/LAM1 - GAMMA*exL2/LAM2) / (1-GAMMA)) * LAM1
    phi_atm = ((L1_a/LAM1 - GAMMA*L2_a/LAM2) / (1-GAMMA)) * LAM1
    vac = (oh >= 60)
    if vac.sum() > 50:
        poly   = np.polyfit(t_utc[vac], phi_all[vac], 1)
        phi_IF = phi_atm - np.polyval(poly, t_a)
    else:
        phi_IF = phi_atm

    # ── build 1-Hz dot arrays ───────────────────────────────────────────────
    # Sort conPhs by time → interpolators for height, L1, L2, phase vs time
    idx_t  = np.argsort(t_a)
    t_s    = t_a[idx_t]; oh_s = oh_a[idx_t]
    L1_s   = L1_a[idx_t]; L2_s = L2_a[idx_t]; pIF_s = phi_IF[idx_t]

    t2h   = interp1d(t_s, oh_s,  kind='linear', bounds_error=False, fill_value=np.nan)
    t2L1  = interp1d(t_s, L1_s,  kind='linear', bounds_error=False, fill_value=np.nan)
    t2L2  = interp1d(t_s, L2_s,  kind='linear', bounds_error=False, fill_value=np.nan)
    t2pIF = interp1d(t_s, pIF_s, kind='linear', bounds_error=False, fill_value=np.nan)

    # atmPrf interpolators (height → variable)
    h2T  = make_h2v(d['h'],  d['T'])
    h2N  = make_h2v(d['h'],  d['N'])
    h2P  = make_h2v(d['h'],  d['P'])
    h2BA = make_h2v(d['IH'], d['BA'])   # BA uses impact height as y

    # Sample at every whole UTC second
    t_secs = np.arange(int(np.ceil(t_a.min())), int(np.floor(t_a.max())) + 1)

    h_dots   = t2h(t_secs)
    L1_dots  = t2L1(t_secs)
    L2_dots  = t2L2(t_secs)
    pIF_dots = t2pIF(t_secs)
    T_dots   = h2T(h_dots)
    N_dots   = h2N(h_dots)
    P_dots   = h2P(h_dots)
    BA_dots  = h2BA(h_dots)
    labels   = [datetime.fromtimestamp(ts, tz=timezone.utc).strftime('%H:%M:%S')
                for ts in t_secs]

    d.update(dict(
        h_dots=h_dots, L1_dots=L1_dots, L2_dots=L2_dots, pIF_dots=pIF_dots,
        T_dots=T_dots, N_dots=N_dots, P_dots=P_dots, BA_dots=BA_dots,
        labels=labels,
    ))

    # meta strings
    hem_lat = 'N' if d['lat'] >= 0 else 'S'
    hem_lon = 'E' if d['lon'] >= 0 else 'W'
    d['lat_s'] = f"{abs(d['lat']):.1f}°{hem_lat}"
    d['lon_s'] = f"{abs(d['lon']):.1f}°{hem_lon}"
    d['t0']    = datetime.fromtimestamp(t_a.min(), tz=timezone.utc).strftime('%H:%M:%S')
    d['t1']    = datetime.fromtimestamp(t_a.max(), tz=timezone.utc).strftime('%H:%M:%S')
    d['dur']   = f"{t_a.max() - t_a.min():.0f}"
    d['ndots'] = len(t_secs)
    return d

# ════════════════════════════════════════════════════════════════════════════
# VARIABLE DEFINITIONS
# Each entry drives both Tab 1 compact cards and Tab 3 occultation cards.
# get_x / get_y pull from the dot arrays in the loaded event dict.
# ════════════════════════════════════════════════════════════════════════════
VAR_DEFS = [
    dict(vid='phase', label='Excess Phase (L1)', xlabel='Phase L1  (m)',
         xlim_auto=True,  xlim=(0, 120),
         get_x=lambda d: d['L1_dots'],  get_y=lambda d: d['h_dots'],
         setup=None),
    dict(vid='ba',    label='Bending Angle',     xlabel='Bending Angle  (rad)',
         xlim_auto=True,  xlim=(0, 0.025),
         get_x=lambda d: d['BA_dots'],  get_y=lambda d: d['h_dots'],
         setup=lambda ax: (ax.xaxis.set_major_formatter(
             ticker.FormatStrFormatter('%.4f')),
             ax.tick_params(axis='x', labelsize=6, labelrotation=20))),
    dict(vid='ref',   label='Refractivity',      xlabel='Refractivity  (N-units)',
         xlim_auto=True,  xlim=(0, 300),
         get_x=lambda d: d['N_dots'],   get_y=lambda d: d['h_dots'],
         setup=None),
    dict(vid='temp',  label='Temperature',        xlabel='Temperature  (°C)',
         xlim_auto=False, xlim=(-105, 15),
         get_x=lambda d: d['T_dots'],   get_y=lambda d: d['h_dots'],
         setup=lambda ax: (ax.axvline(0, color='#94a3b8', lw=0.6, ls=':', zorder=2),
                           ax.xaxis.set_major_locator(plt.MultipleLocator(30)),
                           ax.tick_params(axis='x', labelsize=7))),
    dict(vid='pres',  label='Pressure',           xlabel='Pressure  (hPa)',
         xlim_auto=True,  xlim=(0, 1000),
         get_x=lambda d: d['P_dots'],   get_y=lambda d: d['h_dots'],
         setup=lambda ax: (ax.xaxis.set_major_formatter(
             ticker.FormatStrFormatter('%.0f')),
             ax.tick_params(axis='x', labelsize=7))),
]

# ════════════════════════════════════════════════════════════════════════════
# PLOT HELPERS
# ════════════════════════════════════════════════════════════════════════════
def fig_to_b64(fig, dpi=115):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi,
                bbox_inches='tight', facecolor='white')
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')

def _base_ax_small(ax, xlabel, xlim, setup):
    ax.set_facecolor('#fafafa')
    for sp in ax.spines.values():
        sp.set_color('#cbd5e1'); sp.set_linewidth(0.6)
    ax.tick_params(axis='both', colors='#334155', labelsize=7,
                   direction='out', length=3, width=0.6)
    ax.grid(color='#e2e8f0', lw=0.5, ls='--', zorder=0)
    ax.set_ylim(YLIM)
    ax.set_ylabel('Alt  (km)', fontsize=7, color='#475569', labelpad=3)
    ax.set_xlabel(xlabel,      fontsize=7, color='#475569', labelpad=3)
    ax.yaxis.set_major_locator(plt.MultipleLocator(10))
    ax.yaxis.set_minor_locator(plt.MultipleLocator(5))
    ax.tick_params(axis='y', which='minor', length=2, color='#94a3b8')
    ax.axhspan(10, 17, color='#e0f2fe', alpha=0.50, zorder=0, lw=0)
    ax.axhline(17, color='#94a3b8', lw=0.4, ls='-.', zorder=1, alpha=0.4)
    ax.axhline(10, color='#94a3b8', lw=0.4, ls='-.', zorder=1, alpha=0.4)
    if xlim: ax.set_xlim(xlim)
    if setup: setup(ax)

def _base_ax_large(ax, title, xlabel, xlim=None):
    ax.set_facecolor('#fafafa')
    for sp in ax.spines.values():
        sp.set_color('#cbd5e1'); sp.set_linewidth(0.7)
    ax.tick_params(axis='both', colors='#334155', labelsize=9,
                   direction='out', length=4, width=0.7)
    ax.grid(color='#e2e8f0', lw=0.6, ls='--', zorder=0)
    ax.set_ylim(YLIM)
    ax.set_ylabel('Altitude  (km MSL)', fontsize=10, color='#334155', labelpad=4)
    ax.set_xlabel(xlabel, fontsize=10, color='#334155', labelpad=6)
    ax.yaxis.set_major_locator(plt.MultipleLocator(10))
    ax.yaxis.set_minor_locator(plt.MultipleLocator(5))
    ax.tick_params(axis='y', which='minor', length=2.5, color='#94a3b8')
    ax.axhspan(10, 17, color='#e0f2fe', alpha=0.45, zorder=0, lw=0)
    ax.axhline(17, color='#94a3b8', lw=0.5, ls='-.', zorder=1, alpha=0.4)
    ax.axhline(10, color='#94a3b8', lw=0.5, ls='-.', zorder=1, alpha=0.4)
    ax.set_title(title, fontsize=12, fontweight='bold', color='#0f172a', pad=8)
    if xlim: ax.set_xlim(xlim)

def _add_time_ticks_1to1(ax, h_dots, labels, fontsize=6.5, tick_lw=0.8):
    """
    One UTC tick mark + label per dot, placed at that dot's exact altitude.
    Strictly 1-to-1: same h_dots array used to scatter the dots.
    """
    for h, lbl in zip(h_dots, labels):
        if not np.isfinite(h) or not (YLIM[0] <= h <= YLIM[1]):
            continue
        ax.annotate('', xy=(1.0, h), xycoords=('axes fraction', 'data'),
                    xytext=(5, 0), textcoords='offset points',
                    annotation_clip=False,
                    arrowprops=dict(arrowstyle='-', color='#b45309', lw=tick_lw))
        ax.annotate(lbl, xy=(1.0, h), xycoords=('axes fraction', 'data'),
                    xytext=(9, 0), textcoords='offset points',
                    fontsize=fontsize, color='#92400e',
                    va='center', ha='left', annotation_clip=False,
                    fontfamily='monospace')

def _scatter_dots(ax, x, y, col, s):
    """Plot only finite (x, y) pairs as round dots."""
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() > 0:
        ax.scatter(x[mask], y[mask], s=s, color=col, alpha=1.0,
                   zorder=3, linewidths=0, marker='o')

def _xlim_auto(vdef, d):
    """Return x-axis limits: auto from data max, or fixed from vdef."""
    if vdef['xlim_auto']:
        x = vdef['get_x'](d)
        xmax = np.nanmax(x[np.isfinite(x)]) if np.any(np.isfinite(x)) else 1
        return (0, xmax * 1.12)
    return vdef['xlim']

# ════════════════════════════════════════════════════════════════════════════
# RENDER: compact card  (Tab 1 By Variable + Tab 3 By Occultation)
# ════════════════════════════════════════════════════════════════════════════
def render_card(d, vdef, col, title_top, title_sub):
    """
    Compact single-variable card.
    Right margin is wide to fit per-dot UTC labels.
    """
    fig, ax = plt.subplots(1, 1, figsize=(4.6, 5.4), facecolor='white')
    fig.subplots_adjust(left=0.16, right=0.68, top=0.87, bottom=0.12)

    xlim = _xlim_auto(vdef, d)
    _base_ax_small(ax, vdef['xlabel'], xlim, vdef['setup'])

    x = vdef['get_x'](d)
    y = vdef['get_y'](d)
    _scatter_dots(ax, x, y, col, s=9)

    # zone labels (left side)
    for h_lbl, lbl in [(52, 'Strat.'), (13, 'Tropo.'), (4, 'Trop.')]:
        ax.text(-0.14, h_lbl, lbl, transform=ax.get_yaxis_transform(),
                fontsize=6, color='#94a3b8', ha='right',
                style='italic', va='center')

    # 1-to-1 UTC time ticks on right
    _add_time_ticks_1to1(ax, d['h_dots'], d['labels'], fontsize=6.0, tick_lw=0.7)

    # coloured title badge
    ax.set_title(title_top, fontsize=9, fontweight='bold', color='white', pad=0,
                 bbox=dict(boxstyle='round,pad=0.30', fc=col, ec='none'))

    # subtitle: time + location
    fig.text(0.42, 0.916, title_sub,
             ha='center', fontsize=5.8, color='#64748b', clip_on=False)

    # "UTC" header above tick column
    fig.text(0.965, 0.91, 'UTC', ha='center', fontsize=6,
             color='#92400e', fontweight='bold', clip_on=False)

    return fig_to_b64(fig, dpi=115)

# ════════════════════════════════════════════════════════════════════════════
# RENDER: large 5-panel  (Tab 2 By Satellite)
# ════════════════════════════════════════════════════════════════════════════
def render_5panel(prn, d, meta):
    DOT_S = 22
    col   = '#1d4ed8'

    fig, axes = plt.subplots(1, 5, figsize=(28, 11), facecolor='white')
    fig.subplots_adjust(left=0.055, right=0.87, top=0.87,
                        bottom=0.10, wspace=0.68)

    fig.text(0.5, 0.957,
             f'GNSS-RO  —  COSMIC-2 {meta["recv"]} / GPS {prn}  |  2022-07-04',
             ha='center', fontsize=14, fontweight='bold',
             color='#0f172a', fontfamily='serif')
    fig.text(0.5, 0.920,
             f"Location: {meta['lat_s']}  {meta['lon_s']}   ·   "
             f"{meta['t0']} → {meta['t1']} UTC  ({meta['dur']} s)   ·   "
             f"{meta['ndots']} dots (1 per UTC second)   ·   "
             f"Best of {meta['n_cand']} arc(s)   ·   Source: CDAAC",
             ha='center', fontsize=9.5, color='#475569')

    h  = d['h_dots']
    lb = d['labels']

    # P1 — Excess Phase
    ax = axes[0]
    _base_ax_large(ax, 'Excess Phase', 'Excess Phase  (m)',
                   xlim=(0, max(float(np.nanmax(d['L1_dots'][np.isfinite(d['L1_dots'])])) * 1.12, 30)))
    ax.xaxis.set_major_locator(plt.MultipleLocator(25))
    _scatter_dots(ax, d['L1_dots'],  h, col,       DOT_S)
    _scatter_dots(ax, d['L2_dots'],  h, '#0ea5e9', DOT_S)
    _scatter_dots(ax, d['pIF_dots'], h, '#7c3aed', DOT_S)
    # legend uses empty scatter so marker size is visible
    ax.scatter([], [], s=DOT_S, color=col,       marker='o', linewidths=0, label='L1  (exL1)')
    ax.scatter([], [], s=DOT_S, color='#0ea5e9', marker='o', linewidths=0, label='L2  (exL2)')
    ax.scatter([], [], s=DOT_S, color='#7c3aed', marker='o', linewidths=0, label='φ_IF  (iono-free)')
    ax.legend(fontsize=8.5, loc='upper left', framealpha=0.95,
              edgecolor='#cbd5e1', facecolor='white')
    for h_lbl, lbl in [(52,'Stratosphere'),(13,'Tropopause'),(4,'Troposphere')]:
        ax.text(-0.28, h_lbl, lbl, transform=ax.get_yaxis_transform(),
                fontsize=8, color='#64748b', ha='left', style='italic', va='center')
    _add_time_ticks_1to1(ax, h, lb, fontsize=8.5, tick_lw=1.0)

    # P2 — Bending Angle (plain rad)
    ax = axes[1]
    ba_valid = d['BA_dots'][np.isfinite(d['BA_dots']) & (d['BA_dots'] > 0)]
    ba_max   = float(np.nanmax(ba_valid)) * 1.12 if len(ba_valid) > 0 else 0.025
    _base_ax_large(ax, 'Bending Angle', 'Bending Angle  (rad)', xlim=(0, ba_max))
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.4f'))
    ax.tick_params(axis='x', labelsize=7.5, labelrotation=20)
    _scatter_dots(ax, d['BA_dots'], h, col, DOT_S)
    _add_time_ticks_1to1(ax, h, lb, fontsize=8.5, tick_lw=1.0)

    # P3 — Refractivity (plain N-units)
    ax = axes[2]
    n_valid = d['N_dots'][np.isfinite(d['N_dots']) & (d['N_dots'] > 0)]
    n_max   = float(np.nanmax(n_valid)) * 1.1 if len(n_valid) > 0 else 300
    _base_ax_large(ax, 'Refractivity  N', 'Refractivity  (N-units)', xlim=(0, n_max))
    _scatter_dots(ax, d['N_dots'], h, col, DOT_S)
    _add_time_ticks_1to1(ax, h, lb, fontsize=8.5, tick_lw=1.0)

    # P4 — Temperature
    ax = axes[3]
    _base_ax_large(ax, 'Temperature', 'Temperature  (°C)', xlim=(-105, 15))
    ax.xaxis.set_major_locator(plt.MultipleLocator(30))
    ax.axvline(0, color='#94a3b8', lw=0.8, ls=':', zorder=2)
    _scatter_dots(ax, d['T_dots'], h, col, DOT_S)
    T_m = d['T_dots'][np.isfinite(d['T_dots']) & np.isfinite(h)]
    h_m = h[np.isfinite(d['T_dots']) & np.isfinite(h)]
    if len(T_m) > 0:
        icp = np.nanargmin(T_m); Tcp = T_m[icp]; hcp = h_m[icp]
        ax.annotate(f'Cold point\n{Tcp:.1f}°C @ {hcp:.0f} km',
                    xy=(Tcp, hcp), xytext=(Tcp+38, hcp+7),
                    fontsize=8, color='#1d4ed8',
                    arrowprops=dict(arrowstyle='->', color='#3b82f6', lw=1.0),
                    bbox=dict(boxstyle='round,pad=0.3', fc='#eff6ff',
                              ec='#bfdbfe', alpha=0.95))
    _add_time_ticks_1to1(ax, h, lb, fontsize=8.5, tick_lw=1.0)

    # P5 — Pressure (plain hPa)
    ax = axes[4]
    p_valid = d['P_dots'][np.isfinite(d['P_dots']) & (d['P_dots'] > 0)]
    p_max   = float(np.nanmax(p_valid)) * 1.1 if len(p_valid) > 0 else 1000
    _base_ax_large(ax, 'Pressure', 'Pressure  (hPa)', xlim=(0, p_max))
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.0f'))
    _scatter_dots(ax, d['P_dots'], h, col, DOT_S)
    _add_time_ticks_1to1(ax, h, lb, fontsize=8.5, tick_lw=1.0)

    fig.text(0.905, 0.84, 'UTC Time', ha='center', fontsize=10,
             color='#92400e', fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.3', fc='#fffbeb',
                       ec='#d97706', alpha=0.85))
    fig.text(0.5, 0.025,
             'Source: CDAAC COSMIC-2 (conPhs + atmPrf)  ·  '
             'Each dot = 1 GPS measurement at 1 Hz  ·  '
             'T / N / P / BA interpolated from atmPrf at that altitude  ·  '
             'Right label = UTC time of that exact dot  ·  Tropopause 10–17 km shaded',
             ha='center', fontsize=8.5, color='#64748b', style='italic')

    return fig_to_b64(fig, dpi=130)

# ════════════════════════════════════════════════════════════════════════════
# PART 1 — Load best arc per PRN
# ════════════════════════════════════════════════════════════════════════════
print(f"\nLoading best arc for {len(all_prns)} PRNs (Tab 1 + Tab 2)...")
best_data = {}
best_meta = {}

for i, prn in enumerate(all_prns):
    recv, hh, mm = best_per_prn[prn]
    try:
        d = load_event(atm_idx[(recv,hh,mm,prn)], con_idx[(recv,hh,mm,prn)])
        best_data[prn] = d
        best_meta[prn] = dict(
            recv=recv, hh=hh, mm=mm,
            lat_s=d['lat_s'], lon_s=d['lon_s'],
            t0=d['t0'], t1=d['t1'], dur=d['dur'],
            ndots=d['ndots'],
            n_cand=len(prn_all_arcs[prn])
        )
        print(f"  [{i+1:>2}/{len(all_prns)}]  {prn}  {recv} {hh}:{mm}  "
              f"{d['ndots']} dots  ✓")
    except Exception as e:
        print(f"  [{i+1:>2}/{len(all_prns)}]  {prn}  ✗  {e}")

loaded_prns = [p for p in all_prns if p in best_data]
print(f"\n  Loaded: {len(loaded_prns)} PRNs")

# ── Tab 1: render compact cards ───────────────────────────────────────────────
print("\nRendering Tab 1 (By Variable) cards...")
var_cards = {vdef['vid']: {} for vdef in VAR_DEFS}

for prn in loaded_prns:
    d   = best_data[prn]
    col = prn_color(prn, loaded_prns)
    sub = f"{d['t0']} UTC  ·  {d['lat_s']} {d['lon_s']}"
    for vdef in VAR_DEFS:
        try:
            var_cards[vdef['vid']][prn] = render_card(d, vdef, col, prn, sub)
        except Exception as e:
            print(f"    ✗ {prn}/{vdef['vid']}: {e}")
    print(f"  {prn}  ✓")

# ── Tab 2: render 5-panel plots ──────────────────────────────────────────────
print("\nRendering Tab 2 (By Satellite) 5-panel plots...")
sat_plots = {}

for i, prn in enumerate(loaded_prns):
    try:
        sat_plots[prn] = render_5panel(prn, best_data[prn], best_meta[prn])
        print(f"  [{i+1:>2}/{len(loaded_prns)}]  {prn}  ✓")
    except Exception as e:
        print(f"  [{i+1:>2}/{len(loaded_prns)}]  {prn}  ✗  {e}")

# ════════════════════════════════════════════════════════════════════════════
# PART 2 — Load ALL arcs + render Tab 3 (By Occultation)
# All 5 variables pre-rendered per arc for instant browser switching.
# ════════════════════════════════════════════════════════════════════════════
print("\nRendering Tab 3 (By Occultation) — all arcs, all 5 variables...")
occ_cards = defaultdict(lambda: defaultdict(dict))
occ_meta  = defaultdict(dict)

for pi, prn in enumerate(all_prns):
    arcs = sorted(prn_all_arcs[prn], key=lambda x: (x[1], x[2]))
    col  = prn_color(prn, all_prns)
    print(f"  [{pi+1:>2}/{len(all_prns)}]  {prn}  ({len(arcs)} arcs)")
    for ai, (recv, hh, mm) in enumerate(arcs):
        arc_key = (recv, hh, mm)
        try:
            d = load_event(atm_idx[(recv,hh,mm,prn)], con_idx[(recv,hh,mm,prn)])
            occ_meta[prn][arc_key] = dict(
                recv=recv, hh=hh, mm=mm,
                lat_s=d['lat_s'], lon_s=d['lon_s'],
                t0=d['t0'], t1=d['t1'], dur=d['dur'],
                ndots=d['ndots']
            )
            title_top = f"Arc {ai+1}  ·  {recv}"
            title_sub = f"{d['t0']} UTC  ·  {d['lat_s']} {d['lon_s']}"
            for vdef in VAR_DEFS:
                occ_cards[prn][arc_key][vdef['vid']] = render_card(
                    d, vdef, col, title_top, title_sub)
            print(f"       arc {ai+1}  {recv} {hh}:{mm}  {d['ndots']} dots  ✓")
        except Exception as e:
            print(f"       arc {ai+1}  {recv} {hh}:{mm}  ✗  {e}")

# ════════════════════════════════════════════════════════════════════════════
# PART 3 — Build HTML
# ════════════════════════════════════════════════════════════════════════════
print("\nBuilding HTML...")

# ── Tab 1 ────────────────────────────────────────────────────────────────────
var_tabs_html = var_panels_html = ""
for vi, vdef in enumerate(VAR_DEFS):
    vid = vdef['vid']
    at  = 'vtab-active'  if vi == 0 else ''
    ap  = 'vpane-active' if vi == 0 else ''
    var_tabs_html += (
        f'<button class="vtab {at}" onclick="switchVar(\'{vid}\')" '
        f'id="vtab-{vid}">{vdef["label"]}</button>\n')
    grid = ""
    for prn in loaded_prns:
        if prn not in var_cards[vid]: continue
        meta = best_meta[prn]
        col  = prn_color(prn, loaded_prns)
        grid += (
            f'<div class="sgrid-card">'
            f'<div class="sgrid-hdr" style="background:{col}">'
            f'<span class="sgrid-prn">{prn}</span>'
            f'<span class="sgrid-sub">{meta["lat_s"]} {meta["lon_s"]}</span>'
            f'</div>'
            f'<img src="data:image/png;base64,{var_cards[vid][prn]}"'
            f' alt="{prn}" loading="lazy"/>'
            f'</div>')
    var_panels_html += (
        f'<div class="vpane {ap}" id="vpane-{vid}">'
        f'<div class="grid-info"><b>{len(var_cards[vid])}</b> GPS PRNs &nbsp;·&nbsp; '
        f'{vdef["label"]} &nbsp;·&nbsp; Best arc per PRN &nbsp;·&nbsp; '
        f'Each dot = 1 Hz GPS sample &nbsp;·&nbsp; Right label = UTC time of that dot'
        f'</div>'
        f'<div class="sgrid">{grid}</div></div>')

# ── Tab 2 ────────────────────────────────────────────────────────────────────
sat_nav_html = sat_sections_html = ""
for prn in loaded_prns:
    meta = best_meta[prn]
    col  = prn_color(prn, loaded_prns)
    sat_nav_html += (
        f'<button class="sat-nav-btn" style="border-color:{col};color:{col}" '
        f'onclick="jumpSat(\'{prn}\')">{prn}</button>\n')
    img_html = (
        f'<img src="data:image/png;base64,{sat_plots[prn]}" alt="{prn}" loading="lazy"/>'
        if prn in sat_plots else
        '<p style="color:#dc2626;padding:12px">Render failed</p>')
    sat_sections_html += (
        f'<section id="sat-{prn}" class="sat-section">'
        f'<div class="sat-hdr">'
        f'<div class="sat-badge" style="background:{col}">{prn}</div>'
        f'<div class="meta-row">'
        f'<span class="ml"><span class="mk">Receiver</span>'
        f'<span class="mv">{meta["recv"]}</span></span>'
        f'<span class="ml"><span class="mk">Time</span>'
        f'<span class="mv">{meta["t0"]} → {meta["t1"]} UTC</span></span>'
        f'<span class="ml"><span class="mk">Duration</span>'
        f'<span class="mv">{meta["dur"]} s</span></span>'
        f'<span class="ml"><span class="mk">Dots</span>'
        f'<span class="mv">{meta["ndots"]} (1/s)</span></span>'
        f'<span class="ml"><span class="mk">Location</span>'
        f'<span class="mv">{meta["lat_s"]}, {meta["lon_s"]}</span></span>'
        f'<span class="ml"><span class="mk">Arcs today</span>'
        f'<span class="mv">{meta["n_cand"]}</span></span>'
        f'</div></div>'
        f'<div class="sat-plot">{img_html}</div>'
        f'</section>')

# ── Tab 3 ────────────────────────────────────────────────────────────────────
occ_prn_btns = occ_var_btns = occ_panels_html = ""
first_prn = all_prns[0] if all_prns else ""

for pi, prn in enumerate(all_prns):
    col    = prn_color(prn, all_prns)
    active = 'occ-prn-active' if pi == 0 else ''
    n_arcs = len(prn_all_arcs[prn])
    occ_prn_btns += (
        f'<button class="occ-prn-btn {active}" '
        f'style="border-color:{col};--prn-col:{col}" '
        f'onclick="switchOccPrn(\'{prn}\')" id="oppb-{prn}">'
        f'{prn}<span class="arc-badge">{n_arcs}</span></button>\n')

for vi, vdef in enumerate(VAR_DEFS):
    active = 'occ-var-active' if vi == 0 else ''
    occ_var_btns += (
        f'<button class="occ-var-btn {active}" '
        f'onclick="switchOccVar(\'{vdef["vid"]}\')" '
        f'id="ovb-{vdef["vid"]}">{vdef["label"]}</button>\n')

for pi, prn in enumerate(all_prns):
    col       = prn_color(prn, all_prns)
    active_pp = 'occ-prn-pane-active' if pi == 0 else ''
    arcs      = sorted(prn_all_arcs[prn], key=lambda x: (x[1], x[2]))
    var_sub   = ""
    for vi, vdef in enumerate(VAR_DEFS):
        vid       = vdef['vid']
        active_vp = 'occ-var-pane-active' if vi == 0 else ''
        grid      = ""
        for ai, arc_key in enumerate(arcs):
            if arc_key not in occ_cards[prn]: continue
            if vid not in occ_cards[prn][arc_key]: continue
            m   = occ_meta[prn].get(arc_key, {})
            b64 = occ_cards[prn][arc_key][vid]
            grid += (
                f'<div class="sgrid-card">'
                f'<div class="sgrid-hdr" style="background:{col}">'
                f'<span class="sgrid-prn">Arc {ai+1} · {m.get("recv","?")}</span>'
                f'<span class="sgrid-sub">{m.get("t0","?")} UTC</span>'
                f'</div>'
                f'<div class="arc-loc">'
                f'{m.get("lat_s","?")} {m.get("lon_s","?")} · '
                f'{m.get("dur","?")} s · {m.get("ndots","?")} dots'
                f'</div>'
                f'<img src="data:image/png;base64,{b64}"'
                f' alt="{prn} arc {ai+1}" loading="lazy"/>'
                f'</div>')
        n_ok = sum(1 for a in arcs
                   if a in occ_cards[prn] and vid in occ_cards[prn][a])
        var_sub += (
            f'<div class="occ-var-pane {active_vp}" id="ovp-{prn}-{vid}">'
            f'<div class="grid-info"><b>{prn}</b> · <b>{n_ok}</b> arcs · '
            f'{vdef["label"]} · Each dot = 1 Hz GPS sample · '
            f'Right label = UTC time of that dot · Sorted chronologically'
            f'</div><div class="sgrid">{grid}</div></div>')
    occ_panels_html += (
        f'<div class="occ-prn-pane {active_pp}" id="opp-{prn}">'
        f'{var_sub}</div>')

total_rendered = sum(len(occ_cards[p]) for p in all_prns)

# ════════════════════════════════════════════════════════════════════════════
# FULL HTML DOCUMENT
# ════════════════════════════════════════════════════════════════════════════
html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width,initial-scale=1.0"/>
  <title>GNSS-RO Dashboard — 2022 Day 185</title>
  <style>
    *,*::before,*::after{{box-sizing:border-box;margin:0;padding:0}}
    body{{font-family:'Segoe UI',system-ui,sans-serif;background:#f1f5f9;color:#1e293b}}
    /* TOP BAR */
    .topbar{{position:sticky;top:0;z-index:300;background:#0f172a;
             box-shadow:0 2px 10px rgba(0,0,0,.45);padding:0 20px}}
    .topbar-inner{{max-width:1800px;margin:0 auto;display:flex;
                   align-items:center;height:52px}}
    .tb-title{{font-size:14px;font-weight:800;color:#f1f5f9;white-space:nowrap;
               padding-right:22px;border-right:1px solid #334155;flex-shrink:0}}
    .tb-title span{{color:#60a5fa}}
    .mode-tabs{{display:flex;height:52px;flex-shrink:0}}
    .mode-tab{{height:52px;padding:0 18px;font-size:13px;font-weight:600;
               color:#94a3b8;background:transparent;border:none;cursor:pointer;
               border-bottom:3px solid transparent;
               transition:color .15s,border-color .15s;white-space:nowrap}}
    .mode-tab:hover{{color:#e2e8f0}}
    .mode-tab.active{{color:#60a5fa;border-bottom-color:#3b82f6}}
    .tb-spacer{{flex:1}}
    .tb-stats{{display:flex;gap:16px;flex-shrink:0;font-size:11px;color:#64748b}}
    .tb-stats b{{color:#93c5fd}}
    /* VIEWS */
    .view{{display:none}}.view.active{{display:block}}
    /* SHARED CARD GRID */
    .sgrid{{display:grid;grid-template-columns:repeat(5,1fr);gap:11px}}
    @media(max-width:1500px){{.sgrid{{grid-template-columns:repeat(4,1fr)}}}}
    @media(max-width:1150px){{.sgrid{{grid-template-columns:repeat(3,1fr)}}}}
    @media(max-width:780px){{.sgrid{{grid-template-columns:repeat(2,1fr)}}}}
    .sgrid-card{{background:white;border-radius:10px;border:1px solid #e2e8f0;
                 box-shadow:0 1px 5px rgba(0,0,0,.06);overflow:hidden}}
    .sgrid-hdr{{display:flex;align-items:center;justify-content:space-between;
                padding:5px 9px}}
    .sgrid-prn{{font-size:12px;font-weight:800;font-family:monospace;color:white}}
    .sgrid-sub{{font-size:9px;font-family:monospace;color:rgba(255,255,255,.85)}}
    .arc-loc{{font-size:9px;color:#64748b;padding:3px 9px 2px;
              background:#f8fafc;border-bottom:1px solid #f1f5f9}}
    .sgrid-card img{{width:100%;height:auto;display:block}}
    .grid-info{{font-size:12px;color:#64748b;margin-bottom:11px;
                padding:7px 12px;background:white;border-radius:8px;
                border:1px solid #e2e8f0}}
    .grid-info b{{color:#1d4ed8}}
    /* TAB 1 */
    .var-wrap{{max-width:1800px;margin:0 auto;padding:16px 16px 60px}}
    .view-hdr{{text-align:center;margin-bottom:14px}}
    .view-hdr h2{{font-size:18px;font-weight:800;color:#0f172a}}
    .view-hdr p{{font-size:12.5px;color:#64748b;margin-top:4px}}
    .vtabs{{display:flex;gap:7px;justify-content:center;flex-wrap:wrap;margin-bottom:16px}}
    .vtab{{padding:7px 17px;border-radius:8px;font-size:12.5px;font-weight:600;
           cursor:pointer;border:1.5px solid #cbd5e1;background:white;
           color:#475569;transition:all .15s}}
    .vtab:hover{{border-color:#3b82f6;color:#1d4ed8}}
    .vtab.vtab-active{{background:#1d4ed8;color:white;border-color:#1d4ed8}}
    .vpane{{display:none}}.vpane.vpane-active{{display:block}}
    /* TAB 2 */
    .sat-subnav{{position:sticky;top:52px;z-index:100;background:#f8fafc;
                 border-bottom:1px solid #e2e8f0;padding:9px 16px;
                 display:flex;flex-wrap:wrap;gap:6px;align-items:center;
                 box-shadow:0 2px 6px rgba(0,0,0,.05)}}
    .snav-lbl{{font-size:11px;font-weight:700;color:#64748b;
               text-transform:uppercase;letter-spacing:.05em;
               margin-right:4px;flex-shrink:0}}
    .sat-wrap{{max-width:1800px;margin:0 auto;padding:0 16px 60px}}
    .sat-nav-btn{{padding:4px 10px;border-radius:5px;font-size:11px;
                  font-weight:700;font-family:monospace;cursor:pointer;
                  background:white;border:1.5px solid;transition:opacity .15s}}
    .sat-nav-btn:hover{{opacity:.7}}
    .sat-sections{{padding-top:13px}}
    .sat-section{{background:white;border-radius:12px;border:1px solid #e2e8f0;
                  box-shadow:0 2px 8px rgba(0,0,0,.06);
                  margin-bottom:20px;overflow:hidden}}
    .sat-hdr{{display:flex;align-items:center;gap:14px;padding:11px 15px;
              background:linear-gradient(135deg,#f8fafc,#eff6ff);
              border-bottom:1px solid #e2e8f0}}
    .sat-badge{{font-size:16px;font-weight:800;font-family:monospace;
                color:white;padding:5px 11px;border-radius:7px;flex-shrink:0;
                box-shadow:0 2px 5px rgba(0,0,0,.2)}}
    .meta-row{{display:flex;flex-wrap:wrap;gap:4px 20px}}
    .ml{{display:flex;align-items:baseline;gap:5px}}
    .mk{{font-size:10px;color:#64748b;font-weight:700;text-transform:uppercase;
         letter-spacing:.04em}}
    .mv{{font-size:12px;color:#1e293b;font-weight:500;font-family:monospace}}
    .sat-plot{{padding:4px 3px 3px}}
    .sat-plot img{{width:100%;height:auto;display:block}}
    /* TAB 3 */
    .occ-subnav{{position:sticky;top:52px;z-index:100;background:#f8fafc;
                 border-bottom:1px solid #e2e8f0;
                 box-shadow:0 2px 6px rgba(0,0,0,.05)}}
    .occ-prn-row{{padding:8px 16px 6px;display:flex;flex-wrap:wrap;
                  gap:5px;align-items:center;border-bottom:1px solid #f1f5f9}}
    .occ-var-row{{padding:6px 16px 7px;display:flex;flex-wrap:wrap;
                  gap:6px;align-items:center}}
    .occ-row-lbl{{font-size:11px;font-weight:700;color:#64748b;
                  text-transform:uppercase;letter-spacing:.05em;
                  margin-right:4px;flex-shrink:0}}
    .occ-prn-btn{{padding:3px 8px;border-radius:5px;font-size:11px;
                  font-weight:700;font-family:monospace;cursor:pointer;
                  background:white;border:1.5px solid;
                  display:inline-flex;align-items:center;gap:4px;
                  transition:background .15s,color .15s}}
    .occ-prn-btn:hover{{opacity:.75}}
    .occ-prn-btn.occ-prn-active{{background:var(--prn-col);color:white}}
    .arc-badge{{font-size:9px;font-weight:700;padding:1px 5px;
                border-radius:10px;background:rgba(255,255,255,.25)}}
    .occ-var-btn{{padding:5px 13px;border-radius:7px;font-size:12px;
                  font-weight:600;cursor:pointer;border:1.5px solid #cbd5e1;
                  background:white;color:#475569;transition:all .15s}}
    .occ-var-btn:hover{{border-color:#0891b2;color:#0891b2}}
    .occ-var-btn.occ-var-active{{background:#0891b2;color:white;
                                  border-color:#0891b2}}
    .occ-wrap{{max-width:1800px;margin:0 auto;padding:0 16px 60px}}
    .occ-content{{padding-top:13px}}
    .occ-prn-pane{{display:none}}
    .occ-prn-pane.occ-prn-pane-active{{display:block}}
    .occ-var-pane{{display:none}}
    .occ-var-pane.occ-var-pane-active{{display:block}}
    /* FOOTER */
    .page-footer{{text-align:center;padding:20px;font-size:11px;color:#94a3b8}}
  </style>
</head>
<body>

<!-- TOP BAR -->
<div class="topbar"><div class="topbar-inner">
  <div class="tb-title">GNSS-RO &nbsp;<span>2022 · Day 185</span></div>
  <div class="mode-tabs">
    <button class="mode-tab active" id="tab-var" onclick="switchMode('var')">
      📊 By Variable</button>
    <button class="mode-tab" id="tab-sat" onclick="switchMode('sat')">
      🛰️ By Satellite</button>
    <button class="mode-tab" id="tab-occ" onclick="switchMode('occ')">
      🌍 By Occultation</button>
  </div>
  <div class="tb-spacer"></div>
  <div class="tb-stats">
    <span><b>{len(loaded_prns)}</b> PRNs</span>
    <span><b>{total_arcs_count}</b> Total arcs</span>
    <span><b>{total_rendered}</b> Rendered</span>
    <span><b>2022-07-04</b></span>
  </div>
</div></div>

<!-- TAB 1 — BY VARIABLE -->
<div class="view active" id="view-var">
  <div class="var-wrap">
    <div class="view-hdr">
      <h2>By Variable — One plot per GPS PRN</h2>
      <p>Select a variable · Each card = best arc · Each dot = 1 Hz GPS sample ·
         Right label = UTC time of that exact dot (1-to-1)</p>
    </div>
    <div class="vtabs">{var_tabs_html}</div>
    {var_panels_html}
  </div>
</div>

<!-- TAB 2 — BY SATELLITE -->
<div class="view" id="view-sat">
  <div class="sat-subnav">
    <span class="snav-lbl">Jump to PRN →</span>
    {sat_nav_html}
  </div>
  <div class="sat-wrap">
    <div class="sat-sections">{sat_sections_html}</div>
  </div>
</div>

<!-- TAB 3 — BY OCCULTATION -->
<div class="view" id="view-occ">
  <div class="occ-subnav">
    <div class="occ-prn-row">
      <span class="occ-row-lbl">GPS PRN →</span>
      {occ_prn_btns}
    </div>
    <div class="occ-var-row">
      <span class="occ-row-lbl">Variable →</span>
      {occ_var_btns}
    </div>
  </div>
  <div class="occ-wrap">
    <div class="occ-content">{occ_panels_html}</div>
  </div>
</div>

<div class="page-footer">
  CDAAC COSMIC-2 NRT · 2022-07-04 (Day 185) ·
  Each dot = 1 real GPS measurement (1 Hz) · Right label = UTC time of that dot ·
  T / N / P / BA interpolated from atmPrf at that altitude ·
  Tropopause 10–17 km shaded
</div>

<script>
  function switchMode(m) {{
    document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
    document.querySelectorAll('.mode-tab').forEach(t => t.classList.remove('active'));
    document.getElementById('view-' + m).classList.add('active');
    document.getElementById('tab-'  + m).classList.add('active');
    window.scrollTo({{top:0, behavior:'smooth'}});
  }}
  function switchVar(vid) {{
    document.querySelectorAll('.vpane').forEach(p => p.classList.remove('vpane-active'));
    document.querySelectorAll('.vtab' ).forEach(t => t.classList.remove('vtab-active'));
    document.getElementById('vpane-' + vid).classList.add('vpane-active');
    document.getElementById('vtab-'  + vid).classList.add('vtab-active');
  }}
  function jumpSat(prn) {{
    switchMode('sat');
    setTimeout(() => {{
      const el = document.getElementById('sat-' + prn);
      if (el) el.scrollIntoView({{behavior:'smooth', block:'start'}});
    }}, 60);
  }}
  let _occPrn = '{first_prn}';
  let _occVar = '{VAR_DEFS[0]["vid"]}';
  function switchOccPrn(prn) {{
    document.querySelectorAll('.occ-prn-pane').forEach(p =>
      p.classList.remove('occ-prn-pane-active'));
    document.querySelectorAll('.occ-prn-btn').forEach(b =>
      b.classList.remove('occ-prn-active'));
    document.getElementById('opp-'  + prn).classList.add('occ-prn-pane-active');
    document.getElementById('oppb-' + prn).classList.add('occ-prn-active');
    _occPrn = prn;
    _showOccVar(_occPrn, _occVar);
  }}
  function switchOccVar(vid) {{
    document.querySelectorAll('.occ-var-btn').forEach(b =>
      b.classList.remove('occ-var-active'));
    document.getElementById('ovb-' + vid).classList.add('occ-var-active');
    _occVar = vid;
    _showOccVar(_occPrn, _occVar);
  }}
  function _showOccVar(prn, vid) {{
    const pane = document.getElementById('opp-' + prn);
    if (!pane) return;
    pane.querySelectorAll('.occ-var-pane').forEach(p =>
      p.classList.remove('occ-var-pane-active'));
    const t = document.getElementById('ovp-' + prn + '-' + vid);
    if (t) t.classList.add('occ-var-pane-active');
  }}
</script>
</body>
</html>"""

with open(OUT_HTML, 'w', encoding='utf-8') as f:
    f.write(html)

size_mb = os.path.getsize(OUT_HTML) / 1e6
n_tab1  = len(loaded_prns) * len(VAR_DEFS)
n_tab2  = len(sat_plots)
n_tab3  = total_rendered * len(VAR_DEFS)

print(f"\n✓  {OUT_HTML}  ({size_mb:.1f} MB)")
print(f"\n   Tab 1  By Variable    : {n_tab1:>5}  cards  ({len(loaded_prns)} PRNs × {len(VAR_DEFS)} vars)")
print(f"   Tab 2  By Satellite   : {n_tab2:>5}  large 5-panel plots")
print(f"   Tab 3  By Occultation : {n_tab3:>5}  cards  ({total_rendered} arcs × {len(VAR_DEFS)} vars)")
print(f"   Total images          : {n_tab1 + n_tab2 + n_tab3:>5}")
print(f"\n   Open in any browser — fully self-contained.")