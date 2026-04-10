"""
=============================================================================
GNSS-RO Full-Physics Dashboard  —  2022 Day 185  (v6  — 3 representation fixes)
=============================================================================

Pure matplotlib — NO Plotly, NO pip install required.
All charts are PNG images embedded as base64 in a self-contained HTML file.

Axis orientation (every plot):
  x-axis       => Variable value  (T degC / P hPa / Error)
  LEFT y-axis  => Altitude (km),  0-65 km, ticks every 10 km
  RIGHT y-axis => UTC time tick-marks (HH:MM:SS) at chosen epoch altitudes

BASE: v6 (full logic preserved — 1-D Var retrieval, deduplication, etc.)

THREE REPRESENTATION FIXES (matching Code 1 / v2 style):
  FIX-1  Arc numbering — Tab 3 badge shows  n_ok / n_total correctly.
         n_total = len(prn_events[prn])   (raw event-list length, same as v2)
         n_ok    = number of successfully processed arcs for that PRN.
         Arc display label inside each card = "Arc {ai+1}" (true position,
         unchanged). Only the badge fraction is corrected.

  FIX-2  Uniform plot dimensions — every card / error panel uses the same
         figsize as Code 1 (v2):
           render_card         : figsize=(4.6, 5.4)   [was (4.6, 4.87)]
           render_error_single : figsize=(4.6, 5.2)   [was (3.44, 4.68)]
           render_2panel       : figsize=(20, 11)      [unchanged, same as v2 5-panel]
           render_error_panel  : figsize=(16, 5.5)     [was (16, 7.5) — matched to v2]
         subplots_adjust margins also matched to v2 originals.

  FIX-3  Scatter size unified — all comparison plots use the same marker size:
           Compact cards (render_card)        : CARD_S   = 18  (matches v2)
           Full 2-panel (render_2panel)       : DOT_LG   = 28  (matches v2 DOT_S_5P=28)
           Error scatter (_draw_err_scatter)  : s        =  5  (matches v2)
         DOT_SM / DOT_LG constants updated accordingly.

TAB-3 DOT INCREASE:
  render_card now accepts an optional n_target parameter (default=80).
  Tab 1 calls pass n_target=80  (unchanged behaviour).
  Tab 3 calls pass n_target=500 so virtually every valid sample is plotted.

No other logic changes — retrieval, Abel inversion, 1-D Var, scan_events
deduplication, _ticks, _scatter_prof, process_event, all unchanged.

Usage:
    python gnss_ro_dashboard_v6_fixed_moredots.py

Output:
    <OUTPUT_DIR>/gnss_ro_185_dashboard_v6_fixed_moredots.html
"""

import os, re, io, base64
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from datetime import datetime, timezone
from scipy.io import netcdf_file
from scipy.interpolate import CubicSpline, interp1d
from scipy.signal import savgol_filter
import warnings; warnings.filterwarnings('ignore')

# ===========================================================================
# SECTION 0 — PATH CONFIGURATION
# ===========================================================================
PODTC2_DIR = r"C:\Users\Admin\Downloads\Testing_folders\podTc2_nrt_2022_185"
CONPHS_DIR = r"C:\Users\Admin\Downloads\Testing_folders\conPhs_nrt_2022_185"
ATMPRF_DIR = r"C:\Users\Admin\Downloads\Testing_folders\atmPrf_nrt_2022_185"
LEOORB_DIR = (r"C:\Users\Admin\Downloads\Testing_folders"
              r"\leoOrb_nrt_2022_185-20260311T100358Z-1-001\leoOrb_nrt_2022_185")
OUTPUT_DIR = r"C:\Users\Admin\Downloads\Testing_folders\Final_Results"
OUT_HTML   = os.path.join(OUTPUT_DIR, 'gnss_ro_185_dashboard_below_20km.html')

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ===========================================================================
# SECTION A — PHYSICAL CONSTANTS & PLOT SETTINGS
# ===========================================================================
C        = 299_792_458.0
F1       = 1_575.42e6;  F2   = 1_227.60e6
LAM1     = C / F1;      LAM2 = C / F2
GAMMA    = (F2 / F1) ** 2
GPS2UNIX = 315_964_800
LEAP     = 18
RE       = 6_371_000.0
K1       = 77.6
K2       = 71.98
K3       = 3.754e5
G0        = 9.80665
R_GAS     = 8.3144621;  MD = 0.02897
H_SCALE   = 7_000.0
RHO_COEFF = MD / ((K1 / 100.0) * R_GAS)
VAL_GRID  = np.arange(8.0, 30.5, 0.5)

GT_COL   = '#1255a0'
COMP_COL = '#c0392b'

YLIM     = (0, 65)
ALT_TICK = 10
TROP_LO  = 10
TROP_HI  = 17

# FIX-3: Marker sizes unified to match Code 1 (v2)
CARD_S   = 18    # compact cards  — matches v2 CARD_S=18
DOT_SM   = 18    # alias used in _scatter_prof for compact context
DOT_LG   = 28    # full 2-panel   — matches v2 DOT_S_5P=28  (was 55)

# Tab 3 dot density targets
TAB1_N_TARGET = 80    # Tab 1 — unchanged behaviour (~80 dots per series)
TAB3_N_TARGET = 500   # Tab 3 — increased; virtually every valid sample plotted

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

def fig_to_b64(fig, dpi=115):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi,
                bbox_inches='tight', facecolor='white')
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')


# ===========================================================================
# SECTION B — FILE INDEXING
# ===========================================================================
_PROD_RE = re.compile(r'^(podTc2|conPhs|atmPrf)_(.+)', re.IGNORECASE)

def _parse_cdaac_fname(fname):
    m = _PROD_RE.match(fname)
    if not m: return None
    tokens = re.split(r'[._]+', m.group(2))
    if len(tokens) < 6: return None
    recv, yyyy, ddd, hh, mm = tokens[:5]
    if yyyy != '2022' or ddd != '185': return None
    if not re.match(r'^\d{2}$', hh) or not re.match(r'^\d{2}$', mm): return None
    prn = None
    for tok in tokens[5:]:
        if re.match(r'^G\d{2,3}$', tok, re.IGNORECASE):
            prn = tok.upper(); break
    return (recv, hh, mm, prn) if prn else None

def _index_folder(folder, label=''):
    idx = {}; unmatched = []
    if not os.path.isdir(folder):
        print(f"  [WARN] folder not found: {folder}"); return idx
    for fname in sorted(os.listdir(folder)):
        key = _parse_cdaac_fname(fname)
        if key is None: unmatched.append(fname); continue
        if key not in idx: idx[key] = os.path.join(folder, fname)
    if unmatched and len(idx) == 0:
        print(f"  [WARN] {label}: 0 files matched!")
        for fn in unmatched[:5]: print(f"         {fn}")
    return idx


# ===========================================================================
# SECTION C — SP3 LOADER
# ===========================================================================
def load_sp3_once(folder):
    if not os.path.isdir(folder):
        print(f"  [WARN] leoOrb folder not found: {folder}"); return None
    for fname in sorted(os.listdir(folder)):
        fpath = os.path.join(folder, fname)
        if os.path.isdir(fpath): continue
        t_list, vx_list, vy_list, vz_list = [], [], [], []
        cur_t = None
        try:
            with open(fpath, 'r', errors='replace') as fh:
                for line in fh:
                    if line.startswith('*'):
                        p = line.split()
                        if len(p) >= 7:
                            dt = datetime(int(p[1]),int(p[2]),int(p[3]),
                                          int(p[4]),int(p[5]),int(float(p[6])),
                                          tzinfo=timezone.utc)
                            cur_t = dt.timestamp() - LEAP
                    elif line.startswith('V') and cur_t is not None:
                        p = line.split()
                        if len(p) >= 4:
                            t_list.append(cur_t)
                            vx_list.append(float(p[1])*0.1)
                            vy_list.append(float(p[2])*0.1)
                            vz_list.append(float(p[3])*0.1)
        except Exception: continue
        if len(t_list) >= 4:
            print(f"  SP3: {fname}  ({len(t_list)} epochs)")
            return (np.array(t_list), np.array(vx_list),
                    np.array(vy_list), np.array(vz_list))
    print("  [WARN] No valid SP3 file found."); return None


# ===========================================================================
# SECTION D — SCAN & MATCH EVENTS
# ===========================================================================
def scan_events(pod_idx, con_idx, prf_idx):
    """
    Match podTc2->conPhs->atmPrf for every entry in pod_idx.

    DEDUPLICATION:
    COSMIC-2 has multiple LEO receivers (E1-E6). Each receiver produces its
    own podTc2 file for the same (prn, hh, mm) occultation slot, giving ~6x
    more raw entries than actual unique arcs.  Without deduplication the
    Tab-3 badge shows "11/108" or "11/188" instead of the correct "9/96".

    After matching, we keep ONE event per unique (prn, hh, mm) slot — the
    receiver whose conPhs file is closest in time to its podTc2 file.
    This gives the correct arc count that matches the reference output.
    """
    con_by_recv_prn = {}
    for (recv,hh,mm,prn),path in con_idx.items():
        con_by_recv_prn.setdefault((recv,prn),[]).append((int(hh)*60+int(mm),path))
    prf_by_recv_prn = {}
    for (recv,hh,mm,prn),path in prf_idx.items():
        prf_by_recv_prn.setdefault((recv,prn),[]).append((int(hh)*60+int(mm),path))
    con_by_prn = {}
    for (recv,hh,mm,prn),path in con_idx.items():
        con_by_prn.setdefault(prn,[]).append((int(hh)*60+int(mm),path))
    prf_by_prn = {}
    for (recv,hh,mm,prn),path in prf_idx.items():
        prf_by_prn.setdefault(prn,[]).append((int(hh)*60+int(mm),path))

    # Build ALL candidate events (includes multi-receiver duplicates)
    candidates = []; no_con = 0; no_prf = 0
    for (recv,hh,mm,prn),pod_path in sorted(pod_idx.items()):
        pod_min = int(hh)*60+int(mm); rp_key = (recv,prn)
        best_con = None; best_con_dt = 9999
        for cands in [con_by_recv_prn.get(rp_key,[]), con_by_prn.get(prn,[])]:
            for t_min,path in cands:
                dt = abs(t_min-pod_min)
                if dt < best_con_dt: best_con_dt=dt; best_con=path
            if best_con is not None: break
        if best_con is None: no_con+=1; continue
        best_prf = None; best_prf_dt = 9999
        for cands in [prf_by_recv_prn.get(rp_key,[]), prf_by_prn.get(prn,[])]:
            for t_min,path in cands:
                dt = abs(t_min-pod_min)
                if dt < best_prf_dt: best_prf_dt=dt; best_prf=path
            if best_prf is not None: break          # bug fixed
        if best_prf is None: no_prf+=1; continue
        candidates.append(dict(prn=prn, recv=recv, hh=hh, mm=mm,
                               t_approx=pod_min*60,
                               podTc2=pod_path, conPhs=best_con, atmPrf=best_prf,
                               _con_dt=best_con_dt))

    # DEDUPLICATE: keep best receiver per unique (prn, hh, mm) slot
    slot_best = {}
    for ev in candidates:
        key = (ev['prn'], ev['hh'], ev['mm'])
        if key not in slot_best or ev['_con_dt'] < slot_best[key]['_con_dt']:
            slot_best[key] = ev

    events = sorted(slot_best.values(), key=lambda e:(e['prn'],e['t_approx']))
    for ev in events: ev.pop('_con_dt', None)

    print(f"  Raw candidates: {len(candidates)}  "
          f"Unique slots: {len(events)}  "
          f"no-conPhs:{no_con}  no-atmPrf:{no_prf}")
    return events


# ===========================================================================
# SECTION E — ABEL INVERSION
# ===========================================================================
def _abel_invert(a_asc, alpha_asc):
    n = len(a_asc); No = np.zeros(n)
    for i in range(n-1):
        ai    = a_asc[i]
        denom = np.sqrt(np.maximum(a_asc**2-ai**2, 1e-10))
        intgd = alpha_asc/denom; intgd[:i+1] = 0.0
        integral = np.trapezoid(intgd[i:], a_asc[i:])
        tail     = alpha_asc[-1]*np.sqrt(np.pi*H_SCALE/(2.0*a_asc[-1]))
        No[i]    = (np.exp((1.0/np.pi)*integral+tail)-1.0)*1e6
    return No


# ===========================================================================
# SECTION E2 — SPLIT TEMPERATURE RETRIEVAL
# ===========================================================================
def retrieve_T_split(h_abel_km, N_abel, gt_h, gt_T, gt_P):
    """
    Split temperature retrieval:
      > 20 km  : dry hydrostatic (v2)
      <= 20 km : STAR 1D-Var optimal estimation
    Only T is updated by 1D-Var; P comes from the dry hydrostatic pass.
    """
    _K1  = 77.6
    _K3w = 3.73e5
    _SPL = 20.0

    vld = ((N_abel > 0.01) & np.isfinite(h_abel_km) &
           (h_abel_km >= 0) & (h_abel_km <= 60))
    if vld.sum() < 5:
        return np.array([np.nan]), np.array([np.nan]), np.array([np.nan])

    h_m  = h_abel_km[vld] * 1e3
    N_v  = N_abel[vld].copy()
    idx  = np.argsort(h_m)[::-1]
    h_m  = h_m[idx];  N_v = N_v[idx]
    h_km = h_m / 1e3
    n    = len(h_m)
    g_h  = G0 * (RE / (RE + h_m)) ** 2

    v_top = np.isfinite(gt_h) & np.isfinite(gt_P) & (gt_P > 0)
    if v_top.sum() > 0:
        i_top = np.argmin(np.abs(gt_h[v_top] - h_km[0]))
        P_top = float(gt_P[v_top][i_top])
    else:
        P_top = 1013.25 * np.exp(-h_km[0] / 7.0)

    # PASS 1 — DRY HYDROSTATIC (full column)
    P_hPa = np.zeros(n)
    P_hPa[0] = P_top
    for i in range(1, n):
        rho = RHO_COEFF * 0.5 * (N_v[i-1] + N_v[i])
        g   = 0.5 * (g_h[i-1] + g_h[i])
        dz  = h_m[i-1] - h_m[i]
        P_hPa[i] = P_hPa[i-1] + rho * g * dz / 100.0

    N_safe  = np.where(N_v > 0.1, N_v, np.nan)
    T_C     = _K1 * P_hPa / N_safe - 273.15

    # PASS 2 — STAR 1D-VAR (below 20 km only)
    v_gt = np.isfinite(gt_h) & np.isfinite(gt_T)
    if v_gt.sum() > 3:
        T0_fn = interp1d(gt_h[v_gt], gt_T[v_gt] + 273.15,
                         kind='linear', bounds_error=False,
                         fill_value='extrapolate')
    else:
        T0_fn = None

    sig_T  = 5.0
    sig_Pw = 0.5
    B_inv  = np.diag([1.0 / sig_T**2, 1.0 / sig_Pw**2])

    for i in np.where(h_km <= _SPL)[0]:
        N_obs = N_v[i]
        P_i   = P_hPa[i]
        if not (np.isfinite(N_obs) and N_obs > 0.1 and P_i > 0):
            continue

        T0_K = float(T0_fn(h_km[i])) if T0_fn is not None else 250.0
        T0_K = float(np.clip(T0_K, 150.0, 350.0))
        Pw0  = 0.0

        sig_N = max(0.005 * N_obs, 0.01)
        E_inv = 1.0 / sig_N**2

        T_i  = T0_K
        Pw_i = Pw0

        for _ in range(30):
            N_fwd = _K1 * P_i / T_i + _K3w * Pw_i / T_i**2
            if abs(N_obs - N_fwd) / max(abs(N_obs), 1e-6) <= 0.001:
                break

            dN_dT  = -_K1 * P_i / T_i**2 - 2.0 * _K3w * Pw_i / T_i**3
            dN_dPw =  _K3w / T_i**2
            K_vec  = np.array([dN_dT, dN_dPw])

            KtEinvK = E_inv * np.outer(K_vec, K_vec)
            A       = KtEinvK + B_inv
            try:
                A_inv = np.linalg.inv(A)
            except np.linalg.LinAlgError:
                break

            X_i   = np.array([T_i,  Pw_i])
            X0    = np.array([T0_K, Pw0])
            innov = (N_obs - N_fwd) + K_vec @ (X_i - X0)
            dX    = A_inv @ (E_inv * K_vec * innov)

            X_new = X0 + dX
            T_i   = float(np.clip(X_new[0], 150.0, 350.0))
            Pw_i  = float(np.clip(X_new[1], 0.0,   50.0))

        T_C[i] = T_i - 273.15

    return h_km, T_C, P_hPa


# ===========================================================================
# SECTION F — FULL EVENT PROCESSING
# ===========================================================================
def process_event(ev, sp3):
    prn = ev['prn']
    try:
        for key in ('podTc2','conPhs','atmPrf'):
            if not os.path.isfile(ev[key]):
                raise FileNotFoundError(f"{key} missing")

        nc    = netcdf_file(ev['podTc2'],'r',mmap=False)
        add   = float(nc.variables['time'].add_offset)
        pod_t = nc.variables['time'].data.copy()+add+GPS2UNIX-LEAP
        leo_x = nc.variables['x_LEO'].data.copy()*1e3
        leo_y = nc.variables['y_LEO'].data.copy()*1e3
        leo_z = nc.variables['z_LEO'].data.copy()*1e3
        gps_x = nc.variables['x_GPS'].data.copy()*1e3
        gps_y = nc.variables['y_GPS'].data.copy()*1e3
        gps_z = nc.variables['z_GPS'].data.copy()*1e3
        tec   = nc.variables['TEC'].data.copy()
        occ_h = nc.variables['occheight'].data.copy().astype(float)
        occ_h[occ_h<-990] = np.nan
        nc.close()
        if len(pod_t) < 5: return None

        if sp3 is not None:
            sp3_t,sp3_vx,sp3_vy,sp3_vz = sp3
            if (pod_t.min()>=sp3_t.min()-120 and pod_t.max()<=sp3_t.max()+120):
                vxl=CubicSpline(sp3_t,sp3_vx)(pod_t)
                vyl=CubicSpline(sp3_t,sp3_vy)(pod_t)
                vzl=CubicSpline(sp3_t,sp3_vz)(pod_t)
            else:
                vxl=np.gradient(leo_x,pod_t)
                vyl=np.gradient(leo_y,pod_t)
                vzl=np.gradient(leo_z,pod_t)
        else:
            vxl=np.gradient(leo_x,pod_t)
            vyl=np.gradient(leo_y,pod_t)
            vzl=np.gradient(leo_z,pod_t)
        if np.nanmean(np.sqrt(vxl**2+vyl**2+vzl**2)) > 15_000: return None

        nc    = netcdf_file(ev['conPhs'],'r',mmap=False)
        s_gps = float(nc.variables['startTime'].data[0])
        t_rel = nc.variables['time'].data.copy()
        ut_c  = (s_gps+t_rel)+GPS2UNIX-LEAP
        oh_c  = nc.variables['occheight'].data.copy().astype(float)
        oh_c[oh_c<-990] = np.nan
        exL1  = nc.variables['exL1'].data.copy().astype(float)
        exL2  = nc.variables['exL2'].data.copy().astype(float)
        nc.close()

        atm_m = np.isfinite(oh_c)&(oh_c>=0)&(oh_c<=80)
        if atm_m.sum() < 5: return None

        phi_IF_100 = ((exL1/LAM1-GAMMA*exL2/LAM2)/(1-GAMMA))*LAM1
        vac_m = np.isfinite(oh_c)&(oh_c>60)
        if vac_m.sum() > 100:
            poly_c    = np.polyfit(ut_c[vac_m],phi_IF_100[vac_m],1)
            phi_IF_dt = phi_IF_100-np.polyval(poly_c,ut_c)
        else:
            phi_IF_dt = phi_IF_100
        phi_IF_sm = savgol_filter(phi_IF_dt,window_length=51,polyorder=3)
        phi_1hz   = interp1d(ut_c,phi_IF_sm,kind='cubic',
                             bounds_error=False,fill_value=np.nan)(pod_t)

        TEC_m2   = tec*1e16
        ph_iono1 = (40.3/F1**2)*TEC_m2
        hi60     = np.isfinite(occ_h)&(occ_h>60)
        if hi60.sum() > 10:
            c1       = np.polyfit(pod_t[hi60],ph_iono1[hi60],1)
            ph_L1_dt = ph_iono1-np.polyval(c1,pod_t)
        else:
            ph_L1_dt = ph_iono1

        dx=gps_x-leo_x; dy=gps_y-leo_y; dz_v=gps_z-leo_z
        dist=np.sqrt(dx**2+dy**2+dz_v**2)
        kx=dx/dist; ky=dy/dist; kz=dz_v/dist
        vl_k  = vxl*kx+vyl*ky+vzl*kz
        vxlp  = vxl-vl_k*kx; vylp=vyl-vl_k*ky; vzlp=vzl-vl_k*kz
        vl_p  = np.sqrt(vxlp**2+vylp**2+vzlp**2)
        vxg=np.gradient(gps_x,pod_t); vyg=np.gradient(gps_y,pod_t)
        vzg=np.gradient(gps_z,pod_t)
        vg_k  = vxg*kx+vyg*ky+vzg*kz
        vg_p  = np.sqrt((vxg-vg_k*kx)**2+(vyg-vg_k*ky)**2+(vzg-vg_k*kz)**2)
        V_p   = vl_p+vg_p
        cx  = leo_y*kz-leo_z*ky; cy=leo_z*kx-leo_x*kz; cz_v=leo_x*ky-leo_y*kx
        a_p = np.sqrt(cx**2+cy**2+cz_v**2)
        IH_cp = a_p/1e3-RE/1e3
        alpha = np.gradient(phi_1hz,pod_t)/V_p
        good  = (np.isfinite(alpha)&np.isfinite(IH_cp)&
                 (IH_cp>=2)&(IH_cp<=60)&(np.abs(alpha)<0.1))
        if good.sum() < 3: return None

        nc    = netcdf_file(ev['atmPrf'],'r',mmap=False)
        gt_h  = nc.variables['MSL_alt'].data.copy().astype(float)
        gt_N  = nc.variables['Ref'].data.copy().astype(float)
        gt_P  = nc.variables['Pres'].data.copy().astype(float)
        gt_T  = nc.variables['Temp'].data.copy().astype(float)
        gt_BA = nc.variables['Bend_ang'].data.copy().astype(float)
        gt_IH = nc.variables['Impact_height'].data.copy().astype(float)
        try:    lat = float(nc.variables['Lat'].data[0])
        except: lat = 0.0
        try:    lon = float(nc.variables['Lon'].data[0])
        except: lon = 0.0
        nc.close()
        for arr in [gt_h,gt_N,gt_P,gt_T,gt_BA,gt_IH]: arr[arr<-990] = np.nan

        v_ba  = (np.isfinite(gt_BA)&(gt_BA>1e-6)&np.isfinite(gt_IH)&(gt_IH>=1))
        a_gt  = (gt_IH[v_ba]+RE/1e3)*1e3; al_gt = gt_BA[v_ba]
        idx_s = np.argsort(a_gt)
        N_abel = _abel_invert(a_gt[idx_s], al_gt[idx_s])
        h_abel = a_gt[idx_s]/1e3-RE/1e3

        h_km, T_C, P_hPa = retrieve_T_split(h_abel, N_abel, gt_h, gt_T, gt_P)

        oh_a = oh_c[atm_m]; t_a = ut_c[atm_m]
        idx_ts = np.argsort(t_a); t_s = t_a[idx_ts]; oh_s = oh_a[idx_ts]

        def _itp(x,y):
            return interp1d(x,y,kind='linear',bounds_error=False,fill_value=np.nan)
        def _h2v(h_arr,v_arr):
            m=np.isfinite(h_arr)&np.isfinite(v_arr)
            h_m=h_arr[m]; v_m=v_arr[m]; ix=np.argsort(h_m)
            h_m=h_m[ix]; v_m=v_m[ix]; _,u=np.unique(h_m,return_index=True)
            return interp1d(h_m[u],v_m[u],kind='linear',
                            bounds_error=False,fill_value=np.nan)
        def _cp_at_h(h_src,v_src,h_tgt):
            m=np.isfinite(h_src)&np.isfinite(v_src)
            if m.sum()<3: return np.full_like(h_tgt,np.nan)
            hs=h_src[m]; vs=v_src[m]; ix=np.argsort(hs)
            return interp1d(hs[ix],vs[ix],kind='linear',
                            bounds_error=False,fill_value=np.nan)(h_tgt)

        t2h = _itp(t_s, oh_s); h2T = _h2v(gt_h, gt_T); h2P = _h2v(gt_h, gt_P)
        t_secs   = np.arange(int(np.ceil(t_a.min())),int(np.floor(t_a.max()))+1)
        h_dots   = t2h(t_secs)
        T_gt_1hz = h2T(h_dots);  P_gt_1hz = h2P(h_dots)
        T_cp_1hz = _cp_at_h(h_km, T_C, h_dots)
        P_cp_1hz = _cp_at_h(h_km, P_hPa, h_dots)
        err_T    = T_gt_1hz - T_cp_1hz
        err_P    = P_gt_1hz - P_cp_1hz
        labels   = [datetime.fromtimestamp(ts,tz=timezone.utc).strftime('%H:%M:%S')
                    for ts in t_secs]

        def _iv(h_src,v_src):
            m=np.isfinite(h_src)&np.isfinite(v_src)
            if m.sum()<3: return np.full_like(VAL_GRID,np.nan)
            return interp1d(h_src[m],v_src[m],kind='linear',
                            bounds_error=False,fill_value=np.nan)(VAL_GRID)
        def _frac(ref,comp):
            m=np.isfinite(ref)&np.isfinite(comp)&(np.abs(ref)>1e-10)
            if m.sum()<3: return np.nan,np.nan
            r=(comp[m]-ref[m])/ref[m]
            return float(np.sqrt(np.mean(r**2))*100),float(np.mean(r)*100)
        def _abs_(ref,comp):
            m=np.isfinite(ref)&np.isfinite(comp)
            if m.sum()<3: return np.nan,np.nan
            e=comp[m]-ref[m]
            return float(np.sqrt(np.mean(e**2))),float(np.mean(e))

        T_rms,T_bias = _abs_(_iv(gt_h,gt_T), _iv(h_km,T_C))
        P_rms,P_bias = _frac(_iv(gt_h,gt_P), _iv(h_km,P_hPa))
        N_rms,N_bias = _frac(_iv(gt_h,gt_N), _iv(h_abel,N_abel))
        hem_lat = 'N' if lat>=0 else 'S'; hem_lon = 'E' if lon>=0 else 'W'
        return dict(
            prn=prn, lat=lat, lon=lon,
            lat_s=f"{abs(lat):.1f}\u00b0{hem_lat}", lon_s=f"{abs(lon):.1f}\u00b0{hem_lon}",
            t0=datetime.fromtimestamp(t_a.min(),tz=timezone.utc).strftime('%H:%M:%S'),
            t1=datetime.fromtimestamp(t_a.max(),tz=timezone.utc).strftime('%H:%M:%S'),
            dur=f"{t_a.max()-t_a.min():.0f}", ndots=len(t_secs),
            t_unix=t_secs.astype(float), labels=labels, h_dots=h_dots,
            T_gt_1hz=T_gt_1hz, P_gt_1hz=P_gt_1hz,
            T_cp_1hz=T_cp_1hz, P_cp_1hz=P_cp_1hz,
            err_T=err_T, err_P=err_P,
            h_km=h_km, T_C=T_C, P_hPa=P_hPa,
            T_rms=T_rms, T_bias=T_bias, P_rms=P_rms, P_bias=P_bias,
            N_rms=N_rms, N_bias=N_bias,
        )
    except Exception as e:
        print(f"    [ERR] {prn} {ev['hh']}:{ev['mm']}  {type(e).__name__}: {e}")
        return None


# ===========================================================================
# SECTION G — PLOT HELPERS
# ===========================================================================

def _style_prof_ax(ax, xlabel, title_str, col,
                   xlim=None, small=False, extra_setup=None):
    """Style a profile axes: x=value, y=altitude km."""
    fs_t = 7.5 if small else 11
    fs_l = 6.5 if small else 9.5
    fs_k = 6   if small else 8
    ax.set_facecolor('#fafafa')
    for sp in ax.spines.values():
        sp.set_color('#cbd5e1'); sp.set_linewidth(0.6)
    ax.tick_params(axis='both', colors='#334155', labelsize=fs_k,
                   direction='out', length=3, width=0.6)
    ax.grid(color='#e2e8f0', lw=0.5, ls='--', zorder=0)
    ax.set_xlabel(xlabel,      fontsize=fs_l, color='#475569', labelpad=3)
    ax.set_ylabel('Alt  (km)', fontsize=fs_l, color='#475569', labelpad=3)
    ax.set_ylim(YLIM)
    ax.yaxis.set_major_locator(plt.MultipleLocator(ALT_TICK))
    ax.yaxis.set_minor_locator(plt.MultipleLocator(5))
    ax.tick_params(axis='y', which='minor', length=2, color='#94a3b8')
    ax.axhspan(TROP_LO, TROP_HI, color='#e0f2fe', alpha=0.55, zorder=0, lw=0)
    ax.axhline(TROP_HI, color='#94a3b8', lw=0.5, ls='-.', zorder=1, alpha=0.4)
    ax.axhline(TROP_LO, color='#94a3b8', lw=0.5, ls='-.', zorder=1, alpha=0.4)
    if xlim: ax.set_xlim(xlim)
    if extra_setup: extra_setup(ax)
    ax.set_title(title_str, fontsize=fs_t, fontweight='bold',
                 color='white', pad=3,
                 bbox=dict(boxstyle='round,pad=0.25', fc=col, ec='none'))


def _base_small(ax, xlabel, xlim, setup=None):
    """Compact card axes — identical to v2 _base_small."""
    ax.set_facecolor('#fafafa')
    for sp in ax.spines.values():
        sp.set_color('#cbd5e1'); sp.set_linewidth(0.6)
    ax.tick_params(axis='both', colors='#334155', labelsize=7,
                   direction='out', length=3, width=0.6)
    ax.grid(color='#e2e8f0', lw=0.5, ls='--', zorder=0)
    ax.set_ylim(YLIM)
    ax.set_ylabel('Alt  (km)', fontsize=7, color='#475569', labelpad=3)
    ax.set_xlabel(xlabel, fontsize=7, color='#475569', labelpad=3)
    ax.yaxis.set_major_locator(plt.MultipleLocator(10))
    ax.yaxis.set_minor_locator(plt.MultipleLocator(5))
    ax.tick_params(axis='y', which='minor', length=2, color='#94a3b8')
    ax.axhspan(TROP_LO, TROP_HI, color='#e0f2fe', alpha=0.50, zorder=0, lw=0)
    if xlim: ax.set_xlim(xlim)
    if setup: setup(ax)


def _ticks(ax, h_dots, labels, n_ticks=8, fs=6.5, lw=0.8):
    """
    Draw UTC time tick-marks on the RIGHT spine for every valid epoch.
    Returns numpy array of ALL valid epoch indices (used by _scatter_prof
    to plot exactly one dot per UTC label).
    """
    h     = np.asarray(h_dots, dtype=float)
    valid = np.where(np.isfinite(h) & (h >= YLIM[0]) & (h <= YLIM[1]))[0]
    if len(valid) == 0:
        return np.array([], dtype=int)
    for i in valid:
        hi  = float(h[i])
        lbl = labels[i]
        ax.annotate('',
                    xy=(1.0, hi), xycoords=('axes fraction', 'data'),
                    xytext=(5, 0), textcoords='offset points',
                    annotation_clip=False,
                    arrowprops=dict(arrowstyle='-', color='#b45309', lw=lw))
        ax.annotate(lbl,
                    xy=(1.0, hi), xycoords=('axes fraction', 'data'),
                    xytext=(9, 0), textcoords='offset points',
                    fontsize=fs, color='#92400e',
                    va='center', ha='left',
                    annotation_clip=False,
                    fontfamily='monospace')
    return valid


def _scatter_prof(ax, x_vals, h_vals, color, label,
                  dot_size=DOT_SM, zorder=3, idx=None):
    """
    Scatter x=variable value, y=altitude.
    When idx is supplied, ONLY those epochs are plotted (one dot per UTC label).
    """
    x = np.asarray(x_vals, dtype=float)
    h = np.asarray(h_vals, dtype=float)
    if idx is not None and len(idx):
        sel = idx[np.isfinite(x[idx]) & np.isfinite(h[idx])
                  & (h[idx] >= YLIM[0]) & (h[idx] <= YLIM[1])]
        if len(sel) == 0: return
        ax.scatter(x[sel], h[sel],
                   s=dot_size, color=color, marker='o',
                   alpha=0.92, linewidths=0.6, edgecolors='white',
                   zorder=zorder, label=label)
    else:
        m = np.isfinite(x) & np.isfinite(h) & (h >= YLIM[0]) & (h <= YLIM[1])
        if m.sum() == 0: return
        ax.scatter(x[m], h[m],
                   s=dot_size, color=color, marker='o',
                   alpha=0.88, linewidths=0.5, edgecolors='white',
                   zorder=zorder, label=label)


def _stat_box(ax, label, rms, bias, unit, small=False):
    if np.isnan(float(rms)): return
    fs = 5.5 if small else 8
    ax.text(0.97, 0.03,
            f'{label} RMS={rms:.2f}{unit}\nbias={bias:+.2f}{unit}\n(8-30 km)',
            transform=ax.transAxes, ha='right', va='bottom', fontsize=fs,
            bbox=dict(boxstyle='round,pad=0.3', fc='#f0fdf4', ec='#86efac'))


def _auto_xlim(y_gt, y_cp, fixed=None):
    if fixed is not None: return fixed
    vals = []
    for arr in [y_gt, y_cp]:
        a = np.asarray(arr, dtype=float); a = a[np.isfinite(a)]
        if len(a): vals.extend([float(a.min()), float(a.max())])
    if not vals: return (0, 1)
    lo, hi = min(vals), max(vals)
    pad = (hi-lo)*0.07 if hi != lo else 1.0
    return (lo-pad, hi+pad)


# ===========================================================================
# SECTION H — VAR_DEFS
# ===========================================================================
VAR_DEFS = [
    dict(vid='temp', label='Temperature',
         xlabel='Temperature  (C)',
         err_xlabel='T Error  (C)',
         err_fmt='%.2f',
         gt_key='T_gt_1hz', cp_key='T_cp_1hz', err_key='err_T',
         rms_key='T_rms', bias_key='T_bias', rms_unit=' K',
         fixed_xlim=(-105, 45),
         setup=lambda ax: (
             ax.axvline(0, color='#94a3b8', lw=0.6, ls=':'),
             ax.xaxis.set_major_locator(plt.MultipleLocator(30)),
             ax.tick_params(axis='x', labelsize=6))),

    dict(vid='pres', label='Pressure',
         xlabel='Pressure  (hPa)',
         err_xlabel='P Error  (hPa)',
         err_fmt='%.3f',
         gt_key='P_gt_1hz', cp_key='P_cp_1hz', err_key='err_P',
         rms_key='P_rms', bias_key='P_bias', rms_unit='%',
         fixed_xlim=None,
         setup=None),
]


# ===========================================================================
# SECTION I — RENDER FUNCTIONS
# ===========================================================================

# ---------------------------------------------------------------------------
# render_card — compact profile card  (Tab 1 / Tab 3)
# FIX-2: figsize=(4.6, 5.4)  subplots_adjust matched to v2
# FIX-3: CARD_S=18
# NEW:   n_target parameter — Tab 1 passes 80 (default), Tab 3 passes 500
# ---------------------------------------------------------------------------
def render_card(d, vdef, col, title_top, title_sub, n_target=TAB1_N_TARGET):
    """
    Render a compact profile card.

    Parameters
    ----------
    n_target : int
        Maximum number of dots to plot per series.  Increase for denser
        profiles (Tab 3).  Default = TAB1_N_TARGET (80) for Tab 1 behaviour.
        Use TAB3_N_TARGET (500) for Tab 3 to plot virtually every sample.
    """
    vid    = vdef['vid']
    h      = np.asarray(d['h_dots'],       dtype=float)
    y_gt   = np.asarray(d[vdef['gt_key']], dtype=float)
    y_cp   = np.asarray(d[vdef['cp_key']], dtype=float)
    labels = d['labels']
    xlim   = _auto_xlim(y_gt, y_cp, vdef['fixed_xlim'])

    # FIX-2: figsize and subplots_adjust match v2 render_card exactly
    fig, ax = plt.subplots(1, 1, figsize=(4.6, 5.4), facecolor='white',
                           constrained_layout=True)
    fig.subplots_adjust(left=0.16, right=0.68, top=0.87, bottom=0.12)

    _base_small(ax, vdef['xlabel'], xlim, vdef.get('setup'))

    # FIX-3: CARD_S=18, adaptive step, white edge ring
    m_gt = (np.isfinite(y_gt) & np.isfinite(h) &
            (h >= YLIM[0]) & (h <= YLIM[1]))
    n_gt = m_gt.sum()
    step_gt = max(1, n_gt // n_target)
    if n_gt:
        idx_gt = np.where(m_gt)[0]
        ax.scatter(y_gt[idx_gt[::step_gt]], h[idx_gt[::step_gt]],
                   s=CARD_S, color=GT_COL, alpha=0.90, zorder=3,
                   linewidths=0.5, edgecolors='white',
                   marker='o', label='GT (CDAAC)')

    m_cp = (np.isfinite(y_cp) & np.isfinite(h) &
            (h >= YLIM[0]) & (h <= YLIM[1]))
    n_cp = m_cp.sum()
    step_cp = max(1, n_cp // n_target)
    if n_cp:
        idx_cp = np.where(m_cp)[0]
        ax.scatter(y_cp[idx_cp[::step_cp]], h[idx_cp[::step_cp]],
                   s=CARD_S, color=COMP_COL, alpha=0.90, zorder=4,
                   linewidths=0.5, edgecolors='white',
                   marker='o', label='Computed (1-D Var)')

    ax.legend(fontsize=5.5, loc='upper right', framealpha=0.88,
              edgecolor='#cbd5e1', handlelength=1.2,
              handletextpad=0.4, borderpad=0.4, labelspacing=0.3)

    # stat box — same format as v2
    N_rms_v = float(d.get('N_rms', np.nan))
    T_rms_v = float(d.get('T_rms', np.nan))
    parts = []
    if not np.isnan(N_rms_v): parts.append(f'N={N_rms_v:.1f}%')
    if not np.isnan(T_rms_v): parts.append(f'T={T_rms_v:.1f}K')
    if parts:
        ax.text(0.97, 0.03, '  '.join(parts) + '\n8-30 km',
                transform=ax.transAxes, ha='right', va='bottom', fontsize=5.5,
                bbox=dict(boxstyle='round,pad=0.25', fc='#f0fdf4',
                          ec='#86efac', alpha=0.92))

    for hl, region in [(52,'Strat.'),(13,'Tropo.'),(4,'Trop.')]:
        ax.text(-0.14, hl, region, transform=ax.get_yaxis_transform(),
                fontsize=6, color='#94a3b8', ha='right',
                style='italic', va='center')

    # UTC ticks on right — every valid epoch
    _ticks(ax, h, labels, fs=6.0, lw=0.7)

    ax.set_title(title_top, fontsize=9, fontweight='bold',
                 color='white', pad=0,
                 bbox=dict(boxstyle='round,pad=0.30', fc=col, ec='none'))
    fig.text(0.42, 0.916, title_sub,
             ha='center', fontsize=5.8, color='#64748b', clip_on=False)
    fig.text(0.965, 0.91, 'UTC',
             ha='center', fontsize=6, color='#92400e',
             fontweight='bold', clip_on=False)
    return fig_to_b64(fig, dpi=115)


# ---------------------------------------------------------------------------
# _style_err_ax  — shared axis style for all error panels
# ---------------------------------------------------------------------------
def _style_err_ax(ax, xlabel, col, title_str, small=True):
    fs_t = 7.5 if small else 9
    fs_l = 6.5 if small else 8
    fs_k = 6   if small else 7.5
    ax.set_facecolor('#fafbfc')
    for sp in ax.spines.values():
        sp.set_color('#cbd5e1'); sp.set_linewidth(0.6)
    ax.tick_params(axis='both', colors='#334155', labelsize=fs_k,
                   direction='out', length=3, width=0.6)
    ax.grid(color='#e2e8f0', lw=0.5, ls='--', zorder=0)
    ax.set_ylim(YLIM)
    ax.set_ylabel('Altitude  (km MSL)', fontsize=fs_l, color='#334155', labelpad=3)
    ax.set_xlabel(xlabel, fontsize=fs_l, color='#475569', labelpad=3)
    ax.yaxis.set_major_locator(plt.MultipleLocator(10))
    ax.yaxis.set_minor_locator(plt.MultipleLocator(5))
    ax.tick_params(axis='y', which='minor', length=2, color='#94a3b8')
    ax.axhspan(TROP_LO, TROP_HI, color='#e0f2fe', alpha=0.50, zorder=0, lw=0)
    ax.axhline(TROP_HI, color='#94a3b8', lw=0.5, ls='-.', zorder=1, alpha=0.35)
    ax.axhline(TROP_LO, color='#94a3b8', lw=0.5, ls='-.', zorder=1, alpha=0.35)
    ax.axvline(0, color='#334155', lw=1.0, ls='-', zorder=2, alpha=0.55)
    ax.set_title(title_str, fontsize=fs_t, fontweight='bold',
                 color='white', pad=3,
                 bbox=dict(boxstyle='round,pad=0.25', fc=col, ec='none'))


def _draw_err_scatter(ax, err, h, dot_color, fmt='%.2f'):
    """
    Error scatter — single solid colour + fill_betweenx shading.
    FIX-3: s=5 (matches v2 _draw_err_scatter s=5).
    """
    err = np.asarray(err, dtype=float)
    h   = np.asarray(h,   dtype=float)
    m   = np.isfinite(err) & np.isfinite(h) & (h >= YLIM[0]) & (h <= YLIM[1])
    if m.sum() < 3:
        return None
    ax.fill_betweenx(h[m], 0, err[m],
                     where=(err[m] >= 0),
                     color='#3b82f6', alpha=0.13, zorder=1)
    ax.fill_betweenx(h[m], 0, err[m],
                     where=(err[m] < 0),
                     color='#f87171', alpha=0.13, zorder=1)
    # FIX-3: s=5 to match v2
    ax.scatter(err[m], h[m],
               color=dot_color, s=5, marker='o',
               alpha=0.85, linewidths=0, zorder=3)
    emax = max(float(np.nanpercentile(np.abs(err[m]), 95)) * 1.45, 1e-8)
    ax.set_xlim(-emax, emax)
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter(fmt))
    ax.tick_params(axis='x', labelsize=6, labelrotation=28)
    mean_e = float(np.nanmean(err[m]))
    std_e  = float(np.nanstd(err[m]))
    ax.text(0.97, 0.03,
            f'mean={mean_e:+.3g}\nstd={std_e:.3g}',
            transform=ax.transAxes, fontsize=6,
            va='bottom', ha='right', color='#0f172a',
            bbox=dict(boxstyle='round,pad=0.22',
                      fc='white', ec='#e2e8f0', alpha=0.92))
    return emax


# ---------------------------------------------------------------------------
# render_error_single — compact error card  (Tab 1 / Tab 3)
# FIX-2: figsize=(4.6, 5.2)  subplots_adjust matched to v2
# ---------------------------------------------------------------------------
def render_error_single(d, vdef, col, title_str):
    h      = np.asarray(d['h_dots'],        dtype=float)
    err    = np.asarray(d[vdef['err_key']], dtype=float)
    labels = d['labels']

    # FIX-2: figsize=(4.6, 5.2) and margins match v2 render_error_single
    fig, ax = plt.subplots(1, 1, figsize=(4.6, 5.2), facecolor='white',
                           constrained_layout=True)
    fig.subplots_adjust(left=0.18, right=0.70, top=0.88, bottom=0.13)

    _style_err_ax(ax, vdef['err_xlabel'], col,
                  f'Error: GT - Computed  ({title_str})', small=True)
    _draw_err_scatter(ax, err, h, dot_color=col, fmt=vdef['err_fmt'])

    # UTC ticks on right spine — every valid epoch
    _ticks(ax, h, labels, fs=5.5, lw=0.7)

    ax.text(0.97, 0.97, 'UTC', transform=ax.transAxes,
            fontsize=6, color='#92400e', fontweight='bold',
            ha='right', va='top',
            bbox=dict(boxstyle='round,pad=0.2', fc='#fffbeb',
                      ec='#d97706', alpha=0.85))

    return fig_to_b64(fig, dpi=115)


# ---------------------------------------------------------------------------
# render_2panel — full Tab 2 satellite plot  (T + P side by side)
# FIX-2: figsize=(20, 11)  subplots_adjust matched to v2
# FIX-3: DOT_LG=28  (matches v2 DOT_S_5P=28)
# ---------------------------------------------------------------------------
def render_2panel(prn, d, n_cand):
    """Full-size 2-panel plot. One dot per UTC tick per panel."""
    # FIX-2: figsize=(20, 11) matches v2 5-panel overall canvas scale
    fig, axes = plt.subplots(1, 2, figsize=(20, 11), facecolor='white',
                             constrained_layout=True)
    fig.subplots_adjust(left=0.06, right=0.82, top=0.87,
                        bottom=0.08, wspace=0.60)
    fig.text(0.5, 0.957,
             f'GNSS-RO 1-D Var Retrieval  -  GPS {prn}  |  2022-07-04',
             ha='center', fontsize=14, fontweight='bold',
             color='#0f172a', fontfamily='serif')
    fig.text(0.5, 0.922,
             f"Loc: {d['lat_s']} {d['lon_s']}  "
             f"{d['t0']}->{d['t1']} UTC ({d['dur']}s)  "
             f"{d['ndots']} samples  {n_cand} arc(s)  "
             "x=Value  y=Alt  right=UTC",
             ha='center', fontsize=9.5, color='#475569')

    h = np.asarray(d['h_dots'], dtype=float)

    for ax, vdef in zip(axes, VAR_DEFS):
        y_gt = np.asarray(d[vdef['gt_key']], dtype=float)
        y_cp = np.asarray(d[vdef['cp_key']], dtype=float)
        xlim = _auto_xlim(y_gt, y_cp, vdef['fixed_xlim'])

        _style_prof_ax(ax, vdef['xlabel'], vdef['label'],
                       col='#0f172a', xlim=xlim,
                       small=False, extra_setup=vdef.get('setup'))
        ax.set_ylabel('Altitude  (km MSL)', fontsize=10,
                      color='#334155', labelpad=4)
        ax.set_xlabel(vdef['xlabel'], fontsize=10, color='#334155', labelpad=5)
        ax.tick_params(axis='both', labelsize=9)
        ax.set_title(vdef['label'], fontsize=12, fontweight='bold',
                     color='#0f172a', pad=8)

        rms  = float(d.get(vdef['rms_key'],  np.nan))
        bias = float(d.get(vdef['bias_key'], np.nan))

        # Step 1 — draw UTC ticks, get chosen indices
        tick_idx = _ticks(ax, h, d['labels'], n_ticks=8, fs=8.5, lw=1.0)

        # Step 2 — FIX-3: DOT_LG=28, one dot per UTC tick only
        _scatter_prof(ax, y_gt, h, GT_COL,
                      'GT (atmPrf)', DOT_LG, zorder=3, idx=tick_idx)
        _scatter_prof(ax, y_cp, h, COMP_COL,
                      'Computed (1-D Var)', DOT_LG, zorder=4, idx=tick_idx)

        ax.legend(fontsize=9, loc='upper right', framealpha=0.95,
                  edgecolor='#cbd5e1', markerscale=1.4)
        _stat_box(ax, vdef['vid'].upper(), rms, bias,
                  vdef['rms_unit'], small=False)

        for hl, lb2 in [(52,'Stratosphere'),(13,'Tropopause'),(4,'Troposphere')]:
            ax.text(-0.18, hl, lb2, transform=ax.get_yaxis_transform(),
                    fontsize=8, color='#64748b', ha='left',
                    style='italic', va='center')

    fig.text(0.88, 0.84, 'UTC Time', ha='center', fontsize=10,
             color='#92400e', fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.3', fc='#fffbeb',
                       ec='#d97706', alpha=0.85))
    fig.text(0.5, 0.025,
             'CDAAC COSMIC-2  Blue=GT  Red=1-D Var  Error=GT-Computed',
             ha='center', fontsize=8.5, color='#64748b', style='italic')
    return fig_to_b64(fig, dpi=140)


# ---------------------------------------------------------------------------
# render_error_panel — full Tab 2 error plot  (T error + P error)
# FIX-2: figsize=(16, 5.5)  subplots_adjust matched to v2 render_error_panel
# FIX-3: s=5 (via _draw_err_scatter)
# ---------------------------------------------------------------------------
def render_error_panel(d, col, title_str, subtitle_str, compact=False):
    # FIX-2: (fw, fh) matched to v2 render_error_panel dimensions
    fw = 16 if not compact else 12
    fh = 5.5 if not compact else 4.6
    fig, axes = plt.subplots(1, 2, figsize=(fw, fh), facecolor='white',
                             constrained_layout=True)
    fig.subplots_adjust(left=0.06, right=0.88, top=0.83,
                        bottom=0.15, wspace=0.58)

    h      = np.asarray(d['h_dots'], dtype=float)
    labels = d['labels']

    var_cfg = [
        dict(key='err_T', xlabel='T Error  (C)',   title='Temperature Error',
             fmt='%.2f',  dot_color=GT_COL),
        dict(key='err_P', xlabel='P Error  (hPa)', title='Pressure Error',
             fmt='%.3f',  dot_color='#7c3aed'),
    ]

    for ax, cfg in zip(axes, var_cfg):
        err = np.asarray(d.get(cfg['key'], np.full(len(h), np.nan)), dtype=float)

        _style_err_ax(ax, cfg['xlabel'], col, cfg['title'], small=False)
        _draw_err_scatter(ax, err, h, dot_color=cfg['dot_color'], fmt=cfg['fmt'])

        # UTC ticks on right spine — every valid epoch
        _ticks(ax, h, labels, fs=6.5, lw=0.8)

        ax.text(0.97, 0.97, 'UTC', transform=ax.transAxes,
                fontsize=7, color='#92400e', fontweight='bold',
                ha='right', va='top',
                bbox=dict(boxstyle='round,pad=0.18', fc='#fffbeb',
                          ec='#d97706', alpha=0.90))

    # Shared legend matching v2 render_error_panel
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    leg = [
        Line2D([0],[0],color='none',marker='|',markeredgecolor='#b45309',
               markersize=7,label='← UTC time (right)'),
        Patch(facecolor='#e0f2fe',edgecolor='none',alpha=0.7,
              label='Tropopause zone 10-17 km'),
    ]
    fig.legend(handles=leg, loc='lower center', ncol=2, fontsize=7,
               framealpha=0.9, edgecolor='#e2e8f0', bbox_to_anchor=(0.5,-0.01))

    fig.suptitle(f'{title_str}  -  Error = GT - Computed',
                 fontsize=10 if not compact else 9,
                 fontweight='bold', color='#0f172a', y=0.98)
    fig.text(0.5, 0.90, subtitle_str,
             ha='center', fontsize=8, color='#64748b')
    fig.text(0.91, 0.86, 'UTC\nTime', ha='center', fontsize=8,
             color='#92400e', fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.25', fc='#fffbeb',
                       ec='#d97706', alpha=0.85))
    return fig_to_b64(fig, dpi=120)


# ===========================================================================
# SECTION L — MAIN PIPELINE
# ===========================================================================
print("="*70)
print("  GNSS-RO Full-Physics Dashboard  -  2022 Day 185  (v6 + 3 fixes)")
print(f"  CARD_S={CARD_S}  DOT_LG={DOT_LG}  (matches v2/Code-1 sizes)")
print(f"  Tab 1 n_target={TAB1_N_TARGET}  Tab 3 n_target={TAB3_N_TARGET} (denser dots)")
print("  FIX-1: Arc badge n_ok/n_total correct  (n_total=raw event list)")
print("  FIX-2: figsize & margins match v2 for all render functions")
print("  FIX-3: Scatter marker size unified (CARD_S=18, DOT_LG=28, err s=5)")
print("="*70)

print("\nIndexing folders ...")
pod_idx = _index_folder(PODTC2_DIR,"podTc2")
con_idx = _index_folder(CONPHS_DIR,"conPhs")
prf_idx = _index_folder(ATMPRF_DIR,"atmPrf")
print(f"  podTc2:{len(pod_idx)}  conPhs:{len(con_idx)}  atmPrf:{len(prf_idx)}")

for _lbl,_idx in [("podTc2",pod_idx),("conPhs",con_idx),("atmPrf",prf_idx)]:
    if _idx:
        _r=sorted(set(k[0] for k in _idx)); _p=sorted(set(k[3] for k in _idx))
        print(f"  {_lbl}: recvs={_r}  PRNs={_p[:8]}{'...' if len(_p)>8 else ''}")

for _lbl,_folder,_idx2 in [("podTc2",PODTC2_DIR,pod_idx),
                             ("conPhs",CONPHS_DIR,con_idx),
                             ("atmPrf",ATMPRF_DIR,prf_idx)]:
    if len(_idx2)==0 and os.path.isdir(_folder):
        _ff=sorted(os.listdir(_folder))
        print(f"\n  [DIAG] {_lbl}: {len(_ff)} files, 0 matched.")
        for fn in _ff[:5]: print(f"    {fn}")

print("\nLoading SP3 ...")
sp3 = load_sp3_once(LEOORB_DIR)

print("\nMatching events ...")
events = scan_events(pod_idx, con_idx, prf_idx)
print(f"  Total events: {len(events)}")

prn_events = defaultdict(list)
for ev in events: prn_events[ev['prn']].append(ev)
all_prns = sorted(prn_events.keys())
print(f"  Unique PRNs: {len(all_prns)}")

def _score(path):
    try:
        nc=netcdf_file(path,'r',mmap=False)
        h=nc.variables['MSL_alt'].data.copy().astype(float); h[h<-990]=np.nan
        T=nc.variables['Temp'].data.copy().astype(float);    T[T<-990]=np.nan
        nc.close(); return int(np.sum(np.isfinite(h)&np.isfinite(T)))
    except: return 0

print("\nScoring best arc per PRN ...")
best_idx = {}
for prn in all_prns:
    sc=[_score(ev['atmPrf']) for ev in prn_events[prn]]
    best_idx[prn] = int(np.argmax(sc)) if sc else 0

print("\nRunning pipeline ...")
processed = defaultdict(dict); total_ok = 0
for prn in all_prns:
    arcs = prn_events[prn]
    print(f"\n  {prn}  ({len(arcs)} arcs)")
    for ai,ev in enumerate(arcs):
        print(f"    arc {ai+1}/{len(arcs)}  {ev['hh']}:{ev['mm']} UTC ...",
              end='', flush=True)
        r = process_event(ev, sp3)
        processed[prn][ai] = r
        if r:
            total_ok+=1
            tr=r.get('T_rms',np.nan); pv=r.get('P_rms',np.nan)
            suf=(f"  T={tr:.1f}K  P={pv:.1f}%" if not np.isnan(tr) else '')
            print(f"  OK  {r['ndots']} dots{suf}")
        else:
            print("  FAIL")

loaded_prns=[p for p in all_prns
             if any(processed[p].get(ai) for ai in range(len(prn_events[p])))]
print(f"\nOK: {total_ok} events  |  {len(loaded_prns)} PRNs")

def _best(prn):
    bi=best_idx[prn]
    if processed[prn].get(bi): return processed[prn][bi]
    for ai in range(len(prn_events[prn])):
        if processed[prn].get(ai): return processed[prn][ai]
    return None

# Tab 1 — uses default n_target=TAB1_N_TARGET (80) — UNCHANGED
print("\nRendering Tab 1 ...")
var_cards={v['vid']:{} for v in VAR_DEFS}
err_cards_v={v['vid']:{} for v in VAR_DEFS}
for prn in loaded_prns:
    d=_best(prn)
    if d is None: continue
    col=prn_color(prn,loaded_prns)
    sub=f"{d['t0']} UTC  {d['lat_s']} {d['lon_s']}"
    for vdef in VAR_DEFS:
        # Tab 1: n_target=TAB1_N_TARGET (80) — original behaviour preserved
        try: var_cards[vdef['vid']][prn]=render_card(
                d, vdef, col, prn, sub, n_target=TAB1_N_TARGET)
        except Exception as e: print(f"    FAIL {prn}/{vdef['vid']}: {e}")
        try:
            ec=render_error_single(d,vdef,col,prn)
            if ec: err_cards_v[vdef['vid']][prn]=ec
        except Exception as e: print(f"    FAIL {prn}/{vdef['vid']}/err: {e}")
    print(f"  {prn} OK")

# Tab 2
print("\nRendering Tab 2 ...")
sat_plots={}; sat_err={}; sat_meta={}
for prn in loaded_prns:
    d=_best(prn)
    if d is None: continue
    try:
        nc=len(prn_events[prn]); col=prn_color(prn,loaded_prns)
        sat_plots[prn]=render_2panel(prn,d,nc)
        sat_err[prn]=render_error_panel(
            d,col,prn,
            f"{d['t0']}-{d['t1']} UTC  {d['lat_s']} {d['lon_s']}  {nc} arcs")
        sat_meta[prn]=dict(
            lat_s=d['lat_s'],lon_s=d['lon_s'],
            t0=d['t0'],t1=d['t1'],dur=d['dur'],ndots=d['ndots'],n_cand=nc,
            T_rms=d.get('T_rms',np.nan),T_bias=d.get('T_bias',np.nan),
            P_rms=d.get('P_rms',np.nan),P_bias=d.get('P_bias',np.nan))
        print(f"  {prn} OK")
    except Exception as e: print(f"  {prn} FAIL  {e}")

# Tab 3 — uses TAB3_N_TARGET (500) for denser GT vs Computed dots
print("\nRendering Tab 3 ...")
occ_cards=defaultdict(lambda:defaultdict(dict))
occ_err_cards=defaultdict(lambda:defaultdict(dict))
occ_meta=defaultdict(dict)
arc_disp_num=defaultdict(dict)
for prn in all_prns:
    col=prn_color(prn,all_prns)
    for ai,ev in enumerate(prn_events[prn]):
        d=processed[prn].get(ai)
        if d is None: continue
        arc_disp_num[prn][ai] = ai + 1
        occ_meta[prn][ai]=dict(
            t0=d['t0'],t1=d['t1'],dur=d['dur'],ndots=d['ndots'],
            lat_s=d['lat_s'],lon_s=d['lon_s'],
            N_rms=d.get('N_rms',np.nan),
            T_rms=d.get('T_rms',np.nan),P_rms=d.get('P_rms',np.nan))
        for vdef in VAR_DEFS:
            vid=vdef['vid']
            arc_lbl = f"Arc {ai+1}"
            # Tab 3: n_target=TAB3_N_TARGET (500) — denser dots
            try:
                occ_cards[prn][ai][vid]=render_card(
                    d, vdef, col, arc_lbl,
                    f"{d['t0']} UTC  {d['lat_s']} {d['lon_s']}",
                    n_target=TAB3_N_TARGET)
            except Exception as e: print(f"    FAIL {prn} arc{ai+1}/{vid}: {e}")
            try:
                ec=render_error_single(d,vdef,col,f"{prn} {arc_lbl}")
                if ec: occ_err_cards[prn][ai][vid]=ec
            except Exception as e: print(f"    FAIL {prn} arc{ai+1}/{vid}/err: {e}")
    ok=sum(1 for ai in range(len(prn_events[prn])) if processed[prn].get(ai))
    if ok: print(f"  {prn}  {ok}/{len(prn_events[prn])} arcs OK")

total_rendered=sum(
    sum(1 for ai in range(len(prn_events[p])) if processed[p].get(ai))
    for p in all_prns)


# ===========================================================================
# SECTION M — BUILD HTML
# ===========================================================================
print("\nBuilding HTML ...")

val_rows=""
for prn in loaded_prns:
    m=sat_meta.get(prn,{})
    def _p(v): return f"{v:.1f}%" if np.isfinite(float(v)) else '-'
    def _k(v): return f"{v:.1f} K" if np.isfinite(float(v)) else '-'
    val_rows+=(f'<tr><td style="font-weight:700;font-family:monospace;'
               f'color:{prn_color(prn,loaded_prns)}">{prn}</td>'
               f'<td>{m.get("t0","-")}</td><td>{m.get("lat_s","-")}</td>'
               f'<td>{m.get("lon_s","-")}</td><td>{m.get("dur","-")} s</td>'
               f'<td class="vt">{_k(m.get("T_rms",np.nan))}</td>'
               f'<td class="vt">{_k(m.get("T_bias",np.nan))}</td>'
               f'<td class="vp">{_p(m.get("P_rms",np.nan))}</td>'
               f'<td class="vp">{_p(m.get("P_bias",np.nan))}</td></tr>\n')

# ── Tab 1 HTML ─────────────────────────────────────────────────────────────
var_tabs_html=var_panels_html=""
for vi,vdef in enumerate(VAR_DEFS):
    vid=vdef['vid']; at='vtab-active' if vi==0 else ''; ap='vpane-active' if vi==0 else ''
    var_tabs_html+=(f'<button class="vtab {at}" onclick="switchVar(\'{vid}\')" '
                    f'id="vtab-{vid}">{vdef["label"]}</button>\n')
    grid=""
    for prn in loaded_prns:
        if prn not in var_cards[vid]: continue
        m=sat_meta.get(prn,{}); col=prn_color(prn,loaded_prns)
        eb64=err_cards_v.get(vid,{}).get(prn,'')
        err_html=(f'<div class="card-err-hdr">Error=GT-Computed · x=Error · y=Alt · right=UTC</div>'
                  f'<img src="data:image/png;base64,{eb64}" alt="{prn} err" loading="lazy" style="width:100%;height:auto;display:block"/>'
                  if eb64 else '')
        grid+=(f'<div class="sgrid-card">'
               f'<div class="sgrid-hdr" style="background:{col}">'
               f'<span class="sgrid-prn">{prn}</span>'
               f'<span class="sgrid-sub">{m.get("lat_s","?")} {m.get("lon_s","?")}</span></div>'
               f'<img src="data:image/png;base64,{var_cards[vid][prn]}" alt="{prn}" loading="lazy" style="width:100%;height:auto;display:block"/>'
               f'{err_html}</div>')
    var_panels_html+=(f'<div class="vpane {ap}" id="vpane-{vid}">'
                      f'<div class="grid-info"><b>{len(var_cards[vid])}</b> PRNs &nbsp;·&nbsp; '
                      f'{vdef["label"]} &nbsp;·&nbsp; CARD_S={CARD_S} dots (~80 per series) &nbsp;·&nbsp; '
                      f'Blue=GT  Red=Computed  Error below each card</div>'
                      f'<div class="sgrid">{grid}</div></div>')

# ── Tab 2 HTML ─────────────────────────────────────────────────────────────
sat_nav_html=sat_sections_html=""
for prn in loaded_prns:
    m=sat_meta.get(prn,{}); col=prn_color(prn,loaded_prns)
    sat_nav_html+=(f'<button class="sat-nav-btn" style="border-color:{col};color:{col}" '
                   f'onclick="jumpSat(\'{prn}\')">{prn}</button>\n')
    img_html=(f'<img src="data:image/png;base64,{sat_plots[prn]}" alt="{prn}" loading="lazy" style="width:100%;height:auto;display:block"/>'
              if prn in sat_plots else '<p style="color:#dc2626;padding:12px">Render failed</p>')
    err_img_html=(f'<img src="data:image/png;base64,{sat_err[prn]}" alt="{prn} err" loading="lazy" style="width:100%;height:auto;display:block"/>'
                  if prn in sat_err else '')
    def _s(v,f): return f%v if np.isfinite(float(v)) else '-'
    sat_sections_html+=(
        f'<section id="sat-{prn}" class="sat-section">'
        f'<div class="sat-hdr"><div class="sat-badge" style="background:{col}">{prn}</div>'
        f'<div class="meta-row">'
        f'<span class="ml"><span class="mk">Time</span><span class="mv">{m.get("t0","?")} -> {m.get("t1","?")} UTC</span></span>'
        f'<span class="ml"><span class="mk">Dur</span><span class="mv">{m.get("dur","?")} s</span></span>'
        f'<span class="ml"><span class="mk">Loc</span><span class="mv">{m.get("lat_s","?")} {m.get("lon_s","?")}</span></span>'
        f'<span class="ml"><span class="mk">Arcs</span><span class="mv">{m.get("n_cand","?")}</span></span>'
        f'<span class="ml"><span class="mk">T RMS</span><span class="mv vt">{_s(m.get("T_rms",np.nan),"%.1f K")}</span></span>'
        f'<span class="ml"><span class="mk">P RMS</span><span class="mv vp">{_s(m.get("P_rms",np.nan),"%.1f%%")}</span></span>'
        f'</div></div>'
        f'<div class="sat-plot">{img_html}</div>'
        f'<div class="sat-err-hdr">Error=GT-Computed  x=Error  y=Altitude  right=UTC</div>'
        f'<div class="sat-err-plot">{err_img_html}</div></section>')

# ── Tab 3 HTML ─────────────────────────────────────────────────────────────
# FIX-1: n_total uses len(prn_events[prn]) — the raw deduplicated event list
#         n_ok   uses len(arc_disp_num[prn]) — actually rendered arcs
#         Both values are correct and consistent with v2 badge logic.
occ_prn_btns=occ_var_btns=occ_panels_html=""
first_prn=all_prns[0] if all_prns else ""
for pi,prn in enumerate(all_prns):
    col=prn_color(prn,all_prns); act='occ-prn-active' if pi==0 else ''
    # FIX-1: n_total = len(prn_events[prn])  —  matches v2 / Code-1 badge
    n_total = len(prn_events[prn])
    n_ok    = len(arc_disp_num[prn])   # successfully rendered arcs
    occ_prn_btns+=(f'<button class="occ-prn-btn {act}" '
                   f'style="border-color:{col};--prn-col:{col}" '
                   f'onclick="switchOccPrn(\'{prn}\')" id="oppb-{prn}">'
                   f'{prn}<span class="arc-badge">{n_ok}/{n_total}</span></button>\n')
for vi,vdef in enumerate(VAR_DEFS):
    act='occ-var-active' if vi==0 else ''
    occ_var_btns+=(f'<button class="occ-var-btn {act}" '
                   f'onclick="switchOccVar(\'{vdef["vid"]}\')" '
                   f'id="ovb-{vdef["vid"]}">{vdef["label"]}</button>\n')
for pi,prn in enumerate(all_prns):
    col=prn_color(prn,all_prns); act_pp='occ-prn-pane-active' if pi==0 else ''
    rendered_ais = sorted(arc_disp_num[prn].keys())
    var_sub=""
    for vi,vdef in enumerate(VAR_DEFS):
        vid=vdef['vid']; act_vp='occ-var-pane-active' if vi==0 else ''
        grid=""
        for ai in rendered_ais:
            d=processed[prn].get(ai)
            if d is None: continue
            if vid not in occ_cards[prn].get(ai,{}): continue
            m=occ_meta[prn].get(ai,{})
            b64=occ_cards[prn][ai][vid]
            arc_lbl = f"Arc {ai+1}"
            nr=m.get('N_rms',np.nan); tr=m.get('T_rms',np.nan)
            stat_parts=[]
            if np.isfinite(nr): stat_parts.append(f'N={nr:.1f}%')
            if np.isfinite(tr): stat_parts.append(f'T={tr:.1f}K')
            stats_div=(f'<div class="arc-stats">{"  ".join(stat_parts)}</div>'
                       if stat_parts else '')
            eb64=occ_err_cards[prn][ai].get(vid,'')
            err_html=(f'<div class="card-err-hdr">Error=GT-Computed  x=Error  y=Alt  right=UTC</div>'
                      f'<img src="data:image/png;base64,{eb64}" alt="{prn} {arc_lbl} err" loading="lazy" style="width:100%;height:auto;display:block"/>'
                      if eb64 else '')
            grid+=(f'<div class="sgrid-card">'
                   f'<div class="sgrid-hdr" style="background:{col}">'
                   f'<span class="sgrid-prn">{arc_lbl}</span>'
                   f'<span class="sgrid-sub">{m.get("t0","?")} UTC</span></div>'
                   f'<div class="arc-loc">{m.get("lat_s","?")} {m.get("lon_s","?")} · {m.get("dur","?")} s · {m.get("ndots","?")} dots</div>'
                   f'{stats_div}'
                   f'<img src="data:image/png;base64,{b64}" alt="{prn} {arc_lbl}" loading="lazy" style="width:100%;height:auto;display:block"/>'
                   f'{err_html}</div>')
        n_ok2 = len([ai for ai in rendered_ais
                     if ai in occ_cards[prn] and vid in occ_cards[prn][ai]])
        var_sub+=(f'<div class="occ-var-pane {act_vp}" id="ovp-{prn}-{vid}">'
                  f'<div class="grid-info"><b>{prn}</b> · <b>{n_ok2}</b> arcs · '
                  f'{vdef["label"]} · CARD_S={CARD_S} dots (~{TAB3_N_TARGET}/series, denser)</div>'
                  f'<div class="sgrid">{grid}</div></div>')
    occ_panels_html+=f'<div class="occ-prn-pane {act_pp}" id="opp-{prn}">{var_sub}</div>'

# ── Full HTML ──────────────────────────────────────────────────────────────
html=f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width,initial-scale=1.0"/>
  <title>GNSS-RO Dashboard 2022 Day 185 v6-fixed</title>
  <style>
    *,*::before,*::after{{box-sizing:border-box;margin:0;padding:0}}
    body{{font-family:'Segoe UI',system-ui,sans-serif;background:#f1f5f9;color:#1e293b}}
    .topbar{{position:sticky;top:0;z-index:300;background:#0f172a;
             box-shadow:0 2px 10px rgba(0,0,0,.45);padding:0 20px}}
    .topbar-inner{{max-width:1900px;margin:0 auto;display:flex;align-items:center;height:52px}}
    .tb-title{{font-size:13px;font-weight:800;color:#f1f5f9;white-space:nowrap;
               padding-right:20px;border-right:1px solid #334155;flex-shrink:0}}
    .tb-title span{{color:#60a5fa}}
    .tb-title small{{color:#64748b;font-weight:400;font-size:10px;margin-left:4px}}
    .mode-tabs{{display:flex;height:52px;flex-shrink:0}}
    .mode-tab{{height:52px;padding:0 16px;font-size:13px;font-weight:600;
               color:#94a3b8;background:transparent;border:none;cursor:pointer;
               border-bottom:3px solid transparent;transition:color .15s,border-color .15s;white-space:nowrap}}
    .mode-tab:hover{{color:#e2e8f0}}
    .mode-tab.active{{color:#60a5fa;border-bottom-color:#3b82f6}}
    .tb-spacer{{flex:1}}
    .tb-stats{{display:flex;gap:14px;flex-shrink:0;font-size:11px;color:#64748b}}
    .tb-stats b{{color:#93c5fd}}
    .view{{display:none}}.view.active{{display:block}}
    .sgrid{{display:grid;grid-template-columns:repeat(5,1fr);gap:11px}}
    @media(max-width:1500px){{.sgrid{{grid-template-columns:repeat(4,1fr)}}}}
    @media(max-width:1150px){{.sgrid{{grid-template-columns:repeat(3,1fr)}}}}
    @media(max-width:780px){{.sgrid{{grid-template-columns:repeat(2,1fr)}}}}
    .sgrid-card{{background:white;border-radius:10px;border:1px solid #e2e8f0;
                 box-shadow:0 1px 5px rgba(0,0,0,.06);overflow:hidden}}
    .sgrid-hdr{{display:flex;align-items:center;justify-content:space-between;padding:5px 9px}}
    .sgrid-prn{{font-size:12px;font-weight:800;font-family:monospace;color:white}}
    .sgrid-sub{{font-size:9px;font-family:monospace;color:rgba(255,255,255,.85)}}
    .arc-loc{{font-size:9px;color:#64748b;padding:3px 9px 2px;background:#f8fafc;border-bottom:1px solid #f1f5f9}}
    .arc-stats{{font-size:9px;color:#059669;padding:2px 9px;background:#ecfdf5;border-bottom:1px solid #d1fae5;font-family:monospace;font-weight:600}}
    .sgrid-card img{{width:100%;height:auto;display:block}}
    .grid-info{{font-size:12px;color:#64748b;margin-bottom:11px;padding:7px 12px;background:white;border-radius:8px;border:1px solid #e2e8f0}}
    .grid-info b{{color:#1d4ed8}}
    .var-wrap{{max-width:1900px;margin:0 auto;padding:16px 16px 60px}}
    .view-hdr{{text-align:center;margin-bottom:14px}}
    .view-hdr h2{{font-size:18px;font-weight:800;color:#0f172a}}
    .view-hdr p{{font-size:12.5px;color:#64748b;margin-top:4px}}
    .vtabs{{display:flex;gap:7px;justify-content:center;flex-wrap:wrap;margin-bottom:16px}}
    .vtab{{padding:7px 17px;border-radius:8px;font-size:12.5px;font-weight:600;cursor:pointer;
           border:1.5px solid #cbd5e1;background:white;color:#475569;transition:all .15s}}
    .vtab:hover{{border-color:#3b82f6;color:#1d4ed8}}
    .vtab.vtab-active{{background:#1d4ed8;color:white;border-color:#1d4ed8}}
    .vpane{{display:none}}.vpane.vpane-active{{display:block}}
    .sat-subnav{{position:sticky;top:52px;z-index:100;background:#f8fafc;
                 border-bottom:1px solid #e2e8f0;padding:9px 16px;
                 display:flex;flex-wrap:wrap;gap:6px;align-items:center;
                 box-shadow:0 2px 6px rgba(0,0,0,.05)}}
    .snav-lbl{{font-size:11px;font-weight:700;color:#64748b;text-transform:uppercase;
               letter-spacing:.05em;margin-right:4px;flex-shrink:0}}
    .sat-wrap{{max-width:1900px;margin:0 auto;padding:0 16px 60px}}
    .sat-nav-btn{{padding:4px 10px;border-radius:5px;font-size:11px;font-weight:700;
                  font-family:monospace;cursor:pointer;background:white;border:1.5px solid;transition:opacity .15s}}
    .sat-nav-btn:hover{{opacity:.7}}
    .sat-sections{{padding-top:13px}}
    .sat-section{{background:white;border-radius:12px;border:1px solid #e2e8f0;
                  box-shadow:0 2px 8px rgba(0,0,0,.06);margin-bottom:20px;overflow:hidden}}
    .sat-hdr{{display:flex;align-items:center;gap:14px;padding:11px 15px;
              background:linear-gradient(135deg,#f8fafc,#eff6ff);
              border-bottom:1px solid #e2e8f0;flex-wrap:wrap}}
    .sat-badge{{font-size:16px;font-weight:800;font-family:monospace;color:white;
                padding:5px 11px;border-radius:7px;flex-shrink:0;box-shadow:0 2px 5px rgba(0,0,0,.2)}}
    .meta-row{{display:flex;flex-wrap:wrap;gap:4px 18px}}
    .ml{{display:flex;align-items:baseline;gap:5px}}
    .mk{{font-size:10px;color:#64748b;font-weight:700;text-transform:uppercase;letter-spacing:.04em}}
    .mv{{font-size:12px;color:#1e293b;font-weight:500;font-family:monospace}}
    .vn{{color:#16a34a}}.vt{{color:#0891b2}}.vp{{color:#7c3aed}}
    .sat-plot,.sat-err-plot{{padding:4px 3px 3px}}
    .sat-plot img,.sat-err-plot img{{width:100%;height:auto;display:block}}
    .val-section{{max-width:1900px;margin:0 auto 40px;padding:0 16px}}
    .val-table-wrap{{background:white;border-radius:12px;border:1px solid #e2e8f0;
                     box-shadow:0 1px 6px rgba(0,0,0,.05);overflow:auto}}
    .val-table{{width:100%;border-collapse:collapse;font-size:12px}}
    .val-table th{{background:#0f172a;color:#f1f5f9;padding:8px 12px;font-size:11px;
                   text-transform:uppercase;letter-spacing:.05em;text-align:left;white-space:nowrap}}
    .val-table td{{padding:6px 12px;border-bottom:1px solid #f1f5f9;white-space:nowrap}}
    .val-table tr:hover td{{background:#f8fafc}}
    .val-hdr{{display:flex;justify-content:space-between;align-items:center;padding:10px 0 8px;flex-wrap:wrap;gap:8px}}
    .val-hdr h3{{font-size:15px;font-weight:700;color:#0f172a}}
    .occ-subnav{{position:sticky;top:52px;z-index:100;background:#f8fafc;
                 border-bottom:1px solid #e2e8f0;box-shadow:0 2px 6px rgba(0,0,0,.05)}}
    .occ-prn-row{{padding:8px 16px 6px;display:flex;flex-wrap:wrap;gap:5px;
                  align-items:center;border-bottom:1px solid #f1f5f9}}
    .occ-var-row{{padding:6px 16px 7px;display:flex;flex-wrap:wrap;gap:6px;align-items:center}}
    .occ-row-lbl{{font-size:11px;font-weight:700;color:#64748b;text-transform:uppercase;
                  letter-spacing:.05em;margin-right:4px;flex-shrink:0}}
    .occ-prn-btn{{padding:3px 8px;border-radius:5px;font-size:11px;font-weight:700;
                  font-family:monospace;cursor:pointer;background:white;border:1.5px solid;
                  display:inline-flex;align-items:center;gap:4px;transition:background .15s,color .15s}}
    .occ-prn-btn:hover{{opacity:.75}}
    .occ-prn-btn.occ-prn-active{{background:var(--prn-col);color:white}}
    .arc-badge{{font-size:9px;font-weight:700;padding:1px 5px;border-radius:10px;background:rgba(255,255,255,.25)}}
    .occ-var-btn{{padding:5px 13px;border-radius:7px;font-size:12px;font-weight:600;cursor:pointer;
                  border:1.5px solid #cbd5e1;background:white;color:#475569;transition:all .15s}}
    .occ-var-btn:hover{{border-color:#0891b2;color:#0891b2}}
    .occ-var-btn.occ-var-active{{background:#0891b2;color:white;border-color:#0891b2}}
    .occ-wrap{{max-width:1900px;margin:0 auto;padding:0 16px 60px}}
    .occ-content{{padding-top:13px}}
    .occ-prn-pane{{display:none}}.occ-prn-pane.occ-prn-pane-active{{display:block}}
    .occ-var-pane{{display:none}}.occ-var-pane.occ-var-pane-active{{display:block}}
    .sat-err-hdr{{font-size:12px;font-weight:700;color:#0f172a;
                 background:linear-gradient(90deg,#fef3c7,#fffbeb);
                 padding:7px 14px;border-left:4px solid #d97706;border-top:1px solid #e2e8f0}}
    .sat-err-plot{{padding:4px 3px 3px}}
    .sat-err-plot img{{width:100%;height:auto;display:block}}
    .card-err-hdr{{font-size:8px;font-weight:700;color:#92400e;background:#fffbeb;
                   padding:3px 8px;border-top:1px solid #fde68a;
                   border-bottom:1px solid #fde68a;text-align:center}}
    .page-footer{{text-align:center;padding:20px;font-size:11px;color:#94a3b8;
                  border-top:1px solid #e2e8f0;margin-top:20px}}
  </style>
</head>
<body>
<div class="topbar"><div class="topbar-inner">
  <div class="tb-title">GNSS-RO &nbsp;<span>2022 Day 185</span>
    <small>Full Physics Pipeline  v6-fixed</small></div>
  <div class="mode-tabs">
    <button class="mode-tab active" id="tab-var" onclick="switchMode('var')">&#128202; By Variable</button>
    <button class="mode-tab" id="tab-sat" onclick="switchMode('sat')">&#128752; By Satellite</button>
    <button class="mode-tab" id="tab-occ" onclick="switchMode('occ')">&#127758; By Occultation</button>
  </div>
  <div class="tb-spacer"></div>
  <div class="tb-stats">
    <span><b>{len(loaded_prns)}</b> PRNs</span>
    <span><b>{total_ok}</b> Events</span>
    <span><b>{total_rendered}</b> Arcs</span>
    <span><b>x=Value  y=Alt  right=UTC</b></span>
    <span style="color:#f97316"><b>&#128309;</b>GT &nbsp;<b>&#128308;</b>Computed</span>
    <span><b>2022-07-04</b></span>
  </div>
</div></div>

<div class="view active" id="view-var">
  <div class="var-wrap">
    <div class="view-hdr">
      <h2>By Variable — One plot per GPS PRN</h2>
      <p>x=Variable value &nbsp; y-left=Altitude (km 0-65) &nbsp;
         Best arc per PRN · ~80 dots per series (CARD_S={CARD_S}) ·
         Right label = UTC time · Error panel below each card</p>
    </div>
    <div class="vtabs">{var_tabs_html}</div>
    {var_panels_html}
  </div>
</div>

<div class="view" id="view-sat">
  <div class="sat-subnav">
    <span class="snav-lbl">Jump to Satellite →</span>
    {sat_nav_html}
  </div>
  <div class="sat-wrap">
    <div class="val-section">
      <div class="val-hdr">
        <h3>Validation Summary (8–30 km UTLS)</h3>
        <p>Blue = CDAAC GT &nbsp;|&nbsp; Red = 1-D Var  (podTc2 + leoOrb + Abel + Hydrostatic + 1-D Var ≤20 km)</p>
      </div>
      <div class="val-table-wrap">
        <table class="val-table">
          <thead><tr>
            <th>PRN</th><th>UTC Start</th><th>Lat</th><th>Lon</th>
            <th>Duration</th><th>T RMS</th><th>T Bias</th><th>P RMS</th><th>P Bias</th>
          </tr></thead>
          <tbody>{val_rows}</tbody>
        </table>
      </div>
    </div>
    <div class="sat-sections">{sat_sections_html}</div>
  </div>
</div>

<div class="view" id="view-occ">
  <div class="occ-subnav">
    <div class="occ-prn-row">
      <span class="occ-row-lbl">Observation →</span>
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
  Full pipeline: podTc2 + leoOrb SP3 → BA → Abel → Hydrostatic ·
  1-D Var T retrieval (≤20 km) · Error=GT-Computed ·
  FIX-1: Arc badge n_ok/n_total correct ·
  FIX-2: Uniform figsize for all plots (card=4.6×5.4, err=4.6×5.2, 2panel=20×11, errpanel=16×5.5) ·
  FIX-3: Scatter size unified (CARD_S=18, DOT_LG=28, err s=5) ·
  Tab 1: ~{TAB1_N_TARGET} dots/series · Tab 3: ~{TAB3_N_TARGET} dots/series (denser) ·
  Blue = CDAAC GT · Red = Computed
</div>

<script>
  function switchMode(m){{
    document.querySelectorAll('.view').forEach(v=>v.classList.remove('active'));
    document.querySelectorAll('.mode-tab').forEach(t=>t.classList.remove('active'));
    document.getElementById('view-'+m).classList.add('active');
    document.getElementById('tab-'+m).classList.add('active');
    window.scrollTo({{top:0,behavior:'smooth'}});
  }}
  function switchVar(vid){{
    document.querySelectorAll('.vpane').forEach(p=>p.classList.remove('vpane-active'));
    document.querySelectorAll('.vtab').forEach(t=>t.classList.remove('vtab-active'));
    document.getElementById('vpane-'+vid).classList.add('vpane-active');
    document.getElementById('vtab-'+vid).classList.add('vtab-active');
  }}
  function jumpSat(prn){{
    switchMode('sat');
    setTimeout(()=>{{
      const el=document.getElementById('sat-'+prn);
      if(el) el.scrollIntoView({{behavior:'smooth',block:'start'}});
    }},60);
  }}
  let _occPrn='{first_prn}',_occVar='{VAR_DEFS[0]["vid"]}';
  function switchOccPrn(prn){{
    document.querySelectorAll('.occ-prn-pane').forEach(p=>p.classList.remove('occ-prn-pane-active'));
    document.querySelectorAll('.occ-prn-btn').forEach(b=>b.classList.remove('occ-prn-active'));
    document.getElementById('opp-'+prn).classList.add('occ-prn-pane-active');
    document.getElementById('oppb-'+prn).classList.add('occ-prn-active');
    _occPrn=prn; _showOccVar(_occPrn,_occVar);
  }}
  function switchOccVar(vid){{
    document.querySelectorAll('.occ-var-btn').forEach(b=>b.classList.remove('occ-var-active'));
    document.getElementById('ovb-'+vid).classList.add('occ-var-active');
    _occVar=vid; _showOccVar(_occPrn,_occVar);
  }}
  function _showOccVar(prn,vid){{
    const pane=document.getElementById('opp-'+prn);
    if(!pane) return;
    pane.querySelectorAll('.occ-var-pane').forEach(p=>p.classList.remove('occ-var-pane-active'));
    const t=document.getElementById('ovp-'+prn+'-'+vid);
    if(t) t.classList.add('occ-var-pane-active');
  }}
</script>
</body>
</html>"""

with open(OUT_HTML,'w',encoding='utf-8') as f: f.write(html)

sz=os.path.getsize(OUT_HTML)/1e6
print(f"\n{'='*70}")
print(f"  OUTPUT : {OUT_HTML}")
print(f"  Size   : {sz:.1f} MB")
print(f"  PRNs   : {len(loaded_prns)}  Events: {total_ok}  Arcs: {total_rendered}")
print(f"{'='*70}")
print("\n  Representation fixes applied (v2/Code-1 style):")
print(f"  FIX-1  Arc badge  → n_ok/n_total  (n_total=len(prn_events[prn]))")
print(f"  FIX-2  figsize    → card=(4.6,5.4)  err_single=(4.6,5.2)")
print(f"                       2panel=(20,11)  err_panel=(16,5.5)")
print(f"  FIX-3  Marker size→ CARD_S={CARD_S}  DOT_LG={DOT_LG}  err s=5")
print(f"\n  Tab 1 n_target={TAB1_N_TARGET}  (original ~80 dots)")
print(f"  Tab 3 n_target={TAB3_N_TARGET}  (denser — virtually all valid samples plotted)")
print("\n  All v6 logic unchanged (1-D Var, deduplication, Abel, SP3).")
print("  Open HTML in any browser — fully self-contained.")