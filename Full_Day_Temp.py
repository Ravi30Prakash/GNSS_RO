"""
=============================================================================
GNSS-RO Full-Physics Dashboard  —  2022 Day 185  (v2  — 3 modifications)
=============================================================================

CHANGES vs original:
  MOD-1  Excess-phase error added.
         err_Phase = pIF_dots(GT) − ph_cp_at_h(Computed), both mapped onto
         the common h_dots altitude grid.  Stored as d['err_Phase'] and shown
         in every error-plot function alongside BA / N / T / P.

  MOD-2  Tab 2 "By Satellite" — ALL series drawn as pure scatter(marker='o').
         No ax.plot() calls remain in render_5panel().  DOT_S_5P / DOT_STEP_5P
         control size / density so individual dots are visually distinct.

  MOD-3  Error plots restructured to match profile-plot orientation:
           • Altitude (km)         → LEFT  y-axis  (0–65 km)
           • Variable Error value  → BOTTOM x-axis  (symmetric ±)
           • UTC time ticks        → RIGHT y-axis   (same annotation style
                                       as _ticks() used in profile plots)
         Both render_error_panel() and render_error_single() are rewritten.
         fill_betweenx() replaces fill_between() for the horizontal shading.

Usage:
    python gnss_ro_dashboard_v2.py

Output:
    <OUTPUT_DIR>/gnss_ro_185_dashboard_full.html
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

# ═══════════════════════════════════════════════════════════════════════════
# SECTION 0 — PATH CONFIGURATION  (edit these)
# ═══════════════════════════════════════════════════════════════════════════
PODTC2_DIR = r"C:\Users\Admin\Downloads\Testing_folders\podTc2_nrt_2022_185"
CONPHS_DIR = r"C:\Users\Admin\Downloads\Testing_folders\conPhs_nrt_2022_185"
ATMPRF_DIR = r"C:\Users\Admin\Downloads\Testing_folders\atmPrf_nrt_2022_185"
LEOORB_DIR = r"C:\Users\Admin\Downloads\Testing_folders\leoOrb_nrt_2022_185-20260311T100358Z-1-001\leoOrb_nrt_2022_185"
OUTPUT_DIR = r"C:\Users\Admin\Downloads\Testing_folders\Final_Results"
OUT_HTML   = os.path.join(OUTPUT_DIR, 'gnss_ro_185_dashboard_full_Temp.html')

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════
# SECTION A — PHYSICAL CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════
C         = 299_792_458.0
F1        = 1_575.42e6;   F2   = 1_227.60e6
LAM1      = C / F1;       LAM2 = C / F2
GAMMA     = (F2 / F1) ** 2
GPS2UNIX  = 315_964_800
LEAP      = 18
RE        = 6_371_000.0
K1        = 77.6
G0        = 9.80665
R_GAS     = 8.3144621;    MD   = 0.02897
H_SCALE   = 7_000.0
RHO_COEFF = MD / ((K1 / 100.0) * R_GAS)
VAL_GRID  = np.arange(8.0, 30.5, 0.5)
YLIM      = (0, 65)
GT_COL    = '#1255a0'
COMP_COL  = '#c0392b'
ERR_COL   = '#0891b2'
DOT_S        = 3
DOT_S_5P     = 28    # large enough that individual circles are visible
DOT_STEP_5P  = 8     # keep 1-in-8 points → clear gaps between dots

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
    fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')


# ═══════════════════════════════════════════════════════════════════════════
# SECTION B — FAST FILE INDEXING
# ═══════════════════════════════════════════════════════════════════════════
_PROD_RE = re.compile(r'^(podTc2|conPhs|atmPrf)_(.+)', re.IGNORECASE)

def _parse_cdaac_fname(fname):
    m = _PROD_RE.match(fname)
    if not m:
        return None
    rest   = m.group(2)
    tokens = re.split(r'[._]+', rest)
    if len(tokens) < 6:
        return None
    recv = tokens[0]
    yyyy = tokens[1]; ddd = tokens[2]
    hh   = tokens[3]; mm  = tokens[4]
    if yyyy != '2022' or ddd != '185':
        return None
    if not re.match(r'^\d{2}$', hh) or not re.match(r'^\d{2}$', mm):
        return None
    prn = None
    for tok in tokens[5:]:
        if re.match(r'^G\d{2,3}$', tok, re.IGNORECASE):
            prn = tok.upper(); break
    if prn is None:
        return None
    return recv, hh, mm, prn

def _index_folder(folder, label=''):
    idx = {}; unmatched = []
    if not os.path.isdir(folder):
        print(f"  [WARN] folder not found: {folder}"); return idx
    for fname in sorted(os.listdir(folder)):
        key = _parse_cdaac_fname(fname)
        if key is None:
            unmatched.append(fname); continue
        if key not in idx:
            idx[key] = os.path.join(folder, fname)
    if unmatched and len(idx) == 0:
        print(f"  [WARN] {label}: 0 files matched!")
        for fn in unmatched[:5]: print(f"         {fn}")
    return idx


# ═══════════════════════════════════════════════════════════════════════════
# SECTION C — SP3 LOADER
# ═══════════════════════════════════════════════════════════════════════════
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
        except Exception:
            continue
        if len(t_list) >= 4:
            print(f"  SP3  : {fname}  ({len(t_list)} epochs, "
                  f"{datetime.fromtimestamp(t_list[0],tz=timezone.utc).strftime('%H:%M')}–"
                  f"{datetime.fromtimestamp(t_list[-1],tz=timezone.utc).strftime('%H:%M')} UTC)")
            return (np.array(t_list), np.array(vx_list),
                    np.array(vy_list), np.array(vz_list))
    print("  [WARN] No valid SP3 file found."); return None


# ═══════════════════════════════════════════════════════════════════════════
# SECTION D — SCAN & MATCH EVENTS
# ═══════════════════════════════════════════════════════════════════════════
def scan_events(pod_idx, con_idx, prf_idx):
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

    events = []; no_con = 0; no_prf = 0
    for (recv,hh,mm,prn),pod_path in sorted(pod_idx.items()):
        pod_min = int(hh)*60+int(mm); rp_key=(recv,prn)
        best_con=None; best_con_dt=9999
        for candidates in [con_by_recv_prn.get(rp_key,[]), con_by_prn.get(prn,[])]:
            for t_min,path in candidates:
                dt=abs(t_min-pod_min)
                if dt<best_con_dt: best_con_dt=dt; best_con=path
            if best_con is not None: break
        if best_con is None: no_con+=1; continue
        best_prf=None; best_prf_dt=9999
        for candidates in [prf_by_recv_prn.get(rp_key,[]), prf_by_prn.get(prn,[])]:
            for t_min,path in candidates:
                dt=abs(t_min-pod_min)
                if dt<best_prf_dt: best_prf_dt=dt; best_prf=path
            if best_prf is not None: break
        if best_prf is None: no_prf+=1; continue
        events.append(dict(prn=prn,recv=recv,hh=hh,mm=mm,
                           t_approx=pod_min*60,
                           podTc2=pod_path,conPhs=best_con,atmPrf=best_prf))
    events.sort(key=lambda e:(e['prn'],e['t_approx']))
    print(f"  Events built: {len(events)}  No-conPhs: {no_con}  No-atmPrf: {no_prf}")
    return events


# ═══════════════════════════════════════════════════════════════════════════
# SECTION E — ABEL INVERSION + FULL EVENT PROCESSING
# ═══════════════════════════════════════════════════════════════════════════
def _abel_invert(a_asc, alpha_asc):
    n  = len(a_asc); No = np.zeros(n)
    for i in range(n-1):
        ai    = a_asc[i]
        denom = np.sqrt(np.maximum(a_asc**2-ai**2,1e-10))
        intgd = alpha_asc/denom; intgd[:i+1]=0.0
        integral = np.trapezoid(intgd[i:],a_asc[i:])
        tail     = alpha_asc[-1]*np.sqrt(np.pi*H_SCALE/(2.0*a_asc[-1]))
        No[i]    = (np.exp((1.0/np.pi)*integral+tail)-1.0)*1e6
    return No


def process_event(ev, sp3):
    prn = ev['prn']
    try:
        for key in ('podTc2','conPhs','atmPrf'):
            if not os.path.isfile(ev[key]):
                raise FileNotFoundError(f"{key} missing: {ev[key]}")

        # ── podTc2 ────────────────────────────────────────────────────────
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
        if len(pod_t)<5: return None

        # ── velocities ────────────────────────────────────────────────────
        if sp3 is not None:
            sp3_t,sp3_vx,sp3_vy,sp3_vz = sp3
            margin = 120.0
            if (pod_t.min()>=sp3_t.min()-margin and
                    pod_t.max()<=sp3_t.max()+margin):
                vxl = CubicSpline(sp3_t,sp3_vx)(pod_t)
                vyl = CubicSpline(sp3_t,sp3_vy)(pod_t)
                vzl = CubicSpline(sp3_t,sp3_vz)(pod_t)
            else:
                vxl=np.gradient(leo_x,pod_t); vyl=np.gradient(leo_y,pod_t)
                vzl=np.gradient(leo_z,pod_t)
        else:
            vxl=np.gradient(leo_x,pod_t); vyl=np.gradient(leo_y,pod_t)
            vzl=np.gradient(leo_z,pod_t)
        if np.nanmean(np.sqrt(vxl**2+vyl**2+vzl**2))>15_000: return None

        # ── conPhs ────────────────────────────────────────────────────────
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
        if atm_m.sum()<5: return None

        phi_IF_100 = ((exL1/LAM1-GAMMA*exL2/LAM2)/(1-GAMMA))*LAM1
        vac_m   = np.isfinite(oh_c)&(oh_c>60)
        poly_c  = None
        if vac_m.sum()>100:
            poly_c   = np.polyfit(ut_c[vac_m],phi_IF_100[vac_m],1)
            phi_IF_dt= phi_IF_100-np.polyval(poly_c,ut_c)
        else:
            phi_IF_dt= phi_IF_100

        phi_IF_sm = savgol_filter(phi_IF_dt,window_length=51,polyorder=3)
        f_phi     = interp1d(ut_c,phi_IF_sm,kind='cubic',
                             bounds_error=False,fill_value=np.nan)
        phi_1hz   = f_phi(pod_t)

        TEC_m2   = tec*1e16
        ph_iono1 = (40.3/F1**2)*TEC_m2
        hi60     = np.isfinite(occ_h)&(occ_h>60)
        if hi60.sum()>10:
            c1       = np.polyfit(pod_t[hi60],ph_iono1[hi60],1)
            ph_L1_dt = ph_iono1-np.polyval(c1,pod_t)
        else:
            ph_L1_dt = ph_iono1

        # ── geometry ──────────────────────────────────────────────────────
        dx=gps_x-leo_x; dy=gps_y-leo_y; dz=gps_z-leo_z
        dist=np.sqrt(dx**2+dy**2+dz**2)
        kx=dx/dist; ky=dy/dist; kz=dz/dist

        vl_k = vxl*kx+vyl*ky+vzl*kz
        vxlp=vxl-vl_k*kx; vylp=vyl-vl_k*ky; vzlp=vzl-vl_k*kz
        vl_p = np.sqrt(vxlp**2+vylp**2+vzlp**2)

        vxg=np.gradient(gps_x,pod_t); vyg=np.gradient(gps_y,pod_t)
        vzg=np.gradient(gps_z,pod_t)
        vg_k = vxg*kx+vyg*ky+vzg*kz
        vg_p = np.sqrt((vxg-vg_k*kx)**2+(vyg-vg_k*ky)**2+(vzg-vg_k*kz)**2)
        V_p  = vl_p+vg_p

        cx=leo_y*kz-leo_z*ky; cy=leo_z*kx-leo_x*kz; cz=leo_x*ky-leo_y*kx
        a_p   = np.sqrt(cx**2+cy**2+cz**2)
        IH_cp = a_p/1e3-RE/1e3

        alpha = np.gradient(phi_1hz,pod_t)/V_p
        good  = (np.isfinite(alpha)&np.isfinite(IH_cp)&
                 (IH_cp>=2)&(IH_cp<=60)&(np.abs(alpha)<0.1))
        if good.sum()<3: return None

        # ── atmPrf ────────────────────────────────────────────────────────
        nc    = netcdf_file(ev['atmPrf'],'r',mmap=False)
        gt_h  = nc.variables['MSL_alt'].data.copy().astype(float)
        gt_N  = nc.variables['Ref'].data.copy().astype(float)
        gt_P  = nc.variables['Pres'].data.copy().astype(float)
        gt_T  = nc.variables['Temp'].data.copy().astype(float)
        gt_BA = nc.variables['Bend_ang'].data.copy().astype(float)
        gt_IH = nc.variables['Impact_height'].data.copy().astype(float)
        try:
            lat = float(nc.variables['Lat'].data[0])
            lon = float(nc.variables['Lon'].data[0])
        except Exception:
            lat = lon = 0.0
        nc.close()
        for arr in [gt_h,gt_N,gt_P,gt_T,gt_BA,gt_IH]:
            arr[arr<-990] = np.nan

        # ── Abel inversion (uses original radian gt_BA) ───────────────────
        gt_BA_rad = gt_BA.copy()   # keep radians for Abel transform
        v_ba  = (np.isfinite(gt_BA_rad)&(gt_BA_rad>1e-6)&
                 np.isfinite(gt_IH)&(gt_IH>=1))
        a_gt  = (gt_IH[v_ba]+RE/1e3)*1e3
        al_gt = gt_BA_rad[v_ba]
        idx_s = np.argsort(a_gt)
        N_abel= _abel_invert(a_gt[idx_s],al_gt[idx_s])
        h_abel= a_gt[idx_s]/1e3-RE/1e3

        vld   = (N_abel>0.01)&(h_abel>=0)&(h_abel<=60)
        h_hyd = h_abel[vld]*1e3; N_hyd=N_abel[vld]
        i_tb  = np.argsort(h_hyd)[::-1]
        h_hyd = h_hyd[i_tb]; N_hyd=N_hyd[i_tb]
        g_h   = G0*(RE/(RE+h_hyd))**2
        P_hPa = np.zeros_like(h_hyd)
        v_top = np.isfinite(gt_h)&np.isfinite(gt_P)
        if v_top.sum()>0:
            i_top    = np.argmin(np.abs(gt_h[v_top]-h_hyd[0]/1e3))
            P_hPa[0] = gt_P[v_top][i_top]
        else:
            P_hPa[0] = 0.2
        for i in range(1,len(h_hyd)):
            rho = RHO_COEFF*0.5*(N_hyd[i-1]+N_hyd[i])
            g   = 0.5*(g_h[i-1]+g_h[i])
            dz  = h_hyd[i-1]-h_hyd[i]
            P_hPa[i] = P_hPa[i-1]+rho*g*dz/100.0
        N_s  = np.where(N_hyd>0.1,N_hyd,np.nan)
        T_C  = K1*P_hPa/N_s-273.15
        h_km = h_hyd/1e3

        # ── validation metrics ────────────────────────────────────────────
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

        N_rms,N_bias = _frac(_iv(gt_h,gt_N),_iv(h_abel,N_abel))
        T_rms,T_bias = _abs_(_iv(gt_h,gt_T),_iv(h_km,T_C))
        P_rms,P_bias = _frac(_iv(gt_h,gt_P),_iv(h_km,P_hPa))

        # ── 1-second dot arrays ───────────────────────────────────────────
        oh_a  = oh_c[atm_m]; t_a=ut_c[atm_m]
        L1_a  = exL1[atm_m]; L2_a=exL2[atm_m]
        pIF_a = ((L1_a/LAM1-GAMMA*L2_a/LAM2)/(1-GAMMA))*LAM1
        if poly_c is not None:
            pIF_a -= np.polyval(poly_c,t_a)

        idx_ts = np.argsort(t_a)
        t_s    = t_a[idx_ts]; oh_s=oh_a[idx_ts]

        def _itp(x,y):
            return interp1d(x,y,kind='linear',bounds_error=False,fill_value=np.nan)
        def _h2v(h_arr,v_arr):
            m=np.isfinite(h_arr)&np.isfinite(v_arr)
            h_m=h_arr[m]; v_m=v_arr[m]; ix=np.argsort(h_m)
            h_m=h_m[ix]; v_m=v_m[ix]; _,u=np.unique(h_m,return_index=True)
            return interp1d(h_m[u],v_m[u],kind='linear',
                            bounds_error=False,fill_value=np.nan)

        t2h   = _itp(t_s,oh_s)
        t2L1  = _itp(t_s,L1_a[idx_ts])
        t2pIF = _itp(t_s,pIF_a[idx_ts])
        h2T   = _h2v(gt_h,gt_T); h2N=_h2v(gt_h,gt_N)
        h2P   = _h2v(gt_h,gt_P); h2BA=_h2v(gt_IH,gt_BA)

        t_secs   = np.arange(int(np.ceil(t_a.min())),int(np.floor(t_a.max()))+1)
        h_dots   = t2h(t_secs)
        L1_dots  = t2L1(t_secs)
        pIF_dots = t2pIF(t_secs)
        T_dots   = h2T(h_dots); N_dots=h2N(h_dots)
        P_dots   = h2P(h_dots); BA_dots=h2BA(h_dots)

        def _cp_at_h(h_src,v_src,h_tgt):
            m=np.isfinite(h_src)&np.isfinite(v_src)
            if m.sum()<3: return np.full_like(h_tgt,np.nan)
            hs=h_src[m]; vs=v_src[m]; ix=np.argsort(hs)
            return interp1d(hs[ix],vs[ix],kind='linear',
                            bounds_error=False,fill_value=np.nan)(h_tgt)

        N_cp_1hz  = _cp_at_h(h_abel,N_abel,h_dots)
        T_cp_1hz  = _cp_at_h(h_km,T_C,h_dots)
        P_cp_1hz  = _cp_at_h(h_km,P_hPa,h_dots)
        BA_cp_1hz = _cp_at_h(IH_cp[good],np.abs(alpha[good]),h_dots)

        # ── Convert Bending Angle from radians to degrees everywhere ──────
        RAD2DEG     = 180.0 / np.pi
        gt_BA       = gt_BA    * RAD2DEG          # atmPrf GT → degrees
        BA_dots     = BA_dots  * RAD2DEG          # 1-sec h_dots grid → degrees
        BA_cp_1hz   = BA_cp_1hz* RAD2DEG          # computed at h_dots → degrees
        alpha       = alpha    * RAD2DEG          # computed bending angle → degrees

        err_N  = N_dots  - N_cp_1hz
        err_T  = T_dots  - T_cp_1hz
        err_P  = P_dots  - P_cp_1hz
        err_BA = BA_dots - BA_cp_1hz              # both in degrees

        # ── MOD-1: excess-phase error ─────────────────────────────────────
        # GT  = pIF_dots  (φ_IF from conPhs, at h_dots altitudes)
        # Comp= ph_L1_dt interpolated to h_dots via occ_h on pod grid
        ph_mask = np.isfinite(occ_h)&(occ_h>=0)&(occ_h<=65)
        if ph_mask.sum()>5:
            h2L1_gt   = _h2v(h_dots[np.isfinite(h_dots)],
                             L1_dots[np.isfinite(h_dots)])
            gt_at_pod = h2L1_gt(occ_h[ph_mask])
            cp_vals   = ph_L1_dt[ph_mask]
            both_ok   = np.isfinite(gt_at_pod)&np.isfinite(cp_vals)
            shift = (float(np.nanmedian(gt_at_pod[both_ok]-cp_vals[both_ok]))
                     if both_ok.sum()>3
                     else float(np.nanmedian(L1_dots[np.isfinite(L1_dots)])))
            phL1_x = cp_vals+shift
            phL1_y = occ_h[ph_mask]
            # Computed phase at h_dots altitudes
            ph_cp_at_h = _cp_at_h(phL1_y, phL1_x, h_dots)
        else:
            phL1_x     = np.array([np.nan])
            phL1_y     = np.array([np.nan])
            ph_cp_at_h = np.full_like(h_dots,np.nan)

        # err_Phase = GT φ_IF  −  Computed phase  (both at h_dots altitudes)
        err_Phase = pIF_dots - ph_cp_at_h

        labels   = [datetime.fromtimestamp(ts,tz=timezone.utc).strftime('%H:%M:%S')
                    for ts in t_secs]
        hem_lat  = 'N' if lat>=0 else 'S'
        hem_lon  = 'E' if lon>=0 else 'W'

        return dict(
            prn=prn, lat=lat, lon=lon,
            lat_s=f"{abs(lat):.1f}°{hem_lat}", lon_s=f"{abs(lon):.1f}°{hem_lon}",
            t0=datetime.fromtimestamp(t_a.min(),tz=timezone.utc).strftime('%H:%M:%S'),
            t1=datetime.fromtimestamp(t_a.max(),tz=timezone.utc).strftime('%H:%M:%S'),
            dur=f"{t_a.max()-t_a.min():.0f}", ndots=len(t_secs),
            # Numeric UTC hour of arc midpoint — used for Tab4 colour-map
            t_mid_hr=float(datetime.fromtimestamp(
                0.5*(t_a.min()+t_a.max()), tz=timezone.utc).hour +
                datetime.fromtimestamp(
                0.5*(t_a.min()+t_a.max()), tz=timezone.utc).minute/60.0),
            gt_h=gt_h, gt_N=gt_N, gt_P=gt_P, gt_T=gt_T, gt_BA=gt_BA, gt_IH=gt_IH,
            h_abel=h_abel, N_abel=N_abel, h_km=h_km, T_C=T_C, P_hPa=P_hPa,
            IH_cp=IH_cp, alpha=alpha, good_ba=good,
            oh_atm=oh_a, exL1_atm=L1_a, exL2_atm=L2_a, pIF_atm=pIF_a,
            oh_pod=occ_h, ph_L1_dt=ph_L1_dt,
            h_dots=h_dots, L1_dots=L1_dots, pIF_dots=pIF_dots,
            phL1_x=phL1_x, phL1_y=phL1_y, ph_cp_at_h=ph_cp_at_h,
            t_unix=t_secs.astype(float),
            err_Phase=err_Phase,
            err_N=err_N, err_T=err_T, err_P=err_P, err_BA=err_BA,
            T_dots=T_dots, N_dots=N_dots, P_dots=P_dots, BA_dots=BA_dots,
            labels=labels,
            N_rms=N_rms, N_bias=N_bias,
            T_rms=T_rms, T_bias=T_bias,
            P_rms=P_rms, P_bias=P_bias,
        )

    except Exception as e:
        print(f"    [ERR] {prn} {ev['hh']}:{ev['mm']}  {type(e).__name__}: {e}")
        return None


# ═══════════════════════════════════════════════════════════════════════════
# SECTION F — SHARED PLOT HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def _base_small(ax, xlabel, xlim, setup=None):
    """Style for compact Tab-1/Tab-3 profile cards  (variable on x, alt on y)."""
    ax.set_facecolor('#fafafa')
    for sp in ax.spines.values():
        sp.set_color('#cbd5e1'); sp.set_linewidth(0.6)
    ax.tick_params(axis='both',colors='#334155',labelsize=7,
                   direction='out',length=3,width=0.6)
    ax.grid(color='#e2e8f0',lw=0.5,ls='--',zorder=0)
    ax.set_ylim(YLIM)
    ax.set_ylabel('Alt  (km)',fontsize=7,color='#475569',labelpad=3)
    ax.set_xlabel(xlabel,fontsize=7,color='#475569',labelpad=3)
    ax.yaxis.set_major_locator(plt.MultipleLocator(10))
    ax.yaxis.set_minor_locator(plt.MultipleLocator(5))
    ax.tick_params(axis='y',which='minor',length=2,color='#94a3b8')
    ax.axhspan(10,17,color='#e0f2fe',alpha=0.50,zorder=0,lw=0)
    if xlim: ax.set_xlim(xlim)
    if setup: setup(ax)


def _base_large(ax, title, xlabel, xlim=None):
    """Style for full-size Tab-2 profile panels."""
    ax.set_facecolor('#f9fafb')
    for sp in ax.spines.values():
        sp.set_color('#cbd5e1'); sp.set_linewidth(0.7)
    ax.tick_params(axis='both',colors='#334155',labelsize=9,
                   direction='out',length=4,width=0.7)
    ax.grid(color='#e2e8f0',lw=0.6,ls='--',zorder=0)
    ax.set_ylim(YLIM)
    ax.set_ylabel('Altitude  (km MSL)',fontsize=10,color='#334155',labelpad=4)
    ax.set_xlabel(xlabel,fontsize=10,color='#334155',labelpad=6)
    ax.yaxis.set_major_locator(plt.MultipleLocator(10))
    ax.yaxis.set_minor_locator(plt.MultipleLocator(5))
    ax.tick_params(axis='y',which='minor',length=2.5,color='#94a3b8')
    ax.axhspan(10,17,color='#e0f2fe',alpha=0.45,zorder=0,lw=0)
    ax.axhline(17,color='#94a3b8',lw=0.5,ls='-.',zorder=1,alpha=0.4)
    ax.axhline(10,color='#94a3b8',lw=0.5,ls='-.',zorder=1,alpha=0.4)
    ax.set_title(title,fontsize=12,fontweight='bold',color='#0f172a',pad=8)
    if xlim: ax.set_xlim(xlim)


def _ticks(ax, h_dots, labels, fs=6.5, lw=0.8):
    """Annotate UTC time on the RIGHT side of an altitude-on-y profile axis."""
    for h,lbl in zip(h_dots,labels):
        if not np.isfinite(h) or not (YLIM[0]<=h<=YLIM[1]): continue
        ax.annotate('',xy=(1.0,h),xycoords=('axes fraction','data'),
                    xytext=(5,0),textcoords='offset points',
                    annotation_clip=False,
                    arrowprops=dict(arrowstyle='-',color='#b45309',lw=lw))
        ax.annotate(lbl,xy=(1.0,h),xycoords=('axes fraction','data'),
                    xytext=(9,0),textcoords='offset points',
                    fontsize=fs,color='#92400e',va='center',ha='left',
                    annotation_clip=False,fontfamily='monospace')


def _stat_box(ax, label, rms, bias, unit):
    if not np.isnan(rms):
        ax.text(0.97,0.05,
                f'{label} RMS={rms:.1f}{unit}\nbias={bias:+.1f}{unit}\n(8–30 km)',
                transform=ax.transAxes,ha='right',va='bottom',fontsize=8,
                bbox=dict(boxstyle='round,pad=0.3',fc='#f0fdf4',ec='#86efac'))


# ═══════════════════════════════════════════════════════════════════════════
# SECTION G — VAR_DEFS
# ═══════════════════════════════════════════════════════════════════════════
VAR_DEFS = [
    dict(vid='phase', label='Excess Phase (L1)', xlabel='Phase L1  (m)',
         get_x =lambda d: d['L1_dots'],
         get_y =lambda d: d['h_dots'],
         get_cx=lambda d: d['phL1_x'],
         get_cy=lambda d: d['phL1_y'],
         xlim_auto=True, xlim=(0,120), setup=None),

    dict(vid='ba',    label='Bending Angle',     xlabel='Bending Angle  (deg)',
         get_x =lambda d: d['BA_dots'],
         get_y =lambda d: d['h_dots'],
         get_cx=lambda d: np.abs(d['alpha'])[d['good_ba']],
         get_cy=lambda d: d['IH_cp'][d['good_ba']],
         xlim_auto=True, xlim=(0,1.43),
         setup=lambda ax:(
             ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.3f')),
             ax.tick_params(axis='x',labelsize=6,labelrotation=20))),

    dict(vid='ref',   label='Refractivity',      xlabel='Refractivity  (N-units)',
         get_x =lambda d: d['N_dots'],
         get_y =lambda d: d['h_dots'],
         get_cx=lambda d: d['N_abel'],
         get_cy=lambda d: d['h_abel'],
         xlim_auto=True, xlim=(0,300), setup=None),

    dict(vid='temp',  label='Temperature',       xlabel='Temperature  (°C)',
         get_x =lambda d: d['T_dots'],
         get_y =lambda d: d['h_dots'],
         get_cx=lambda d: d['T_C'],
         get_cy=lambda d: d['h_km'],
         xlim_auto=False, xlim=(-105,45),
         setup=lambda ax:(
             ax.axvline(0,color='#94a3b8',lw=0.6,ls=':'),
             ax.xaxis.set_major_locator(plt.MultipleLocator(30)),
             ax.tick_params(axis='x',labelsize=7))),

    dict(vid='pres',  label='Pressure',          xlabel='Pressure  (hPa)',
         get_x =lambda d: d['P_dots'],
         get_y =lambda d: d['h_dots'],
         get_cx=lambda d: d['P_hPa'],
         get_cy=lambda d: d['h_km'],
         xlim_auto=True, xlim=(0,1000), setup=None),
]


# ═══════════════════════════════════════════════════════════════════════════
# SECTION H — ERROR-PLOT HELPERS  (MOD-3)
#
#   Layout  (same orientation as profile plots):
#     LEFT  y-axis  → Altitude (km)
#     BOTTOM x-axis → Error value  (symmetric ± about zero)
#     RIGHT  y-axis → UTC time tick-marks  (drawn with _ticks() convention)
# ═══════════════════════════════════════════════════════════════════════════

# Zone colours keyed by altitude layer
def _zone_colors(h_arr):
    """Return per-point colour array based on altitude."""
    h   = np.asarray(h_arr, dtype=float)
    zc  = np.empty(len(h), dtype=object)
    zc[:] = '#94a3b8'
    zc[np.isfinite(h) & (h > 30)]             = '#3b82f6'
    zc[np.isfinite(h) & (h >= 17) & (h <= 30)]= '#0891b2'
    zc[np.isfinite(h) & (h >= 10) & (h <  17)]= '#38bdf8'
    zc[np.isfinite(h) & (h <  10)]             = '#f87171'
    return zc


def _style_err_ax(ax, xlabel, col, title_str):
    """
    Apply MOD-3 style to one error panel:
      altitude on y, error on x, tropopause band, zero-line, UTC ticks on right.
    """
    ax.set_facecolor('#fafbfc')
    for sp in ax.spines.values():
        sp.set_color('#cbd5e1'); sp.set_linewidth(0.6)
    ax.tick_params(axis='both',colors='#334155',labelsize=7,
                   direction='out',length=3,width=0.6)
    ax.grid(color='#e2e8f0',lw=0.5,ls='--',zorder=0)
    ax.set_ylim(YLIM)
    ax.set_ylabel('Altitude  (km MSL)',fontsize=7.5,color='#334155',labelpad=3)
    ax.set_xlabel(xlabel,fontsize=7.5,color='#475569',labelpad=3)
    ax.yaxis.set_major_locator(plt.MultipleLocator(10))
    ax.yaxis.set_minor_locator(plt.MultipleLocator(5))
    ax.tick_params(axis='y',which='minor',length=2,color='#94a3b8')
    ax.axhspan(10,17,color='#e0f2fe',alpha=0.50,zorder=0,lw=0)
    ax.axhline(17,color='#94a3b8',lw=0.5,ls='-.',zorder=1,alpha=0.35)
    ax.axhline(10,color='#94a3b8',lw=0.5,ls='-.',zorder=1,alpha=0.35)
    ax.axvline(0, color='#334155',lw=1.0,ls='-', zorder=2,alpha=0.55)
    ax.set_title(title_str,fontsize=8.5,fontweight='bold',color='white',pad=3,
                 bbox=dict(boxstyle='round,pad=0.25',fc=col,ec='none'))


def _draw_err_scatter(ax, err, h, zc):
    """
    Scatter error vs altitude; fill_betweenx for ±shading.
    Returns emax for xlim (or None if not enough data).
    """
    err = np.asarray(err, dtype=float)
    h   = np.asarray(h,   dtype=float)
    m   = np.isfinite(err) & np.isfinite(h)
    if m.sum() < 3:
        return None
    ax.scatter(err[m], h[m], c=list(zc[m]),
               s=5, alpha=0.82, zorder=3, linewidths=0, marker='o')
    ax.fill_betweenx(h[m], 0, err[m],
                     where=(err[m] > 0), color='#3b82f6', alpha=0.13, zorder=1)
    ax.fill_betweenx(h[m], 0, err[m],
                     where=(err[m] < 0), color='#f87171', alpha=0.13, zorder=1)
    emax = max(float(np.nanpercentile(np.abs(err[m]), 95)) * 1.45, 1e-8)
    ax.set_xlim(-emax, emax)
    mean_e = float(np.nanmean(err[m]))
    std_e  = float(np.nanstd(err[m]))
    ax.text(0.97, 0.03,
            'mean={:+.3g}\nstd={:.3g}'.format(mean_e, std_e),
            transform=ax.transAxes, fontsize=6,
            va='bottom', ha='right', color='#0f172a',
            bbox=dict(boxstyle='round,pad=0.22',fc='white',ec='#e2e8f0',alpha=0.92))
    return emax


# ───────────────────────────────────────────────────────────────────────────
# render_error_panel  — 5-panel (Phase + BA + N + T + P), MOD-3 layout
# ───────────────────────────────────────────────────────────────────────────
def render_error_panel(d, col, title_str, subtitle_str, compact=False):
    """
    MOD-3: 5-panel error figure.
      x-axis  = Error value (variable-specific units, ± symmetric)
      y-axis  = Altitude (km MSL)          ← LEFT
      right   = UTC time ticks             ← RIGHT (annotation style)
    """
    n_panels = 5
    fw = 28 if not compact else 22
    fh = 5.5 if not compact else 4.6
    fig, axes = plt.subplots(1, n_panels, figsize=(fw, fh), facecolor='white')
    fig.subplots_adjust(left=0.06, right=0.88, top=0.83, bottom=0.15, wspace=0.58)

    h   = np.asarray(d['h_dots'], dtype=float)
    lb  = d['labels']
    n   = len(h)
    zc  = _zone_colors(h)
    n_step = max(1, n // 10)

    # per-panel config: MOD-1 adds 'phase' as the first panel
    var_cfg = [
        dict(key='err_Phase', xlabel='Phase Error  (m)',      title='Excess Phase',
             fmt='%.2f'),
        dict(key='err_BA',    xlabel='BA Error  (deg)',        title='Bending Angle',
             fmt='%.4f'),
        dict(key='err_N',     xlabel='N Error  (N-units)',     title='Refractivity',
             fmt='%.2f'),
        dict(key='err_T',     xlabel='T Error  (°C)',          title='Temperature',
             fmt='%.2f'),
        dict(key='err_P',     xlabel='P Error  (hPa)',         title='Pressure',
             fmt='%.3f'),
    ]

    for ax, cfg in zip(axes, var_cfg):
        err = np.asarray(d.get(cfg['key'], np.full(n, np.nan)), dtype=float)
        _style_err_ax(ax, cfg['xlabel'], col, cfg['title'])
        _draw_err_scatter(ax, err, h, zc)
        ax.xaxis.set_major_formatter(ticker.FormatStrFormatter(cfg['fmt']))
        ax.tick_params(axis='x', labelsize=6, labelrotation=28)
        # MOD-3: UTC time ticks on right using the same _ticks() convention
        _ticks(ax, h, lb, fs=5.5, lw=0.7)

    # shared legend
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    leg = [
        Line2D([0],[0],marker='o',color='w',markerfacecolor='#3b82f6',
               markersize=5,label='Stratosphere (>30 km)'),
        Line2D([0],[0],marker='o',color='w',markerfacecolor='#0891b2',
               markersize=5,label='UTLS (17–30 km)'),
        Line2D([0],[0],marker='o',color='w',markerfacecolor='#38bdf8',
               markersize=5,label='Tropopause (10–17 km)'),
        Line2D([0],[0],marker='o',color='w',markerfacecolor='#f87171',
               markersize=5,label='Troposphere (<10 km)'),
        Patch(facecolor='#e0f2fe',edgecolor='none',alpha=0.7,
              label='Tropopause zone 10–17 km'),
        Line2D([0],[0],color='none',marker='|',markeredgecolor='#b45309',
               markersize=7,label='← UTC time (right)'),
    ]
    fig.legend(handles=leg,loc='lower center',ncol=6,fontsize=7,
               framealpha=0.9,edgecolor='#e2e8f0',bbox_to_anchor=(0.5,-0.01))

    fig.suptitle(title_str+'  —  Error = GT − Computed',
                 fontsize=10 if not compact else 9,
                 fontweight='bold',color='#0f172a',y=0.98)
    fig.text(0.5,0.90,subtitle_str,ha='center',fontsize=8,color='#64748b')
    fig.text(0.91,0.86,'UTC\nTime',ha='center',fontsize=8,
             color='#92400e',fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.25',fc='#fffbeb',ec='#d97706',alpha=0.85))
    return fig_to_b64(fig, dpi=120)


# ───────────────────────────────────────────────────────────────────────────
# render_error_single  — one-variable error card for Tab 1, MOD-3 layout
# ───────────────────────────────────────────────────────────────────────────
def render_error_single(d, vid, col, title_str):
    """
    MOD-3: single-variable error panel.
      x-axis  = error value       (variable units, ± symmetric)
      y-axis  = altitude (km)     LEFT
      right   = UTC time ticks    RIGHT  (same _ticks() style)
    """
    key_map = {
        'phase': ('err_Phase', 'Phase Error  (m)',   '%.2f'),
        'ba':    ('err_BA',    'BA Error  (deg)',     '%.4f'),
        'ref':   ('err_N',     'N Error  (N-units)',  '%.2f'),
        'temp':  ('err_T',     'T Error  (°C)',       '%.2f'),
        'pres':  ('err_P',     'P Error  (hPa)',      '%.3f'),
    }
    if vid not in key_map:
        return None
    err_key, xlabel, fmt = key_map[vid]

    h   = np.asarray(d['h_dots'], dtype=float)
    err = np.asarray(d.get(err_key, np.full(len(h), np.nan)), dtype=float)
    lb  = d['labels']
    n   = len(h)
    zc  = _zone_colors(h)

    fig, ax = plt.subplots(1, 1, figsize=(4.6, 5.2), facecolor='white')
    fig.subplots_adjust(left=0.18, right=0.70, top=0.88, bottom=0.13)

    _style_err_ax(ax, xlabel, col,
                  f'Error: GT − Computed  ({title_str})')
    _draw_err_scatter(ax, err, h, zc)
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter(fmt))
    ax.tick_params(axis='x', labelsize=6, labelrotation=28)

    n_step = max(1, n // 10)
    _ticks(ax, h, lb, fs=5.5, lw=0.7)

    ax.text(0.97, 0.97, 'UTC', transform=ax.transAxes,
            fontsize=6, color='#92400e', fontweight='bold',
            ha='right', va='top',
            bbox=dict(boxstyle='round,pad=0.2', fc='#fffbeb',
                      ec='#d97706', alpha=0.85))
    return fig_to_b64(fig, dpi=115)


# ═══════════════════════════════════════════════════════════════════════════
# SECTION I — COMPACT CARD  (Tab 1 / Tab 3)
# ═══════════════════════════════════════════════════════════════════════════
def render_card(d, vdef, col, title_top, title_sub):
    vid  = vdef['vid']
    fig, ax = plt.subplots(1,1,figsize=(4.6,5.4),facecolor='white')
    fig.subplots_adjust(left=0.16,right=0.68,top=0.87,bottom=0.12)

    x_gt = np.asarray(vdef['get_x'](d),dtype=float).ravel()
    y_gt = np.asarray(vdef['get_y'](d),dtype=float).ravel()
    x_cp = y_cp = None
    try:
        cx_fn = vdef.get('get_cx'); cy_fn = vdef.get('get_cy')
        if cx_fn and cy_fn:
            x_cp = np.asarray(cx_fn(d),dtype=float).ravel()
            y_cp = np.asarray(cy_fn(d),dtype=float).ravel()
            if not (len(x_cp) and len(y_cp) and len(x_cp)==len(y_cp)):
                x_cp = y_cp = None
    except Exception as e:
        print(f"    [card {vid} {title_top}] computed: {e}"); x_cp = y_cp = None

    all_x_max=[]; all_x_min=[]
    xf_gt=x_gt[np.isfinite(x_gt)]
    if len(xf_gt):
        all_x_max.append(float(xf_gt.max())); all_x_min.append(float(xf_gt.min()))
    if x_cp is not None:
        xf_cp=x_cp[np.isfinite(x_cp)]
        if len(xf_cp):
            all_x_max.append(float(xf_cp.max())); all_x_min.append(float(xf_cp.min()))

    if vdef['xlim_auto']:
        x_lo=min(all_x_min) if all_x_min else 0
        x_hi=max(all_x_max) if all_x_max else vdef['xlim'][1]
        pad=(x_hi-x_lo)*0.08 if x_hi!=x_lo else 1.0
        xlim=(x_lo-pad if x_lo<0 else 0, x_hi+pad)
    else:
        lo,hi=vdef['xlim']
        if all_x_max: hi=max(hi,max(all_x_max)*1.05)
        if all_x_min and min(all_x_min)<lo: lo=min(all_x_min)*1.05
        xlim=(lo,hi)

    _base_small(ax,vdef['xlabel'],xlim,vdef.get('setup'))

    # Adaptive subsampling: always target ~80 visible dots regardless of arc length.
    # White edge ring makes each dot visually distinct.
    CARD_S    = 18
    n_target  = 80   # aim for this many visible dots
    n_gt      = int(np.isfinite(x_gt).sum()) if len(x_gt) else 1
    CARD_STEP = max(1, n_gt // n_target)

    m_gt=(np.isfinite(x_gt)&np.isfinite(y_gt)&(y_gt>=YLIM[0])&(y_gt<=YLIM[1]))
    if m_gt.sum():
        idx=np.where(m_gt)[0]
        ax.scatter(x_gt[idx[::CARD_STEP]], y_gt[idx[::CARD_STEP]],
                   s=CARD_S, color=GT_COL, alpha=0.90,
                   zorder=3, linewidths=0.5, edgecolors='white',
                   marker='o', label='GT (CDAAC)')

    if x_cp is not None:
        m_cp=(np.isfinite(x_cp)&np.isfinite(y_cp)&(y_cp>=YLIM[0])&(y_cp<=YLIM[1]))
        if m_cp.sum()>2:
            n_cp      = m_cp.sum()
            step_cp   = max(1, n_cp // n_target)
            idx=np.where(m_cp)[0]
            ax.scatter(x_cp[idx[::step_cp]], y_cp[idx[::step_cp]],
                       s=CARD_S, color=COMP_COL, alpha=0.90,
                       zorder=4, linewidths=0.5, edgecolors='white',
                       marker='o', label='Computed')

    ax.legend(fontsize=5.5,loc='upper right',framealpha=0.88,
              edgecolor='#cbd5e1',handlelength=1.2,
              handletextpad=0.4,borderpad=0.4,labelspacing=0.3)

    stat_str=''
    if vid=='ref'  and not np.isnan(float(d.get('N_rms',np.nan))): stat_str=f"N RMS {d['N_rms']:.1f}%"
    elif vid=='temp' and not np.isnan(float(d.get('T_rms',np.nan))): stat_str=f"T RMS {d['T_rms']:.1f} K"
    elif vid=='pres' and not np.isnan(float(d.get('P_rms',np.nan))): stat_str=f"P RMS {d['P_rms']:.1f}%"
    elif vid=='ba'   and not np.isnan(float(d.get('N_rms',np.nan))): stat_str=f"N RMS {d['N_rms']:.1f}%"
    if stat_str:
        ax.text(0.97,0.03,stat_str+'\n8–30 km',transform=ax.transAxes,
                ha='right',va='bottom',fontsize=5.5,
                bbox=dict(boxstyle='round,pad=0.25',fc='#f0fdf4',ec='#86efac',alpha=0.92))

    for hl,region in [(52,'Strat.'),(13,'Tropo.'),(4,'Trop.')]:
        ax.text(-0.14,hl,region,transform=ax.get_yaxis_transform(),
                fontsize=6,color='#94a3b8',ha='right',style='italic',va='center')

    _ticks(ax,d['h_dots'],d['labels'],fs=6.0,lw=0.7)
    ax.set_title(title_top,fontsize=9,fontweight='bold',color='white',pad=0,
                 bbox=dict(boxstyle='round,pad=0.30',fc=col,ec='none'))
    fig.text(0.42,0.916,title_sub,ha='center',fontsize=5.8,color='#64748b',clip_on=False)
    fig.text(0.965,0.91,'UTC',ha='center',fontsize=6,
             color='#92400e',fontweight='bold',clip_on=False)
    return fig_to_b64(fig,dpi=115)


# ═══════════════════════════════════════════════════════════════════════════
# SECTION J — 5-PANEL PHYSICS PLOT  (Tab 2, MOD-2: pure scatter dots)
# ═══════════════════════════════════════════════════════════════════════════
def render_5panel(prn, d, n_cand):
    """
    MOD-2: every data series drawn with ax.scatter(marker='o') — NO ax.plot().
    DOT_S_5P controls marker size; DOT_STEP_5P thins the density so individual
    dots remain visually distinct rather than merging into a solid line.
    """
    fig, axes = plt.subplots(1,5,figsize=(30,11),facecolor='white')
    fig.subplots_adjust(left=0.05,right=0.86,top=0.87,bottom=0.10,wspace=0.72)

    fig.text(0.5,0.957,
             f'GNSS-RO Full-Physics Retrieval  —  GPS {prn}  |  2022-07-04',
             ha='center',fontsize=14,fontweight='bold',
             color='#0f172a',fontfamily='serif')
    fig.text(0.5,0.920,
             f"Location: {d['lat_s']}  {d['lon_s']}   ·   "
             f"{d['t0']} → {d['t1']} UTC  ({d['dur']} s)   ·   "
             f"{d['ndots']} 1-Hz samples   ·   {n_cand} arc(s)   ·   "
             "GT=raw atmPrf (full density)   Comp=pipeline   ·   BA in degrees",
             ha='center',fontsize=9.5,color='#475569')

    h_d = d['h_dots']; utc_labels = d['labels']

    def _sub(mask):
        """Keep 1-in-DOT_STEP_5P points so dots are clearly separated."""
        idx = np.where(mask)[0]
        return idx[::DOT_STEP_5P]

    def _sc5(ax, xdata, ydata, color, label, zorder=3):
        """
        Scatter helper for Tab-2 panels.
        Adaptive subsampling targets ~100 visible dots.
        White edge ring makes each dot visually distinct.
        """
        m = np.isfinite(xdata) & np.isfinite(ydata)
        if m.sum() == 0:
            return
        n_target = 100
        step = max(1, m.sum() // n_target)
        idx = np.where(m)[0][::step]
        ax.scatter(xdata[idx], ydata[idx],
                   s=DOT_S_5P, color=color, marker='o',
                   alpha=0.90, linewidths=0.6,
                   edgecolors='white', zorder=zorder, label=label)

    # ── P1: Excess Phase ──────────────────────────────────────────────────
    # GT: raw conPhs arrays (full density) | Comp: ph_cp_at_h on h_dots
    ax = axes[0]
    L1a  = d['exL1_atm']; L2a=d['exL2_atm']
    pIFa = d['pIF_atm'];  oha=d['oh_atm']
    ph_cp_v = d['ph_cp_at_h']   # Computed phase at h_dots

    xmax = max(float(np.nanmax(L1a[np.isfinite(L1a)]))*1.12
               if np.any(np.isfinite(L1a)) else 30, 30)
    _base_large(ax,'Excess Phase','Excess Phase  (m)',xlim=(0,xmax))
    ax.xaxis.set_major_locator(plt.MultipleLocator(25))

    _sc5(ax, pIFa,        oha,          GT_COL,    'GT φ_IF (conPhs)', zorder=3)
    _sc5(ax, L1a,         oha,          '#f97316', 'GT exL1',          zorder=3)
    _sc5(ax, L2a,         oha,          '#7c3aed', 'GT exL2',          zorder=3)
    _sc5(ax, ph_cp_v,     d['h_dots'],  COMP_COL,  'Comp (h_dots)',    zorder=4)
    ax.legend(fontsize=7.5,loc='upper left',framealpha=0.95,
              edgecolor='#cbd5e1',markerscale=1.4)
    for hl,lb2 in [(52,'Stratosphere'),(13,'Tropopause'),(4,'Troposphere')]:
        ax.text(-0.28,hl,lb2,transform=ax.get_yaxis_transform(),
                fontsize=8,color='#64748b',ha='left',style='italic',va='center')
    _ticks(ax,h_d,utc_labels,fs=8.5,lw=1.0)

    # ── P2: Bending Angle ─────────────────────────────────────────────────
    # GT: raw gt_BA/gt_IH arrays (full density, degrees) | Comp: alpha[good_ba] (degrees)
    ax = axes[1]
    v_gt = (np.isfinite(d['gt_BA'])&(d['gt_BA']>1e-3)&
            np.isfinite(d['gt_IH'])&(d['gt_IH']>=1))
    ba_max_deg = float(np.nanmax(d['gt_BA'][v_gt]))*1.12 if v_gt.sum()>0 else 1.5
    _base_large(ax,'Bending Angle','Bending Angle  (deg)',xlim=(0,ba_max_deg))
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.3f'))
    ax.tick_params(axis='x',labelsize=7.5,labelrotation=20)
    _sc5(ax, d['gt_BA'],             d['gt_IH'],    GT_COL,   'GT (atmPrf, deg)',  zorder=3)
    gb = d['good_ba']
    if gb.sum()>2:
        _sc5(ax, np.abs(d['alpha'][gb]), d['IH_cp'][gb], COMP_COL, 'Computed (deg)', zorder=4)
    ax.legend(fontsize=8.5,loc='upper left',framealpha=0.95,
              edgecolor='#cbd5e1',markerscale=1.4)
    _ticks(ax,h_d,utc_labels,fs=8.5,lw=1.0)

    # ── P3: Refractivity ──────────────────────────────────────────────────
    # GT: raw gt_h/gt_N (full atmPrf density) | Comp: N_abel on h_abel
    ax = axes[2]
    v_gN = (np.isfinite(d['gt_N'])&(d['gt_N']>0)&
            np.isfinite(d['gt_h'])&(d['gt_h']>=0))
    n_max = float(np.nanmax(d['gt_N'][v_gN]))*1.1 if v_gN.sum()>0 else 300
    _base_large(ax,'Refractivity  N','Refractivity  (N-units)',xlim=(0,n_max))
    _sc5(ax, d['gt_N'],    d['gt_h'],    GT_COL,   'GT (atmPrf)',       zorder=3)
    v_ab = (d['N_abel']>0)&np.isfinite(d['h_abel'])
    _sc5(ax, d['N_abel'],  d['h_abel'],  COMP_COL, 'Computed (Abel)',   zorder=4)
    ax.legend(fontsize=8.5,loc='upper left',framealpha=0.95,
              edgecolor='#cbd5e1',markerscale=1.4)
    _stat_box(ax,'N',d['N_rms'],d['N_bias'],'%')
    _ticks(ax,h_d,utc_labels,fs=8.5,lw=1.0)

    # ── P4: Temperature ───────────────────────────────────────────────────
    # GT: raw gt_h/gt_T (full atmPrf density) | Comp: T_C on h_km
    ax = axes[3]
    v_gT = np.isfinite(d['gt_T'])&np.isfinite(d['gt_h'])&(d['gt_h']>=0)
    _base_large(ax,'Temperature','Temperature  (°C)',xlim=(-110,45))
    ax.xaxis.set_major_locator(plt.MultipleLocator(30))
    ax.axvline(0,color='#94a3b8',lw=0.8,ls=':',zorder=2)
    _sc5(ax, d['gt_T'],  d['gt_h'],   GT_COL,   'GT (atmPrf)',             zorder=3)
    v_T = np.isfinite(d['T_C'])&np.isfinite(d['h_km'])&(d['h_km']>=0)
    _sc5(ax, d['T_C'],   d['h_km'],   COMP_COL, 'Computed (hydrostatic)',  zorder=4)
    # Cold-point from raw GT
    T_v = d['gt_T'][v_gT]; h_v = d['gt_h'][v_gT]
    if len(T_v)>0:
        icp=np.nanargmin(T_v)
        ax.annotate(f'Cold point\n{T_v[icp]:.1f}°C @ {h_v[icp]:.0f}km',
                    xy=(T_v[icp],h_v[icp]),
                    xytext=(T_v[icp]+45,h_v[icp]+7),fontsize=8,color='#1d4ed8',
                    arrowprops=dict(arrowstyle='->',color='#3b82f6',lw=1.0),
                    bbox=dict(boxstyle='round,pad=0.3',fc='#eff6ff',ec='#bfdbfe',alpha=0.95))
    ax.legend(fontsize=8.5,loc='upper left',framealpha=0.95,
              edgecolor='#cbd5e1',markerscale=1.4)
    _stat_box(ax,'T',d['T_rms'],d['T_bias'],'K')
    _ticks(ax,h_d,utc_labels,fs=8.5,lw=1.0)

    # ── P5: Pressure ──────────────────────────────────────────────────────
    # GT: raw gt_h/gt_P (full atmPrf density) | Comp: P_hPa on h_km
    ax = axes[4]
    v_gP = (np.isfinite(d['gt_P'])&(d['gt_P']>0)&
            np.isfinite(d['gt_h'])&(d['gt_h']>=0))
    p_max = float(np.nanmax(d['gt_P'][v_gP]))*1.1 if v_gP.sum()>0 else 1000
    _base_large(ax,'Pressure','Pressure  (hPa)',xlim=(0,p_max))
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.0f'))
    _sc5(ax, d['gt_P'],   d['gt_h'],   GT_COL,   'GT (atmPrf)',             zorder=3)
    v_P = (d['P_hPa']>0)&np.isfinite(d['h_km'])
    _sc5(ax, d['P_hPa'],  d['h_km'],   COMP_COL, 'Computed (hydrostatic)',  zorder=4)
    ax.legend(fontsize=8.5,loc='upper left',framealpha=0.95,
              edgecolor='#cbd5e1',markerscale=1.4)
    _stat_box(ax,'P',d['P_rms'],d['P_bias'],'%')
    _ticks(ax,h_d,utc_labels,fs=8.5,lw=1.0)

    fig.text(0.905,0.84,'UTC Time',ha='center',fontsize=10,
             color='#92400e',fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.3',fc='#fffbeb',ec='#d97706',alpha=0.85))
    fig.text(0.5,0.025,
             'Source: CDAAC COSMIC-2 (podTc2 + leoOrb + conPhs + atmPrf)  ·  '
             'GT = raw atmPrf arrays (full density)   Comp = pipeline output  ·  '
             'Adaptive subsampling (~100 dots/series)  ·  '
             'Blue=GT   Red=Computed   ·  BA in degrees   ·  Tropopause 10–17 km shaded',
             ha='center',fontsize=8.5,color='#64748b',style='italic')
    return fig_to_b64(fig,dpi=130)


# ═══════════════════════════════════════════════════════════════════════════
# SECTION K1 — TAB 4: DAILY TEMPERATURE PROFILE (all arcs overlaid per PRN)
# ═══════════════════════════════════════════════════════════════════════════

def render_daily_temp(prn, arc_list, col_prn):
    """
    Full-day temperature profile for one GPS PRN.
    All occultation arcs overlaid on the same axes.

    Layout:
      LEFT panel  : GT Temperature (°C) vs Altitude (km)
                    Each arc = one scatter series, colour = UTC hour (viridis)
      RIGHT panel : Computed Temperature (hydrostatic) vs Altitude (km)
                    Same colour coding by UTC hour
      Shared colorbar on the far right = UTC hour 0–24
      Tropopause band (10–17 km) shaded on both panels
      Cold-point annotated per arc (GT panel only, small dot + time label)

    arc_list : list of (arc_index, result_dict) tuples, sorted by t_mid_hr
    """
    import matplotlib.cm as cm
    import matplotlib.colors as mcolors
    from matplotlib.colorbar import ColorbarBase

    n_arcs = len(arc_list)
    if n_arcs == 0:
        return None

    # ── Figure layout: 2 profile panels + 1 narrow colorbar ─────────────
    fig = plt.figure(figsize=(18, 11), facecolor='white')
    gs  = fig.add_gridspec(1, 3, width_ratios=[8, 8, 0.5],
                           left=0.06, right=0.96, top=0.87, bottom=0.10,
                           wspace=0.30)
    ax_gt   = fig.add_subplot(gs[0])
    ax_cp   = fig.add_subplot(gs[1])
    ax_cbar = fig.add_subplot(gs[2])

    # ── Colour map: UTC hour 0–24 → viridis ──────────────────────────────
    cmap  = cm.get_cmap('viridis', 256)
    norm  = mcolors.Normalize(vmin=0, vmax=24)
    sm    = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    # ── Shared axis styling helper ─────────────────────────────────────────
    def _style(ax, title):
        ax.set_facecolor('#f8fafc')
        for sp in ax.spines.values():
            sp.set_color('#cbd5e1'); sp.set_linewidth(0.8)
        ax.tick_params(axis='both', colors='#334155', labelsize=9,
                       direction='out', length=4, width=0.7)
        ax.grid(color='#e2e8f0', lw=0.6, ls='--', zorder=0)
        ax.set_ylim(YLIM)
        ax.set_xlim(-110, 45)
        ax.set_ylabel('Altitude  (km MSL)', fontsize=11, color='#334155', labelpad=4)
        ax.set_xlabel('Temperature  (°C)',  fontsize=11, color='#334155', labelpad=5)
        ax.xaxis.set_major_locator(plt.MultipleLocator(30))
        ax.yaxis.set_major_locator(plt.MultipleLocator(10))
        ax.yaxis.set_minor_locator(plt.MultipleLocator(5))
        ax.tick_params(axis='y', which='minor', length=2.5, color='#94a3b8')
        ax.axhspan(10, 17, color='#e0f2fe', alpha=0.45, zorder=0, lw=0)
        ax.axhline(17, color='#94a3b8', lw=0.5, ls='-.', alpha=0.5, zorder=1)
        ax.axhline(10, color='#94a3b8', lw=0.5, ls='-.', alpha=0.5, zorder=1)
        ax.axvline(0,  color='#94a3b8', lw=0.7, ls=':',  alpha=0.6, zorder=1)
        ax.set_title(title, fontsize=13, fontweight='bold',
                     color='#0f172a', pad=8)
        # Region labels
        for hl, region in [(52,'Stratosphere'),(13,'Tropopause'),(4,'Troposphere')]:
            ax.text(-0.13, hl, region, transform=ax.get_yaxis_transform(),
                    fontsize=8, color='#94a3b8', ha='right',
                    style='italic', va='center')

    _style(ax_gt, f'GT Temperature  —  GPS {prn}  (all arcs, full day)')
    _style(ax_cp, f'Computed Temperature  —  GPS {prn}  (hydrostatic retrieval)')

    # ── Plot each arc ─────────────────────────────────────────────────────
    cold_pts_gt = []   # (T, h, time_str) for annotation

    for ai, d in arc_list:
        hr    = d['t_mid_hr']
        color = cmap(norm(hr))
        t_lbl = d['t0']           # 'HH:MM:SS'
        n_arc = len(arc_list)

        # Adaptive subsampling — target ~60 dots per arc per panel
        # (so with 10 arcs we get ~600 total dots per panel — legible)
        n_target = max(40, 600 // max(n_arc, 1))

        # ── GT panel ──────────────────────────────────────────────────────
        gt_h = np.asarray(d['gt_h'], dtype=float)
        gt_T = np.asarray(d['gt_T'], dtype=float)
        m_gt = (np.isfinite(gt_h) & np.isfinite(gt_T) &
                (gt_h >= YLIM[0]) & (gt_h <= YLIM[1]))
        if m_gt.sum() > 2:
            step  = max(1, m_gt.sum() // n_target)
            idx_g = np.where(m_gt)[0][::step]
            ax_gt.scatter(gt_T[idx_g], gt_h[idx_g],
                          s=18, color=color, alpha=0.85,
                          linewidths=0.4, edgecolors='white',
                          marker='o', zorder=3)
            # Cold-point
            icp = int(np.nanargmin(gt_T[m_gt]))
            cp_T = float(gt_T[m_gt][icp])
            cp_h = float(gt_h[m_gt][icp])
            ax_gt.plot(cp_T, cp_h, marker='*', ms=9,
                       color=color, zorder=5, markeredgecolor='white',
                       markeredgewidth=0.5)
            cold_pts_gt.append((cp_T, cp_h, t_lbl, color))

        # ── Computed panel ────────────────────────────────────────────────
        T_C  = np.asarray(d['T_C'],  dtype=float)
        h_km = np.asarray(d['h_km'], dtype=float)
        m_cp = (np.isfinite(h_km) & np.isfinite(T_C) &
                (h_km >= YLIM[0]) & (h_km <= YLIM[1]))
        if m_cp.sum() > 2:
            step  = max(1, m_cp.sum() // n_target)
            idx_c = np.where(m_cp)[0][::step]
            ax_cp.scatter(T_C[idx_c], h_km[idx_c],
                          s=18, color=color, alpha=0.85,
                          linewidths=0.4, edgecolors='white',
                          marker='o', zorder=3)
            # Cold-point marker on computed panel
            icp2 = int(np.nanargmin(T_C[m_cp]))
            ax_cp.plot(float(T_C[m_cp][icp2]), float(h_km[m_cp][icp2]),
                       marker='*', ms=9, color=color, zorder=5,
                       markeredgecolor='white', markeredgewidth=0.5)

    # ── Cold-point annotations on GT panel ───────────────────────────────
    # Annotate only if there are ≤12 arcs (to avoid clutter)
    if len(cold_pts_gt) <= 12:
        for cp_T, cp_h, t_lbl, color in cold_pts_gt:
            offset_x = 12 if cp_T < 10 else -12
            ha_ann   = 'left' if offset_x > 0 else 'right'
            ax_gt.annotate(
                t_lbl[:5],           # 'HH:MM'
                xy=(cp_T, cp_h),
                xytext=(offset_x, 4), textcoords='offset points',
                fontsize=6.5, color=color, fontfamily='monospace',
                ha=ha_ann, va='bottom',
                arrowprops=dict(arrowstyle='-', color=color,
                                lw=0.6, alpha=0.7),
                annotation_clip=True)

    # ── Star legend (cold point marker) ──────────────────────────────────
    from matplotlib.lines import Line2D
    star_handle = Line2D([0],[0], marker='*', color='gray', linestyle='none',
                         markersize=8, markeredgecolor='white',
                         markeredgewidth=0.5, label='Cold point per arc')
    for ax in (ax_gt, ax_cp):
        ax.legend(handles=[star_handle], fontsize=8, loc='upper right',
                  framealpha=0.9, edgecolor='#cbd5e1')

    # ── Colorbar: UTC Hour ────────────────────────────────────────────────
    cb = ColorbarBase(ax_cbar, cmap=cmap, norm=norm,
                      orientation='vertical')
    cb.set_label('UTC Hour of Arc', fontsize=10, color='#334155', labelpad=6)
    ax_cbar.tick_params(labelsize=8, colors='#334155')
    # Mark each arc's time on the colorbar
    for ai, d in arc_list:
        ax_cbar.axhline(d['t_mid_hr'], color='white', lw=1.2,
                        alpha=0.7, zorder=4)

    # ── Title ─────────────────────────────────────────────────────────────
    n_gt_arcs  = sum(1 for _,d in arc_list
                     if np.isfinite(d['gt_T']).sum() > 2)
    n_cp_arcs  = sum(1 for _,d in arc_list
                     if np.isfinite(d['T_C']).sum() > 2)
    times_str  = (f"{arc_list[0][1]['t0'][:5]} – "
                  f"{arc_list[-1][1]['t0'][:5]} UTC"
                  if arc_list else "")
    fig.suptitle(
        f'Full-Day Temperature Profiles  —  GPS {prn}  |  2022-07-04',
        fontsize=14, fontweight='bold', color='#0f172a',
        fontfamily='serif', y=0.97)
    fig.text(0.50, 0.915,
             f"{n_arcs} occultations  ·  {times_str}  ·  "
             f"GT arcs: {n_gt_arcs}   Computed arcs: {n_cp_arcs}  ·  "
             "Colour = UTC hour of arc midpoint  ·  ★ = cold point",
             ha='center', fontsize=9.5, color='#475569')
    fig.text(0.50, 0.025,
             'Source: CDAAC COSMIC-2 atmPrf (GT) + hydrostatic retrieval (Computed)  ·  '
             'Tropopause 10–17 km shaded  ·  All occultations for this satellite on 2022-07-04',
             ha='center', fontsize=8.5, color='#64748b', style='italic')

    return fig_to_b64(fig, dpi=125)


# ═══════════════════════════════════════════════════════════════════════════
# SECTION K — MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════════════════
print("="*70)
print("  GNSS-RO Full-Physics Dashboard  —  2022 Day 185  (v7)")
print("  v7: Tab4 Daily Temperature Profile added (all arcs/PRN, colour=UTC hour)")
print("="*70)

print("\nIndexing folders …")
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

print("\nLoading SP3 (once)…")
sp3 = load_sp3_once(LEOORB_DIR)

print("\nMatching events…")
events = scan_events(pod_idx,con_idx,prf_idx)
print(f"  Total events: {len(events)}")

prn_events = defaultdict(list)
for ev in events:
    prn_events[ev['prn']].append(ev)
all_prns = sorted(prn_events.keys())
print(f"  Unique PRNs: {len(all_prns)}")

def _score(path):
    try:
        nc=netcdf_file(path,'r',mmap=False)
        h=nc.variables['MSL_alt'].data.copy().astype(float); h[h<-990]=np.nan
        T=nc.variables['Temp'].data.copy().astype(float);    T[T<-990]=np.nan
        nc.close()
        return int(np.sum(np.isfinite(h)&np.isfinite(T)))
    except: return 0

print("\nScoring best arc per PRN…")
best_idx = {}
for prn in all_prns:
    sc=[ _score(ev['atmPrf']) for ev in prn_events[prn] ]
    best_idx[prn]=int(np.argmax(sc)) if sc else 0

print("\nRunning full pipeline for all events…")
processed = defaultdict(dict); total_ok = 0
for prn in all_prns:
    arcs=prn_events[prn]
    print(f"\n  {prn}  ({len(arcs)} arc(s))")
    for ai,ev in enumerate(arcs):
        print(f"    arc {ai+1}/{len(arcs)}  {ev['hh']}:{ev['mm']} UTC  …",
              end='',flush=True)
        r=process_event(ev,sp3)
        processed[prn][ai]=r
        if r:
            total_ok+=1
            nr=r.get('N_rms',np.nan); tr=r.get('T_rms',np.nan)
            suf=f"  N={nr:.1f}%  T={tr:.1f}K" if not np.isnan(nr) else ''
            print(f"  ✓  {r['ndots']} dots{suf}")
        else:
            print("  ✗")

loaded_prns=[p for p in all_prns
             if any(processed[p].get(ai) for ai in range(len(prn_events[p])))]
print(f"\nProcessed OK: {total_ok} events  |  {len(loaded_prns)} PRNs")

def _best(prn):
    bi=best_idx[prn]
    if processed[prn].get(bi): return processed[prn][bi]
    for ai in range(len(prn_events[prn])):
        if processed[prn].get(ai): return processed[prn][ai]
    return None

# ── Tab 1 render ──────────────────────────────────────────────────────────
print("\nRendering Tab 1 (By Variable)…")
var_cards   = {v['vid']:{} for v in VAR_DEFS}
err_cards_v = {v['vid']:{} for v in VAR_DEFS}
for prn in loaded_prns:
    d=_best(prn)
    if d is None: continue
    col=prn_color(prn,loaded_prns)
    sub=f"{d['t0']} UTC  ·  {d['lat_s']} {d['lon_s']}"
    for vdef in VAR_DEFS:
        try: var_cards[vdef['vid']][prn]=render_card(d,vdef,col,prn,sub)
        except Exception as e: print(f"    ✗ {prn}/{vdef['vid']}: {e}")
        try:
            ec=render_error_single(d,vdef['vid'],col,prn)
            if ec: err_cards_v[vdef['vid']][prn]=ec
        except Exception as e: print(f"    ✗ {prn}/{vdef['vid']}/err: {e}")
    print(f"  {prn}  ✓")

# ── Tab 2 render ──────────────────────────────────────────────────────────
print("\nRendering Tab 2 (By Satellite) 5-panel plots…")
sat_plots={}; sat_err={}; sat_meta={}
for prn in loaded_prns:
    d=_best(prn)
    if d is None: continue
    try:
        nc=len(prn_events[prn])
        sat_plots[prn]=render_5panel(prn,d,nc)
        sat_meta[prn]=dict(
            lat_s=d['lat_s'],lon_s=d['lon_s'],
            t0=d['t0'],t1=d['t1'],dur=d['dur'],ndots=d['ndots'],n_cand=nc,
            N_rms=d.get('N_rms',np.nan),N_bias=d.get('N_bias',np.nan),
            T_rms=d.get('T_rms',np.nan),T_bias=d.get('T_bias',np.nan),
            P_rms=d.get('P_rms',np.nan),P_bias=d.get('P_bias',np.nan))
        col2=prn_color(prn,loaded_prns)
        sat_err[prn]=render_error_panel(
            d,col2,prn,
            f"{d['t0']}–{d['t1']} UTC  ·  {d['lat_s']} {d['lon_s']}  ·  {nc} arc(s)",
            compact=False)
        print(f"  {prn}  ✓")
    except Exception as e:
        print(f"  {prn}  ✗  {e}")

# ── Tab 3 render ──────────────────────────────────────────────────────────
print("\nRendering Tab 3 (By Occultation)…")
occ_cards     = defaultdict(lambda: defaultdict(dict))
occ_err_cards = defaultdict(lambda: defaultdict(dict))   # NEW: per-arc error cards
occ_meta      = defaultdict(dict)
for prn in all_prns:
    col=prn_color(prn,all_prns)
    for ai,ev in enumerate(prn_events[prn]):
        d=processed[prn].get(ai)
        if d is None: continue
        occ_meta[prn][ai]=dict(
            t0=d['t0'],t1=d['t1'],dur=d['dur'],ndots=d['ndots'],
            lat_s=d['lat_s'],lon_s=d['lon_s'],
            N_rms=d.get('N_rms',np.nan),T_rms=d.get('T_rms',np.nan))
        for vdef in VAR_DEFS:
            vid=vdef['vid']
            # Profile card (GT + Computed)
            try:
                occ_cards[prn][ai][vid]=render_card(
                    d,vdef,col,f"Arc {ai+1}",
                    f"{d['t0']} UTC  ·  {d['lat_s']} {d['lon_s']}")
            except Exception as e:
                print(f"    ✗ {prn} arc{ai+1}/{vid}: {e}")
            # Error card (GT − Computed, MOD-3 orientation)  ← NEW
            try:
                ec=render_error_single(d,vid,col,f"{prn} Arc {ai+1}")
                if ec: occ_err_cards[prn][ai][vid]=ec
            except Exception as e:
                print(f"    ✗ {prn} arc{ai+1}/{vid}/err: {e}")
    ok=sum(1 for ai in range(len(prn_events[prn])) if processed[prn].get(ai))
    if ok: print(f"  {prn}  {ok}/{len(prn_events[prn])} arcs  ✓")

total_rendered=sum(
    sum(1 for ai in range(len(prn_events[p])) if processed[p].get(ai))
    for p in all_prns)

# ── Tab 4 render — Daily temperature profile per PRN ─────────────────────
print("\nRendering Tab 4 (Daily Temperature Profile per PRN)…")
daily_temp_plots = {}          # prn → b64 image
daily_temp_meta  = {}          # prn → {n_arcs, t_first, t_last}

for prn in all_prns:
    n_a = len(prn_events[prn])
    # Collect all successfully processed arcs, sorted by midpoint UTC hour
    arc_list = []
    for ai in range(n_a):
        d = processed[prn].get(ai)
        if d is None: continue
        arc_list.append((ai, d))
    # Sort by arc midpoint time
    arc_list.sort(key=lambda x: x[1]['t_mid_hr'])
    if not arc_list: continue
    try:
        col_prn = prn_color(prn, all_prns)
        img = render_daily_temp(prn, arc_list, col_prn)
        if img:
            daily_temp_plots[prn] = img
            daily_temp_meta[prn]  = dict(
                n_arcs  = len(arc_list),
                t_first = arc_list[0][1]['t0'],
                t_last  = arc_list[-1][1]['t0'],
                n_gt    = sum(1 for _,d in arc_list
                              if np.isfinite(d['gt_T']).sum()>2),
                n_cp    = sum(1 for _,d in arc_list
                              if np.isfinite(d['T_C']).sum()>2),
            )
            print(f"  {prn}  ✓  {len(arc_list)} arcs")
    except Exception as e:
        print(f"  {prn}  ✗  {e}")


# ═══════════════════════════════════════════════════════════════════════════
# SECTION L — BUILD HTML
# ═══════════════════════════════════════════════════════════════════════════
print("\nBuilding HTML…")

val_rows=""
for prn in loaded_prns:
    m=sat_meta.get(prn,{})
    def _p(v): return f"{v:.1f}%" if not np.isnan(float(v)) else '—'
    def _k(v): return f"{v:.1f} K" if not np.isnan(float(v)) else '—'
    val_rows+=(f'<tr>'
        f'<td style="font-weight:700;font-family:monospace;color:{prn_color(prn,loaded_prns)}">{prn}</td>'
        f'<td>{m.get("t0","—")}</td><td>{m.get("lat_s","—")}</td>'
        f'<td>{m.get("lon_s","—")}</td><td>{m.get("dur","—")} s</td>'
        f'<td class="vn">{_p(m.get("N_rms",np.nan))}</td>'
        f'<td class="vn">{_p(m.get("N_bias",np.nan))}</td>'
        f'<td class="vn">{_k(m.get("T_rms",np.nan))}</td>'
        f'<td class="vn">{_k(m.get("T_bias",np.nan))}</td>'
        f'<td class="vn">{_p(m.get("P_rms",np.nan))}</td>'
        f'<td class="vn">{_p(m.get("P_bias",np.nan))}</td></tr>\n')

# ── Tab 1 HTML ─────────────────────────────────────────────────────────────
var_tabs_html=var_panels_html=""
for vi,vdef in enumerate(VAR_DEFS):
    vid=vdef['vid']
    at ='vtab-active'  if vi==0 else ''
    ap ='vpane-active' if vi==0 else ''
    var_tabs_html+=(f'<button class="vtab {at}" onclick="switchVar(\'{vid}\')" '
                    f'id="vtab-{vid}">{vdef["label"]}</button>\n')
    grid=""
    for prn in loaded_prns:
        if prn not in var_cards[vid]: continue
        m=sat_meta.get(prn,{}); col=prn_color(prn,loaded_prns)
        eb64=err_cards_v.get(vid,{}).get(prn,'')
        err_html=(
            f'<div class="card-err-hdr">Error = GT − Computed  '
            f'(Alt on y-axis · {vdef["label"]} error on x-axis · UTC time on right)</div>'
            f'<img src="data:image/png;base64,{eb64}" alt="{prn} {vid} err" loading="lazy" style="width:100%"/>'
            if eb64 else '')
        grid+=(f'<div class="sgrid-card">'
               f'<div class="sgrid-hdr" style="background:{col}">'
               f'<span class="sgrid-prn">{prn}</span>'
               f'<span class="sgrid-sub">{m.get("lat_s","?")} {m.get("lon_s","?")}</span></div>'
               f'<img src="data:image/png;base64,{var_cards[vid][prn]}" alt="{prn}" loading="lazy"/>'
               f'{err_html}</div>')
    var_panels_html+=(f'<div class="vpane {ap}" id="vpane-{vid}">'
        f'<div class="grid-info"><b>{len(var_cards[vid])}</b> GPS PRNs &nbsp;·&nbsp; '
        f'{vdef["label"]} &nbsp;·&nbsp; Best arc per PRN &nbsp;·&nbsp; '
        f'Blue=GT · Red=Computed · Error: Alt(y) × Error-value(x) × UTC-time(right)</div>'
        f'<div class="sgrid">{grid}</div></div>')

# ── Tab 2 HTML ─────────────────────────────────────────────────────────────
sat_nav_html=sat_sections_html=""
for prn in loaded_prns:
    m=sat_meta.get(prn,{}); col=prn_color(prn,loaded_prns)
    sat_nav_html+=(f'<button class="sat-nav-btn" style="border-color:{col};color:{col}" '
                   f'onclick="jumpSat(\'{prn}\')">{prn}</button>\n')
    img_html=(f'<img src="data:image/png;base64,{sat_plots[prn]}" alt="{prn}" loading="lazy"/>'
              if prn in sat_plots else '<p style="color:#dc2626;padding:12px">Render failed</p>')
    err_img_html=(f'<img src="data:image/png;base64,{sat_err[prn]}" alt="{prn} err" loading="lazy"/>'
                  if prn in sat_err else '')
    def _s(v,f): return f%v if not np.isnan(float(v)) else '—'
    sat_sections_html+=(
        f'<section id="sat-{prn}" class="sat-section">'
        f'<div class="sat-hdr">'
        f'<div class="sat-badge" style="background:{col}">{prn}</div>'
        f'<div class="meta-row">'
        f'<span class="ml"><span class="mk">Time</span><span class="mv">{m.get("t0","?")} → {m.get("t1","?")} UTC</span></span>'
        f'<span class="ml"><span class="mk">Dur</span><span class="mv">{m.get("dur","?")} s</span></span>'
        f'<span class="ml"><span class="mk">Loc</span><span class="mv">{m.get("lat_s","?")} {m.get("lon_s","?")}</span></span>'
        f'<span class="ml"><span class="mk">Arcs</span><span class="mv">{m.get("n_cand","?")} today</span></span>'
        f'<span class="ml"><span class="mk">N RMS</span><span class="mv vn">{_s(m.get("N_rms",np.nan),"%.1f%%")}</span></span>'
        f'<span class="ml"><span class="mk">T RMS</span><span class="mv vt">{_s(m.get("T_rms",np.nan),"%.1f K")}</span></span>'
        f'<span class="ml"><span class="mk">P RMS</span><span class="mv vp">{_s(m.get("P_rms",np.nan),"%.1f%%")}</span></span>'
        f'</div></div>'
        f'<div class="sat-plot">{img_html}</div>'
        f'<div class="sat-err-hdr">Error = GT − Computed  '
        f'(Altitude on y-axis · Error value on x-axis · UTC time ticks on right)</div>'
        f'<div class="sat-err-plot">{err_img_html}</div></section>')

# ── Tab 3 HTML ─────────────────────────────────────────────────────────────
occ_prn_btns=occ_var_btns=occ_panels_html=""
first_prn=all_prns[0] if all_prns else ""
for pi,prn in enumerate(all_prns):
    col=prn_color(prn,all_prns); act='occ-prn-active' if pi==0 else ''
    n_a=len(prn_events[prn])
    n_ok=sum(1 for ai in range(n_a) if processed[prn].get(ai))
    occ_prn_btns+=(f'<button class="occ-prn-btn {act}" '
                   f'style="border-color:{col};--prn-col:{col}" '
                   f'onclick="switchOccPrn(\'{prn}\')" id="oppb-{prn}">'
                   f'{prn}<span class="arc-badge">{n_ok}/{n_a}</span></button>\n')
for vi,vdef in enumerate(VAR_DEFS):
    act='occ-var-active' if vi==0 else ''
    occ_var_btns+=(f'<button class="occ-var-btn {act}" '
                   f'onclick="switchOccVar(\'{vdef["vid"]}\')" '
                   f'id="ovb-{vdef["vid"]}">{vdef["label"]}</button>\n')
for pi,prn in enumerate(all_prns):
    col=prn_color(prn,all_prns); act_pp='occ-prn-pane-active' if pi==0 else ''
    n_a=len(prn_events[prn]); var_sub=""
    for vi,vdef in enumerate(VAR_DEFS):
        vid=vdef['vid']; act_vp='occ-var-pane-active' if vi==0 else ''; grid=""
        for ai in range(n_a):
            d=processed[prn].get(ai)
            if d is None: continue
            if vid not in occ_cards[prn].get(ai,{}): continue
            m=occ_meta[prn].get(ai,{}); b64=occ_cards[prn][ai][vid]
            nr=m.get('N_rms',np.nan); tr=m.get('T_rms',np.nan)
            stats_div=(f'<div class="arc-stats">N={nr:.1f}%  T={tr:.1f}K</div>'
                       if not np.isnan(nr) else '')
            # Error card for this arc × variable  ← NEW
            eb64=occ_err_cards[prn][ai].get(vid,'')
            err_html=(
                f'<div class="card-err-hdr">Error = GT − Computed  '
                f'(Alt on y · {vdef["label"]} error on x · UTC time on right)</div>'
                f'<img src="data:image/png;base64,{eb64}" '
                f'alt="{prn} arc{ai+1} {vid} err" loading="lazy" style="width:100%"/>'
                if eb64 else '')
            grid+=(f'<div class="sgrid-card">'
                   f'<div class="sgrid-hdr" style="background:{col}">'
                   f'<span class="sgrid-prn">Arc {ai+1}</span>'
                   f'<span class="sgrid-sub">{m.get("t0","?")} UTC</span></div>'
                   f'<div class="arc-loc">{m.get("lat_s","?")} {m.get("lon_s","?")} · '
                   f'{m.get("dur","?")} s · {m.get("ndots","?")} dots</div>'
                   f'{stats_div}'
                   f'<img src="data:image/png;base64,{b64}" '
                   f'alt="{prn} arc {ai+1}" loading="lazy"/>'
                   f'{err_html}</div>')
        n_ok2=sum(1 for ai in range(n_a) if ai in occ_cards[prn] and vid in occ_cards[prn][ai])
        var_sub+=(f'<div class="occ-var-pane {act_vp}" id="ovp-{prn}-{vid}">'
                  f'<div class="grid-info"><b>{prn}</b> · <b>{n_ok2}</b> arcs · '
                  f'{vdef["label"]} · 1 Hz dots · '
                  f'Profile above + Error below each arc</div>'
                  f'<div class="sgrid">{grid}</div></div>')
    occ_panels_html+=f'<div class="occ-prn-pane {act_pp}" id="opp-{prn}">{var_sub}</div>'

# ── Tab 4 HTML ─────────────────────────────────────────────────────────────
dt_nav_html = dt_sections_html = ""
for prn in all_prns:
    if prn not in daily_temp_plots: continue
    col = prn_color(prn, all_prns)
    m   = daily_temp_meta.get(prn, {})
    dt_nav_html += (
        f'<button class="sat-nav-btn" style="border-color:{col};color:{col}" '
        f'onclick="jumpDT(\'{prn}\')">{prn}</button>\n')
    img_html = (
        f'<img src="data:image/png;base64,{daily_temp_plots[prn]}" '
        f'alt="{prn} daily temp" loading="lazy"/>')
    dt_sections_html += (
        f'<section id="dt-{prn}" class="sat-section">'
        f'<div class="sat-hdr">'
        f'<div class="sat-badge" style="background:{col}">{prn}</div>'
        f'<div class="meta-row">'
        f'<span class="ml"><span class="mk">Arcs</span>'
        f'<span class="mv">{m.get("n_arcs","?")} occultations</span></span>'
        f'<span class="ml"><span class="mk">Time span</span>'
        f'<span class="mv">{m.get("t_first","?")} → {m.get("t_last","?")} UTC</span></span>'
        f'<span class="ml"><span class="mk">GT arcs</span>'
        f'<span class="mv vn">{m.get("n_gt","?")}</span></span>'
        f'<span class="ml"><span class="mk">Computed arcs</span>'
        f'<span class="mv vt">{m.get("n_cp","?")}</span></span>'
        f'</div></div>'
        f'<div class="sat-plot">{img_html}</div>'
        f'</section>\n')
html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width,initial-scale=1.0"/>
  <title>GNSS-RO Full-Physics Dashboard — 2022 Day 185</title>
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
    .mode-tab{{height:52px;padding:0 16px;font-size:13px;font-weight:600;color:#94a3b8;
               background:transparent;border:none;cursor:pointer;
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
    .arc-stats{{font-size:9px;color:#059669;padding:2px 9px;background:#ecfdf5;
                border-bottom:1px solid #d1fae5;font-family:monospace;font-weight:600}}
    .sgrid-card img{{width:100%;height:auto;display:block}}
    .grid-info{{font-size:12px;color:#64748b;margin-bottom:11px;padding:7px 12px;
                background:white;border-radius:8px;border:1px solid #e2e8f0}}
    .grid-info b{{color:#1d4ed8}}
    .var-wrap{{max-width:1900px;margin:0 auto;padding:16px 16px 60px}}
    .view-hdr{{text-align:center;margin-bottom:14px}}
    .view-hdr h2{{font-size:18px;font-weight:800;color:#0f172a}}
    .view-hdr p{{font-size:12.5px;color:#64748b;margin-top:4px}}
    .vtabs{{display:flex;gap:7px;justify-content:center;flex-wrap:wrap;margin-bottom:16px}}
    .vtab{{padding:7px 17px;border-radius:8px;font-size:12.5px;font-weight:600;
           cursor:pointer;border:1.5px solid #cbd5e1;background:white;color:#475569;transition:all .15s}}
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
                  font-family:monospace;cursor:pointer;background:white;
                  border:1.5px solid;transition:opacity .15s}}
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
    .sat-plot{{padding:4px 3px 3px}}
    .sat-plot img{{width:100%;height:auto;display:block}}
    .val-section{{max-width:1900px;margin:0 auto 40px;padding:0 16px}}
    .val-table-wrap{{background:white;border-radius:12px;border:1px solid #e2e8f0;
                     box-shadow:0 1px 6px rgba(0,0,0,.05);overflow:auto}}
    .val-table{{width:100%;border-collapse:collapse;font-size:12px}}
    .val-table th{{background:#0f172a;color:#f1f5f9;padding:8px 12px;font-size:11px;
                   text-transform:uppercase;letter-spacing:.05em;text-align:left;white-space:nowrap}}
    .val-table td{{padding:6px 12px;border-bottom:1px solid #f1f5f9;white-space:nowrap}}
    .val-table tr:hover td{{background:#f8fafc}}
    .val-hdr{{display:flex;justify-content:space-between;align-items:center;
              padding:10px 0 8px;flex-wrap:wrap;gap:8px}}
    .val-hdr h3{{font-size:15px;font-weight:700;color:#0f172a}}
    .val-hdr p{{font-size:11.5px;color:#64748b}}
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
    .occ-var-btn{{padding:5px 13px;border-radius:7px;font-size:12px;font-weight:600;
                  cursor:pointer;border:1.5px solid #cbd5e1;background:white;color:#475569;transition:all .15s}}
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
  <div class="tb-title">GNSS-RO &nbsp;<span>2022 · Day 185</span>
    <small>Full Physics Pipeline  v2</small></div>
  <div class="mode-tabs">
    <button class="mode-tab active" id="tab-var" onclick="switchMode('var')">📊 By Variable</button>
    <button class="mode-tab" id="tab-sat" onclick="switchMode('sat')">🛰️ By Satellite</button>
    <button class="mode-tab" id="tab-occ" onclick="switchMode('occ')">🌍 By Occultation</button>
    <button class="mode-tab" id="tab-dt"  onclick="switchMode('dt')">🌡️ Daily T Profile</button>
  </div>
  <div class="tb-spacer"></div>
  <div class="tb-stats">
    <span><b>{len(loaded_prns)}</b> PRNs</span>
    <span><b>{total_ok}</b> Events</span>
    <span><b>{total_rendered}</b> Rendered</span>
    <span style="color:#f97316"><b>🔵</b>GT &nbsp;<b>🔴</b>Computed</span>
    <span><b>2022-07-04</b></span>
  </div>
</div></div>

<!-- ══ Tab 1: By Variable ══════════════════════════════════════════════ -->
<div class="view active" id="view-var">
  <div class="var-wrap">
    <div class="view-hdr">
      <h2>By Variable — One plot per GPS PRN</h2>
      <p>Best arc per PRN · 1 Hz dots · Right label = UTC time · Error panel: Alt(y) × Error(x) × UTC-time(right)</p>
    </div>
    <div class="vtabs">{var_tabs_html}</div>
    {var_panels_html}
  </div>
</div>

<!-- ══ Tab 2: By Satellite ═════════════════════════════════════════════ -->
<div class="view" id="view-sat">
  <div class="sat-subnav">
    <span class="snav-lbl">Jump to PRN →</span>
    {sat_nav_html}
  </div>
  <div class="sat-wrap">
    <div class="val-section">
      <div class="val-hdr">
        <h3>Validation Summary  (8–30 km UTLS)</h3>
        <p>Blue = CDAAC GT &nbsp;|&nbsp; Red = Full pipeline  (podTc2 + leoOrb + Abel + Hydrostatic)</p>
      </div>
      <div class="val-table-wrap">
        <table class="val-table">
          <thead><tr>
            <th>PRN</th><th>UTC Start</th><th>Lat</th><th>Lon</th><th>Duration</th>
            <th>N RMS</th><th>N Bias</th><th>T RMS</th><th>T Bias</th>
            <th>P RMS</th><th>P Bias</th>
          </tr></thead>
          <tbody>{val_rows}</tbody>
        </table>
      </div>
    </div>
    <div class="sat-sections">{sat_sections_html}</div>
  </div>
</div>

<!-- ══ Tab 3: By Occultation ═══════════════════════════════════════════ -->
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

<!-- ══ Tab 4: Daily Temperature Profile ════════════════════════════════ -->
<div class="view" id="view-dt">
  <div class="sat-subnav">
    <span class="snav-lbl">Jump to PRN →</span>
    {dt_nav_html}
  </div>
  <div class="sat-wrap">
    <div class="val-hdr" style="padding:12px 0 8px">
      <h3>Full-Day Temperature Profile — All occultations per satellite</h3>
      <p>GT (blue-toned) = CDAAC atmPrf raw retrieval &nbsp;|&nbsp;
         Computed (red-toned) = Hydrostatic integration &nbsp;|&nbsp;
         Colour = UTC hour of arc &nbsp;|&nbsp; ★ = cold-point per arc</p>
    </div>
    <div class="sat-sections">{dt_sections_html}</div>
  </div>
</div>

<div class="page-footer">
  CDAAC COSMIC-2 NRT · 2022-07-04 (Day 185) ·
  Full pipeline: podTc2 + leoOrb SP3 → BA → Abel → Hydrostatic ·
  MOD-1: Phase error added · MOD-2: Tab2 pure scatter dots ·
  MOD-3: Error plots — Altitude(y-left) × Error(x) × UTC-time(y-right) · BA in degrees ·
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
  function jumpDT(prn){{
    switchMode('dt');
    setTimeout(()=>{{
      const el=document.getElementById('dt-'+prn);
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

with open(OUT_HTML,'w',encoding='utf-8') as f:
    f.write(html)

sz=os.path.getsize(OUT_HTML)/1e6
n1=sum(len(var_cards[v['vid']]) for v in VAR_DEFS)
n2=len(sat_plots); n3=total_rendered*len(VAR_DEFS)
n3_err=sum(len(occ_err_cards[p][ai]) for p in all_prns
           for ai in occ_err_cards[p])
print(f"\n{'='*70}")
print(f"  OUTPUT : {OUT_HTML}")
print(f"  Size   : {sz:.1f} MB")
print(f"  Tab 1  : {n1:>5} profile cards + {n1} error cards  ({len(loaded_prns)} PRNs × {len(VAR_DEFS)} vars)")
print(f"  Tab 2  : {n2:>5} 5-panel plots (distinct scatter dots s=28 step=8) + {len(sat_err)} error panels")
print(f"  Tab 3  : {n3:>5} profile cards + {n3_err} error cards  ({total_rendered} arcs × {len(VAR_DEFS)} vars)")
print(f"  Total images : {n1*2+n2+len(sat_err)+n3+n3_err:>5}")
print(f"{'='*70}")
print("\n  v4 changes:")
print("  ✓  Tab 3 — error card (GT−Computed) now shown below every arc profile card")
print("  ✓  Tab 1 / Tab 3 — profile dots upgraded: s=18, step=6, white edge ring")
print("  ✓  Tab 2 — distinct dots: s=28, step=8, white edge ring  (unchanged from v3)")
print("\n  Open the HTML in any browser — fully self-contained.")