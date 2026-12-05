"""
Dataset 4 V2 — Robust cleaning with:
  1. Strict monotonic time enforcement (sort by lineno, enforce time_ms only increases)
  2. Rolling-window local outlier removal (Z-score per channel)  
  3. SOC monotonic constraint enforcement post-filter
  4. All 8 plots regenerated clean
"""

import re, sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from io import BytesIO
import xlsxwriter

from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_FILE = str(REPO_ROOT / "data" / "CoolTerm_Capture_Dataset4.txt")  # Place raw CoolTerm capture here if re-running
OUT_FILE = str(REPO_ROOT / "data" / "Dataset_4_single_cell_discharge_v2.xlsx")

DATA_ROW = re.compile(r'^(\d+),(\d+),(\w+),(ON|OFF),([\d.]+),([-\d.]+),([-\d.]+),([\d.]+),([\d.]+),(\d+),(\d+),(\d+),([\d.]+),([\d.]+)')
CKPT_ROW = re.compile(r'^#CHECKPOINT,(.+)')
CKPT_COLS = ["ckpt_idx","target_V","ckpt_time_ms","V_ON","I_ON","V_OFF","I_OFF","Rdyn_ohm","SOC_at_ckpt","cap_Ah_at_ckpt"]

# ─── PARSE ───────────────────────────────────────────────────
def parse_raw(filepath):
    rows, ckpts, issues = [], [], []
    with open(filepath, encoding='utf-8', errors='replace') as f:
        for lineno, raw in enumerate(f, 1):
            line = raw.strip()
            if not line or line.startswith('#'):
                m = CKPT_ROW.match(line)
                if m:
                    parts = m.group(1).split(',')
                    if len(parts) == 10:
                        try:
                            ckpts.append({CKPT_COLS[i]: float(parts[i]) for i in range(10)})
                        except: pass
                continue
            m = DATA_ROW.match(line)
            if not m:
                issues.append(f"L{lineno}: {line[:90]}")
                continue
            v = m.groups()
            rows.append({
                'lineno': lineno,
                'time_ms': int(v[0]), 'cycle': int(v[1]),
                'state': v[2], 'load_state': v[3],
                'voltage_V': float(v[4]), 'current_mA': float(v[5]), 'power_mW': float(v[6]),
                'cell_temp_C': float(v[7]), 'ambient_temp_C': float(v[8]),
                'cell_raw': int(v[9]), 'ambient_raw': int(v[10]), 'vcc_mV': int(v[11]),
                'SOC_percent': float(v[12]), 'discharged_Ah': float(v[13])
            })
    df = pd.DataFrame(rows)
    ck = pd.DataFrame(ckpts, columns=CKPT_COLS) if ckpts else pd.DataFrame(columns=CKPT_COLS)
    return df, ck, issues

# ─── CLEAN ───────────────────────────────────────────────────
def rolling_zscore_mask(series, window=40, thresh=3.5):
    """Returns boolean mask: True = outlier"""
    roll_med = series.rolling(window, center=True, min_periods=5).median()
    roll_std = series.rolling(window, center=True, min_periods=5).std()
    roll_std = roll_std.replace(0, np.nan).ffill().bfill()
    z = ((series - roll_med) / roll_std).abs()
    return z > thresh

def clean_all(df_raw, ckpts):
    removal_log = {}

    # ── Step 0: Separate by state ──────────────────────────────
    # Sort by lineno (file = true time order)
    df_all = df_raw.sort_values('lineno').reset_index(drop=True)

    # ── Step 1: Fix state typo ─────────────────────────────────
    typo_mask = df_all['state'].str.contains('RUN') & ~df_all['state'].eq('RUNNING')
    df_all.loc[typo_mask, 'state'] = 'RUNNING'
    removal_log['state_typo_fixed'] = int(typo_mask.sum())

    # ── Step 2: RUNNING rows only for main cleaning ────────────
    run_mask = df_all['state'] == 'RUNNING'
    df_run = df_all[run_mask].copy().reset_index(drop=True)

    # ── Step 3: Enforce monotonic time (by lineno order) ──────
    # time_ms must not go backward by more than 2000ms
    t0 = df_run['time_ms'].iloc[0]
    running_max = df_run['time_ms'].cummax()
    # Allow ±2000ms jitter but not big backward jumps
    bad_time = df_run['time_ms'] < (running_max - 2000)
    removal_log['non_monotonic_time'] = int(bad_time.sum())
    df_run = df_run[~bad_time].reset_index(drop=True)
    print(f"  Step 3: Removed {removal_log['non_monotonic_time']} non-monotonic time rows")

    # ── Step 4: Global physical range filter ──────────────────
    global_ranges = {
        'voltage_V':      (3.20,  4.50),   # tighter — running cell can't be < 3.2V until cutoff zone
        'current_mA':     (50.0,  450.0),  # continuous load, can't be < 50 or > 450
        'power_mW':       (100.0, 1700.0),
        'cell_temp_C':    (15.0,  60.0),
        'ambient_temp_C': (10.0,  60.0),
        'vcc_mV':         (4800,  5400),
        'SOC_percent':    (0.0,   100.0),
        'discharged_Ah':  (-0.001, 2.0),
    }
    global_bad = pd.Series(False, index=df_run.index)
    for col, (lo, hi) in global_ranges.items():
        oob = (df_run[col] < lo) | (df_run[col] > hi)
        global_bad |= oob
    removal_log['global_range'] = int(global_bad.sum())
    df_run = df_run[~global_bad].reset_index(drop=True)
    print(f"  Step 4: Removed {removal_log['global_range']} global range violations")

    # ── Step 5: Rolling Z-score outlier removal ────────────────
    outlier_channels = ['voltage_V', 'current_mA', 'SOC_percent', 'cell_temp_C', 'ambient_temp_C']
    combined_outlier = pd.Series(False, index=df_run.index)
    for col in outlier_channels:
        mask = rolling_zscore_mask(df_run[col], window=40, thresh=4.0)
        combined_outlier |= mask
        if mask.sum():
            print(f"    Rolling Z outlier in '{col}': {mask.sum()} rows")
    removal_log['rolling_zscore'] = int(combined_outlier.sum())
    df_run = df_run[~combined_outlier].reset_index(drop=True)
    print(f"  Step 5: Removed {removal_log['rolling_zscore']} rolling Z-score outliers")

    # ── Step 6: SOC monotonic enforcement ─────────────────────
    # SOC should only decrease; allow small upward steps (OCV re-init at checkpoints ≤ 2%)
    soc = df_run['SOC_percent'].values.copy()
    bad_soc_idx = []
    soc_running_min = soc[0]
    for i in range(1, len(soc)):
        if soc[i] > soc_running_min + 2.0:   # more than 2% above running min = outlier
            bad_soc_idx.append(i)
        else:
            soc_running_min = min(soc_running_min, soc[i])  # update min
    removal_log['soc_monotonic'] = len(bad_soc_idx)
    df_run = df_run.drop(index=bad_soc_idx).reset_index(drop=True)
    print(f"  Step 6: Removed {removal_log['soc_monotonic']} SOC monotonic violations")

    # ── Step 7: Recalculate derived columns ───────────────────
    t0_ms = df_run['time_ms'].iloc[0]
    df_run['time_s']   = ((df_run['time_ms'] - t0_ms) / 1000.0).round(3)
    df_run['time_min'] = (df_run['time_s'] / 60.0).round(4)
    df_run['time_hr']  = (df_run['time_s'] / 3600.0).round(6)
    df_run['power_mW'] = (df_run['voltage_V'] * df_run['current_mA']).round(3)

    # ── Step 8: Build All-States df ───────────────────────────
    # Keep diagnostic_off and cutoff rows as-is (they're clean, short, and needed)
    df_other = df_all[df_all['state'] != 'RUNNING'].copy()
    t0_ms_all = df_all['time_ms'].iloc[0]
    df_other['time_s']   = ((df_other['time_ms'] - t0_ms_all) / 1000.0).round(3)
    df_other['time_min'] = (df_other['time_s'] / 60.0).round(4)
    df_other['time_hr']  = (df_other['time_s'] / 3600.0).round(6)
    df_other['power_mW'] = 0.0  # load is off

    df_all_clean = pd.concat([df_run, df_other]).sort_values('time_ms').reset_index(drop=True)

    print(f"\n  Final RUNNING rows: {len(df_run)}")
    print(f"  Final ALL rows:     {len(df_all_clean)}")

    return df_run, df_all_clean, removal_log

# ─── PLOTS ───────────────────────────────────────────────────
PLOT_STYLE = {
    'figure.facecolor': '#FAFAFA',
    'axes.facecolor':   '#F5F5F5',
    'axes.grid': True,
    'grid.color': '#DDDDDD',
    'grid.linewidth': 0.5,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'font.family': 'DejaVu Sans',
    'font.size': 9,
}

def fig_to_bytes(fig):
    buf = BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    return buf

def make_plots(df_run, df_all, ckpts):
    plt.rcParams.update(PLOT_STYLE)
    plots = []
    t = df_run['time_hr']

    # Checkpoint vertical line positions
    ckpt_times_hr = []
    if not ckpts.empty:
        for _, row in ckpts.iterrows():
            match = df_all[df_all['time_ms'] >= row['ckpt_time_ms']].head(1)
            if not match.empty:
                ckpt_times_hr.append(match['time_hr'].values[0])

    def add_ckpt(ax):
        for i, ct in enumerate(ckpt_times_hr):
            lbl = f'CP{i+1}' if i < 5 else None
            ax.axvline(ct, color='#FF7043', lw=0.9, ls='--', alpha=0.75)
            if lbl:
                ax.text(ct+0.01, ax.get_ylim()[1]*0.97, lbl, color='#FF7043',
                        fontsize=7, va='top')

    # 1. Voltage vs Time
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(t, df_run['voltage_V'], color='#1565C0', lw=0.7, label='Cell Voltage')
    ax.set(xlabel='Time (hr)', ylabel='Voltage (V)',
           title='Cell Voltage vs Time — Dataset 4', xlim=(t.min(), t.max()))
    add_ckpt(ax)
    ax.legend(fontsize=8)
    plots.append(('Voltage_vs_Time', fig_to_bytes(fig)))

    # 2. Current vs Time
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(t, df_run['current_mA'], color='#2E7D32', lw=0.7)
    ax.set(xlabel='Time (hr)', ylabel='Current (mA)',
           title='Discharge Current vs Time — Dataset 4', xlim=(t.min(), t.max()))
    add_ckpt(ax)
    plots.append(('Current_vs_Time', fig_to_bytes(fig)))

    # 3. Power vs Time
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(t, df_run['power_mW'], color='#6A1B9A', lw=0.7)
    ax.set(xlabel='Time (hr)', ylabel='Power (mW)',
           title='Power vs Time — Dataset 4', xlim=(t.min(), t.max()))
    add_ckpt(ax)
    plots.append(('Power_vs_Time', fig_to_bytes(fig)))

    # 4. SOC vs Time  ← THE FIXED ONE
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(t, df_run['SOC_percent'], color='#E65100', lw=0.9, label='SOC')
    ax.set(xlabel='Time (hr)', ylabel='SOC (%)',
           title='SOC vs Time — Dataset 4 (cleaned, monotonic)', xlim=(t.min(), t.max()))
    add_ckpt(ax)
    ax.legend(fontsize=8)
    plots.append(('SOC_vs_Time', fig_to_bytes(fig)))

    # 5. SOC vs Discharged Capacity
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(df_run['discharged_Ah'], df_run['SOC_percent'], color='#E65100', lw=0.9)
    if not ckpts.empty:
        ax.scatter(ckpts['cap_Ah_at_ckpt'], ckpts['SOC_at_ckpt'],
                   color='#B71C1C', zorder=5, s=50, label='Checkpoints')
    ax.set(xlabel='Discharged Capacity (Ah)', ylabel='SOC (%)',
           title='SOC vs Discharged Capacity — Dataset 4')
    ax.legend(fontsize=8)
    plots.append(('SOC_vs_Capacity', fig_to_bytes(fig)))

    # 6. Voltage vs SOC
    fig, ax = plt.subplots(figsize=(10, 5))
    sc = ax.scatter(df_run['SOC_percent'], df_run['voltage_V'],
                    c=df_run['discharged_Ah'], cmap='plasma', s=1.5, alpha=0.6)
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label('Discharged Ah')
    ax.set(xlabel='SOC (%)', ylabel='Voltage (V)',
           title='Voltage vs SOC — Dataset 4')
    plots.append(('Voltage_vs_SOC', fig_to_bytes(fig)))

    # 7. Temperature vs Time
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(t, df_run['cell_temp_C'],    color='#C62828', lw=0.8, label='Cell')
    ax.plot(t, df_run['ambient_temp_C'], color='#1565C0', lw=0.8, ls='--', label='Ambient')
    ax.set(xlabel='Time (hr)', ylabel='Temp (°C)',
           title='Temperature vs Time — Dataset 4', xlim=(t.min(), t.max()))
    add_ckpt(ax)
    ax.legend(fontsize=8)
    plots.append(('Temperature_vs_Time', fig_to_bytes(fig)))

    # 8. Voltage + SOC dual-axis  ← THE FIXED ONE
    fig, ax1 = plt.subplots(figsize=(13, 5))
    c1, c2 = '#1565C0', '#E65100'
    ax1.plot(t, df_run['voltage_V'], color=c1, lw=0.9)
    ax1.set(xlabel='Time (hr)', ylabel='Voltage (V)',
            xlim=(t.min(), t.max()))
    ax1.tick_params(axis='y', labelcolor=c1)
    ax1.yaxis.label.set_color(c1)
    ax2 = ax1.twinx()
    ax2.plot(t, df_run['SOC_percent'], color=c2, lw=0.9, ls='-.')
    ax2.set_ylabel('SOC (%)', color=c2)
    ax2.tick_params(axis='y', labelcolor=c2)
    add_ckpt(ax1)
    p1 = mpatches.Patch(color=c1, label='Voltage (V)')
    p2 = mpatches.Patch(color=c2, label='SOC (%)')
    ax1.legend(handles=[p1, p2], fontsize=8, loc='upper right')
    fig.suptitle('Voltage & SOC vs Time — Dataset 4 (cleaned)', fontweight='bold')
    plots.append(('Voltage_SOC_Dual', fig_to_bytes(fig)))

    # 9. Rdyn bar chart
    if not ckpts.empty and 'Rdyn_ohm' in ckpts.columns:
        fig, ax = plt.subplots(figsize=(8, 4))
        x = ckpts['ckpt_idx'].astype(int)
        ax.bar(x, ckpts['Rdyn_ohm'], color='#37474F', width=0.5)
        ax.set(xlabel='Checkpoint', ylabel='Rdyn (Ω)',
               title='Dynamic Resistance per Checkpoint — Dataset 4')
        for xi, yi in zip(x, ckpts['Rdyn_ohm']):
            ax.text(xi, yi+0.01, f'{yi:.4f}', ha='center', va='bottom', fontsize=8)
        plots.append(('Rdyn_per_Checkpoint', fig_to_bytes(fig)))

    return plots

# ─── EXCEL WRITER ─────────────────────────────────────────────
def write_excel(out_path, df_run, df_all, ckpts, removal_log, issues):
    with xlsxwriter.Workbook(out_path) as wb:
        # Formats
        fmt_title  = wb.add_format({'bold':True,'font_size':14,'font_color':'#1A237E',
                                     'bg_color':'#E8EAF6','align':'center','valign':'vcenter','border':1})
        fmt_hdr    = wb.add_format({'bold':True,'font_size':10,'font_color':'#FFFFFF',
                                     'bg_color':'#1565C0','align':'center','valign':'vcenter',
                                     'border':1,'text_wrap':True})
        fmt_hdr2   = wb.add_format({'bold':True,'font_size':10,'font_color':'#FFFFFF',
                                     'bg_color':'#283593','align':'center','valign':'vcenter',
                                     'border':1,'text_wrap':True})
        fmt_n3     = wb.add_format({'num_format':'0.000',  'align':'center','border':1})
        fmt_n4     = wb.add_format({'num_format':'0.0000', 'align':'center','border':1})
        fmt_n6     = wb.add_format({'num_format':'0.000000','align':'center','border':1})
        fmt_int    = wb.add_format({'num_format':'0',       'align':'center','border':1})
        fmt_txt    = wb.add_format({'align':'center','border':1})
        fmt_e3     = wb.add_format({'bg_color':'#F5F5F5','num_format':'0.000',  'align':'center','border':1})
        fmt_e4     = wb.add_format({'bg_color':'#F5F5F5','num_format':'0.0000', 'align':'center','border':1})
        fmt_e6     = wb.add_format({'bg_color':'#F5F5F5','num_format':'0.000000','align':'center','border':1})
        fmt_ei     = wb.add_format({'bg_color':'#F5F5F5','num_format':'0',       'align':'center','border':1})
        fmt_et     = wb.add_format({'bg_color':'#F5F5F5','align':'center','border':1})
        fmt_mhd    = wb.add_format({'bold':True,'bg_color':'#E3F2FD','border':1,'valign':'vcenter'})
        fmt_mvl    = wb.add_format({'bg_color':'#FFFFFF','border':1,'valign':'vcenter'})
        fmt_ok     = wb.add_format({'bg_color':'#E8F5E9','align':'center','border':1,'font_color':'#1B5E20'})
        fmt_sect   = wb.add_format({'bold':True,'font_size':11,'bg_color':'#E3F2FD','border':1})
        fmt_rmv    = wb.add_format({'bg_color':'#FFEBEE','align':'center','border':1,'font_color':'#B71C1C'})

        DISPLAY_COLS = ['time_ms','time_s','time_min','time_hr','cycle','state','load_state',
                        'voltage_V','current_mA','power_mW','cell_temp_C','ambient_temp_C',
                        'cell_raw','ambient_raw','vcc_mV','SOC_percent','discharged_Ah']
        DISPLAY_COLS = [c for c in DISPLAY_COLS if c in df_run.columns]

        HEADERS = {
            'time_ms':'Time\n(ms)','time_s':'Time\n(s)','time_min':'Time\n(min)',
            'time_hr':'Time\n(hr)','cycle':'Cycle','state':'State','load_state':'Load',
            'voltage_V':'Voltage\n(V)','current_mA':'Current\n(mA)','power_mW':'Power\n(mW)',
            'cell_temp_C':'Cell Temp\n(°C)','ambient_temp_C':'Ambient\n(°C)',
            'cell_raw':'Cell\nRAW','ambient_raw':'Amb\nRAW','vcc_mV':'Vcc\n(mV)',
            'SOC_percent':'SOC\n(%)','discharged_Ah':'Discharged\n(Ah)',
        }
        WIDTHS = {'time_ms':13,'time_s':10,'time_min':10,'time_hr':10,'cycle':6,
                  'state':14,'load_state':7,'voltage_V':10,'current_mA':11,'power_mW':11,
                  'cell_temp_C':10,'ambient_temp_C':10,'cell_raw':9,'ambient_raw':9,
                  'vcc_mV':8,'SOC_percent':10,'discharged_Ah':13}
        FMTS = {
            'time_ms':(fmt_int,fmt_ei),'time_s':(fmt_n3,fmt_e3),'time_min':(fmt_n4,fmt_e4),
            'time_hr':(fmt_n6,fmt_e6),'cycle':(fmt_int,fmt_ei),'state':(fmt_txt,fmt_et),
            'load_state':(fmt_txt,fmt_et),'voltage_V':(fmt_n4,fmt_e4),'current_mA':(fmt_n3,fmt_e3),
            'power_mW':(fmt_n3,fmt_e3),'cell_temp_C':(fmt_n3,fmt_e3),'ambient_temp_C':(fmt_n3,fmt_e3),
            'cell_raw':(fmt_int,fmt_ei),'ambient_raw':(fmt_int,fmt_ei),'vcc_mV':(fmt_int,fmt_ei),
            'SOC_percent':(fmt_n3,fmt_e3),'discharged_Ah':(fmt_n6,fmt_e6),
        }

        def write_data_sheet(ws, df, title):
            cols = [c for c in DISPLAY_COLS if c in df.columns]
            ws.merge_range(0,0,0,len(cols)-1, title, fmt_title)
            ws.set_row(0,24); ws.set_row(1,36)
            for ci,col in enumerate(cols):
                ws.write(1,ci,HEADERS.get(col,col),fmt_hdr)
                ws.set_column(ci,ci,WIDTHS.get(col,10))
            df_r = df[cols].reset_index(drop=True)
            total = len(df_r)
            for ri,(_, row) in enumerate(df_r.iterrows(), 2):
                even = ri%2==0
                for ci,col in enumerate(cols):
                    val = row[col]
                    fo,fe = FMTS.get(col,(fmt_txt,fmt_et))
                    fmt_use = fe if even else fo
                    if pd.isna(val): ws.write_blank(ri,ci,None,fmt_use)
                    else: ws.write(ri,ci,val,fmt_use)
            ws.freeze_panes(2,0)
            ws.autofilter(1,0,1+total,len(cols)-1)

        # ─ Sheet 1: Info ─
        ws_info = wb.add_worksheet('Info')
        ws_info.set_column('A:A',32); ws_info.set_column('B:B',42)
        ws_info.merge_range('A1:B1','Dataset 4 — Single Cell Discharge (2026-11-10) v2',fmt_title)
        ws_info.set_row(0,28)
        meta = [
            ('Parameter','Value'),
            ('Dataset','Dataset 4 – Single Cell Discharge'),
            ('Date','2026-11-10'), ('Version','6'),
            ('── INITIAL CONDITIONS ──',''),
            ('Start Voltage (V)', f"{df_run['voltage_V'].iloc[0]:.4f}"),
            ('Initial SOC (%)','87.44 (OCV-estimated)'),
            ('── DISCHARGE SUMMARY ──',''),
            ('Duration (hr)', f"{df_run['time_hr'].max():.4f}"),
            ('Duration (min)', f"{df_run['time_hr'].max()*60:.2f}"),
            ('RUNNING rows (clean)', str(len(df_run))),
            ('Checkpoints', str(len(ckpts))),
            ('Capacity (Ah)', f"{df_run['discharged_Ah'].max():.4f}"),
            ('Final SOC (%)', f"{df_run['SOC_percent'].iloc[-1]:.3f}"),
            ('── VOLTAGE ──',''),
            ('Voltage Min (V)', f"{df_run['voltage_V'].min():.4f}"),
            ('Voltage Max (V)', f"{df_run['voltage_V'].max():.4f}"),
            ('Voltage Mean (V)', f"{df_run['voltage_V'].mean():.4f}"),
            ('── CURRENT ──',''),
            ('Current Min (mA)', f"{df_run['current_mA'].min():.2f}"),
            ('Current Max (mA)', f"{df_run['current_mA'].max():.2f}"),
            ('Current Mean (mA)', f"{df_run['current_mA'].mean():.2f}"),
            ('── TEMPERATURE ──',''),
            ('Cell Temp Min (°C)', f"{df_run['cell_temp_C'].min():.2f}"),
            ('Cell Temp Max (°C)', f"{df_run['cell_temp_C'].max():.2f}"),
            ('Cell Temp Mean (°C)', f"{df_run['cell_temp_C'].mean():.2f}"),
            ('── CLEANING SUMMARY ──',''),
            ('Parse errors (dropped)', str(len(issues))),
            ('Non-monotonic time rows removed', str(removal_log.get('non_monotonic_time',0))),
            ('Global range violations removed', str(removal_log.get('global_range',0))),
            ('Rolling Z-score outliers removed', str(removal_log.get('rolling_zscore',0))),
            ('SOC monotonic violations removed', str(removal_log.get('soc_monotonic',0))),
        ]
        for r,(k,v) in enumerate(meta,2):
            if k.startswith('──'):
                ws_info.write(r-1,0,k,fmt_sect); ws_info.write(r-1,1,v,fmt_sect)
            elif k == 'Parameter':
                ws_info.write(r-1,0,k,fmt_hdr2); ws_info.write(r-1,1,v,fmt_hdr2)
            elif k == '':
                ws_info.write(r-1,0,'',None); ws_info.write(r-1,1,'',None)
            else:
                ws_info.write(r-1,0,k,fmt_mhd); ws_info.write(r-1,1,v,fmt_mvl)

        # ─ Sheet 2: Clean RUNNING ─
        ws_data = wb.add_worksheet('Clean_Data_RUNNING')
        write_data_sheet(ws_data, df_run, 'Dataset 4 — Clean RUNNING Data v2')

        # ─ Sheet 3: All States ─
        ws_all = wb.add_worksheet('All_States_Data')
        write_data_sheet(ws_all, df_all, 'Dataset 4 — All States Data v2')

        # ─ Sheet 4: Checkpoints ─
        ws_ck = wb.add_worksheet('Checkpoints')
        ws_ck.set_column('A:J',16)
        ws_ck.merge_range(0,0,0,len(CKPT_COLS)-1,'Diagnostic Checkpoints — Dataset 4',fmt_title)
        ws_ck.set_row(0,24); ws_ck.set_row(1,36)
        ckpt_hdrs = ['Idx','Target V','Time (ms)','V_ON (V)','I_ON (mA)',
                     'V_OFF (V)','I_OFF (mA)','Rdyn (Ω)','SOC (%)','Cap (Ah)']
        for ci,h in enumerate(ckpt_hdrs): ws_ck.write(1,ci,h,fmt_hdr)
        if not ckpts.empty:
            for ri,(_,row) in enumerate(ckpts.iterrows(),2):
                for ci,col in enumerate(CKPT_COLS): ws_ck.write(ri,ci,row[col],fmt_n4)

        # ─ Sheet 5: Statistics ─
        ws_stat = wb.add_worksheet('Statistics')
        ws_stat.set_column('A:A',22); ws_stat.set_column('B:H',14)
        ws_stat.merge_range(0,0,0,7,'Descriptive Statistics (RUNNING rows — cleaned)',fmt_title)
        ws_stat.set_row(0,24); ws_stat.set_row(1,36)
        stat_cols = ['voltage_V','current_mA','power_mW','cell_temp_C','ambient_temp_C','SOC_percent','discharged_Ah']
        stat_hdrs = ['Metric','Voltage\n(V)','Current\n(mA)','Power\n(mW)',
                     'Cell Temp\n(°C)','Ambient\n(°C)','SOC\n(%)','Discharged\n(Ah)']
        for ci,h in enumerate(stat_hdrs): ws_stat.write(1,ci,h,fmt_hdr)
        desc = df_run[stat_cols].describe()
        for ri,metric in enumerate(['count','mean','std','min','25%','50%','75%','max'],2):
            ws_stat.write(ri,0,metric,fmt_mhd)
            for ci,col in enumerate(stat_cols,1): ws_stat.write(ri,ci,desc.loc[metric,col],fmt_n4)

        # ─ Sheet 6: Charts ─
        ws_ch = wb.add_worksheet('Charts')
        ws_ch.merge_range(0,0,0,20,'Dataset 4 — Discharge Analysis Charts (v2 cleaned)',fmt_title)
        ws_ch.set_row(0,28)
        print("  Generating plots...")
        plots = make_plots(df_run, df_all, ckpts)
        print(f"  Generated {len(plots)} plots")
        for i,(title,buf) in enumerate(plots):
            col_idx = (i%2)*11
            row_idx = 2 + (i//2)*21
            ws_ch.insert_image(row_idx, col_idx+1, f'{title}.png',
                               {'image_data':buf,'width':850,'height':270,'x_offset':0,'y_offset':4})

        # ─ Sheet 7: Issue Log ─
        ws_log = wb.add_worksheet('Issue_Log')
        ws_log.set_column('A:A',10); ws_log.set_column('B:B',90)
        ws_log.merge_range(0,0,0,1,'Parse Issue Log — Dataset 4',fmt_title)
        ws_log.write(1,0,'Line',fmt_hdr); ws_log.write(1,1,'Issue',fmt_hdr)
        for ri,msg in enumerate(issues[:5000],2):
            parts = msg.split(':',1)
            ws_log.write(ri,0,parts[0].replace('L','').strip(),fmt_int)
            ws_log.write(ri,1,parts[1].strip() if len(parts)>1 else msg,fmt_txt)
        if not issues:
            ws_log.write(2,0,'None',fmt_ok); ws_log.write(2,1,'No parse issues.',fmt_ok)

    print(f"\n✅ Done: {out_path}")

# ─── MAIN ────────────────────────────────────────────────────
if __name__ == '__main__':
    print("=== Dataset 4 V2 Processing ===")
    print("Parsing raw file...")
    df_raw, ckpts, issues = parse_raw(RAW_FILE)
    print(f"  Parsed: {len(df_raw)} rows | Checkpoints: {len(ckpts)} | Parse errors: {len(issues)}")

    print("\nCleaning...")
    df_run, df_all, removal_log = clean_all(df_raw, ckpts)

    print("\nSummary (clean):")
    print(f"  Duration:   {df_run['time_hr'].max():.4f} hr ({df_run['time_hr'].max()*60:.1f} min)")
    print(f"  Voltage:    {df_run['voltage_V'].min():.4f} – {df_run['voltage_V'].max():.4f} V")
    print(f"  Current:    {df_run['current_mA'].min():.2f} – {df_run['current_mA'].max():.2f} mA")
    print(f"  SOC:        {df_run['SOC_percent'].max():.3f}% → {df_run['SOC_percent'].min():.3f}%")
    print(f"  Capacity:   {df_run['discharged_Ah'].max():.4f} Ah")
    print(f"  Cell temp:  {df_run['cell_temp_C'].min():.1f} – {df_run['cell_temp_C'].max():.1f} °C")

    print("\nWriting Excel...")
    write_excel(OUT_FILE, df_run, df_all, ckpts, removal_log, issues)
