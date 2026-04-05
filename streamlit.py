import re
import numpy as np
import pandas as pd
import streamlit as st
import skfuzzy as fuzz
from sklearn.preprocessing import MaxAbsScaler
from sklearn.metrics import silhouette_score
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# =========================
# Page Config — MUST be first
# =========================
st.set_page_config(
    page_title="Fuzzy C-Means Type-2 • UMKM Sidoarjo",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================
# Custom CSS
# =========================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

:root {
    --bg-primary:   #f0f4ff;
    --bg-card:      #ffffff;
    --accent-blue:  #2563eb;
    --accent-indigo:#4f46e5;
    --accent-green: #059669;
    --accent-orange:#ea580c;
    --accent-pink:  #db2777;
    --text-primary: #0f172a;
    --text-secondary:#475569;
    --text-muted:   #94a3b8;
    --border:       rgba(99,102,241,0.12);
    --shadow-sm:    0 1px 3px rgba(15,23,42,0.08);
    --shadow-md:    0 4px 16px rgba(37,99,235,0.10);
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    background-color: var(--bg-primary) !important;
    color: var(--text-primary) !important;
}

.stApp {
    background: linear-gradient(160deg, #eef2ff 0%, #f0f9ff 40%, #f0fdf4 100%) !important;
}

.stApp::before {
    content: '';
    position: fixed;
    inset: 0;
    background-image: radial-gradient(circle, rgba(99,102,241,0.08) 1px, transparent 1px);
    background-size: 28px 28px;
    pointer-events: none;
    z-index: 0;
}

/* =============================================
   SIDEBAR — WHITE/LIGHT THEME
   ============================================= */
[data-testid="stSidebar"],
[data-testid="stSidebar"] > div,
[data-testid="stSidebar"] > div > div {
    background: #f8faff !important;
    background-color: #f8faff !important;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] div > p {
    color: #1e293b !important;
}

[data-testid="stSidebar"] input {
    background: #ffffff !important;
    color: #0f172a !important;
    border: 1.5px solid #cbd5e1 !important;
    border-radius: 6px !important;
}

[data-testid="stSidebar"] input:focus {
    border-color: #2563eb !important;
    box-shadow: 0 0 0 2px rgba(37,99,235,0.15) !important;
    outline: none !important;
}

[data-testid="stSidebar"] .stButton > button {
    background: #ffffff !important;
    color: #1e293b !important;
    border: 1.5px solid #e2e8f0 !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    padding: 0.65rem 1rem !important;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06) !important;
    margin-bottom: 4px !important;
    width: 100% !important;
    transition: all 0.15s !important;
}

[data-testid="stSidebar"] .stButton > button:hover {
    background: #2563eb !important;
    color: #ffffff !important;
    border-color: #2563eb !important;
    transform: translateX(2px) !important;
    box-shadow: 0 4px 12px rgba(37,99,235,0.25) !important;
}

[data-testid="stSidebar"] hr {
    border-color: #e2e8f0 !important;
}

/* ======= HERO ======= */
.hero-header {
    background: linear-gradient(135deg, #1e3a8a 0%, #3730a3 40%, #1d4ed8 100%);
    border-radius: 20px;
    padding: 3rem 2.5rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
    box-shadow: 0 12px 48px rgba(37,99,235,0.35);
}

.hero-header::before {
    content: '';
    position: absolute;
    top: -40%; right: -5%;
    width: 450px; height: 450px;
    background: radial-gradient(ellipse, rgba(255,255,255,0.12) 0%, transparent 65%);
    pointer-events: none;
}

.hero-header::after {
    content: '';
    position: absolute;
    bottom: -40%; left: 15%;
    width: 350px; height: 350px;
    background: radial-gradient(ellipse, rgba(167,139,250,0.2) 0%, transparent 65%);
    pointer-events: none;
}

.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(255,255,255,0.15);
    border: 1px solid rgba(255,255,255,0.25);
    border-radius: 100px;
    padding: 5px 14px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: #bfdbfe;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 1rem;
    backdrop-filter: blur(8px);
}

.hero-title {
    font-size: 2.6rem;
    font-weight: 800;
    line-height: 1.1;
    margin: 0;
    color: #ffffff;
    text-shadow: 0 2px 20px rgba(0,0,0,0.2);
}

.hero-title span {
    background: linear-gradient(135deg, #bfdbfe 0%, #a5f3fc 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.hero-subtitle {
    font-size: 1rem;
    color: rgba(255,255,255,0.75);
    margin-top: 0.75rem;
    max-width: 700px;
    line-height: 1.7;
}

.hero-meta {
    display: flex;
    gap: 2rem;
    margin-top: 1.5rem;
    flex-wrap: wrap;
}

.hero-meta-item { display: flex; flex-direction: column; gap: 2px; }
.hero-meta-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.6rem;
    color: rgba(255,255,255,0.5);
    text-transform: uppercase;
    letter-spacing: 0.1em;
}
.hero-meta-value { font-size: 0.85rem; color: rgba(255,255,255,0.9); font-weight: 600; }

/* ======= SECTION HEADERS ======= */
.section-header {
    display: flex;
    align-items: center;
    gap: 12px;
    margin: 2rem 0 1rem 0;
    padding-bottom: 0.75rem;
    border-bottom: 2px solid var(--border);
}

.section-num {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    color: #ffffff;
    background: linear-gradient(135deg, var(--accent-blue), var(--accent-indigo));
    border-radius: 6px;
    padding: 4px 10px;
    letter-spacing: 0.08em;
    font-weight: 600;
}

.section-title { font-size: 1.15rem; font-weight: 700; color: var(--text-primary); margin: 0; }

/* ======= INFO CARDS ======= */
.info-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.5rem;
    margin: 1rem 0;
    box-shadow: var(--shadow-sm);
}
.info-card.blue-accent   { border-left: 4px solid var(--accent-blue);  background: linear-gradient(to right, #eff6ff, #ffffff); }
.info-card.green-accent  { border-left: 4px solid var(--accent-green); background: linear-gradient(to right, #f0fdf4, #ffffff); }
.info-card.orange-accent { border-left: 4px solid var(--accent-orange);background: linear-gradient(to right, #fff7ed, #ffffff); }
.info-card.purple-accent { border-left: 4px solid #7c3aed; background: linear-gradient(to right, #f5f3ff, #ffffff); }
.info-card.teal-accent   { border-left: 4px solid #0891b2; background: linear-gradient(to right, #ecfeff, #ffffff); }

/* ======= TAGS ======= */
.tag {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.62rem;
    padding: 3px 9px;
    border-radius: 6px;
    margin-right: 4px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    font-weight: 600;
}
.tag-t1   { background: #dbeafe; color: #1d4ed8; border: 1px solid #bfdbfe; }
.tag-t2   { background: #fff7ed; color: #c2410c; border: 1px solid #fed7aa; }
.tag-best { background: #f3e8ff; color: #6d28d9; border: 1px solid #ddd6fe; }
.tag-corr { background: #ecfeff; color: #0e7490; border: 1px solid #a5f3fc; }

/* ======= FEATURE CARDS ======= */
.feature-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 1rem;
    margin: 1.5rem 0;
}
.feature-card {
    background: white;
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.4rem;
    box-shadow: var(--shadow-sm);
    transition: all 0.2s;
    position: relative;
    overflow: hidden;
}
.feature-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, var(--c1, #2563eb), var(--c2, #4f46e5));
}
.feature-card:hover { box-shadow: var(--shadow-md); transform: translateY(-2px); }
.feature-icon { font-size: 1.8rem; margin-bottom: 0.75rem; }
.feature-title { font-weight: 700; font-size: 0.95rem; color: var(--text-primary); margin-bottom: 0.4rem; }
.feature-desc { font-size: 0.82rem; color: var(--text-secondary); line-height: 1.6; }

/* ======= STEP CARDS ======= */
.step-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 1rem;
    margin: 1.5rem 0;
}
.step-card {
    background: white;
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.2rem;
    box-shadow: var(--shadow-sm);
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    gap: 0.5rem;
}
.step-num {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    background: linear-gradient(135deg, #2563eb, #4f46e5);
    color: white;
    border-radius: 6px;
    padding: 3px 10px;
    font-weight: 700;
    letter-spacing: 0.08em;
}
.step-title { font-weight: 700; font-size: 0.88rem; color: var(--text-primary); }
.step-desc { font-size: 0.78rem; color: var(--text-secondary); line-height: 1.5; }

/* ======= CORR BADGE ======= */
.corr-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    border-radius: 8px;
    padding: 6px 14px;
    font-size: 0.78rem;
    font-weight: 700;
    margin: 4px;
}
.corr-strong-pos  { background: #dbeafe; color: #1d4ed8; border: 1px solid #93c5fd; }
.corr-moderate-pos{ background: #dcfce7; color: #166534; border: 1px solid #86efac; }
.corr-weak        { background: #fef9c3; color: #854d0e; border: 1px solid #fde047; }
.corr-negative    { background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }

/* ======= METRIC CARDS ======= */
[data-testid="stMetric"] {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 14px !important;
    padding: 1rem !important;
    box-shadow: var(--shadow-sm) !important;
}
[data-testid="stMetric"] label {
    color: var(--text-muted) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.68rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.08em !important;
}
[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: var(--accent-blue) !important;
    font-weight: 800 !important;
    font-size: 1.6rem !important;
}

/* ======= MAIN BUTTONS ======= */
.stButton > button {
    background: linear-gradient(135deg, #2563eb 0%, #4f46e5 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.9rem !important;
    padding: 0.75rem 1.5rem !important;
    transition: all 0.2s !important;
    box-shadow: 0 4px 16px rgba(37,99,235,0.35) !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 28px rgba(37,99,235,0.45) !important;
}

.stDownloadButton > button {
    background: linear-gradient(135deg, #059669 0%, #0d9488 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    padding: 0.75rem 1.5rem !important;
    box-shadow: 0 4px 16px rgba(5,150,105,0.3) !important;
}

/* ======= FILE UPLOADER ======= */
[data-testid="stFileUploader"] {
    background: var(--bg-card) !important;
    border: 2px dashed rgba(37,99,235,0.25) !important;
    border-radius: 14px !important;
    padding: 1rem !important;
}

/* ======= DATAFRAMES ======= */
[data-testid="stDataFrame"] {
    border: 1px solid var(--border) !important;
    border-radius: 14px !important;
    overflow: hidden !important;
    box-shadow: var(--shadow-sm) !important;
}

/* ======= TABS ======= */
.stTabs [data-baseweb="tab-list"] {
    background: #ffffff !important;
    border-radius: 12px !important;
    gap: 4px !important;
    padding: 5px !important;
    border: 1px solid var(--border) !important;
}
.stTabs [data-baseweb="tab"] {
    color: var(--text-secondary) !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 0.85rem !important;
    font-weight: 600 !important;
    border-radius: 9px !important;
}
.stTabs [data-baseweb="tab"][aria-selected="true"] {
    background: linear-gradient(135deg, #2563eb, #4f46e5) !important;
    color: #ffffff !important;
    box-shadow: 0 2px 8px rgba(37,99,235,0.3) !important;
}

hr { border-color: var(--border) !important; margin: 1.5rem 0 !important; }

.winner-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: linear-gradient(135deg, #eff6ff, #f5f3ff);
    border: 1px solid #c7d2fe;
    border-radius: 10px;
    padding: 8px 16px;
    font-size: 0.85rem;
    font-weight: 700;
    color: var(--accent-indigo);
    margin: 0.5rem 0;
}
</style>
""", unsafe_allow_html=True)

# =========================
# Utils
# =========================
def pc(U: np.ndarray) -> float:
    return float(np.sum(U**2) / U.shape[1])

def mpc(U: np.ndarray) -> float:
    c = U.shape[0]
    PC = pc(U)
    return float((PC - 1.0/c) / (1.0 - 1.0/c))

def safe_silhouette(X: np.ndarray, labels: np.ndarray) -> float:
    try:
        if len(np.unique(labels)) < 2:
            return np.nan
        return float(silhouette_score(X, labels, metric="euclidean"))
    except Exception:
        return np.nan

def hitung(teks) -> int:
    if pd.isna(teks):
        return 0
    teks = str(teks).lower().strip()
    if teks in ["tidak ada", "-", "0", "nan", "none", ""]:
        return 0
    teks = re.sub(r'&|dan|/|\||;|\.\.\.', ',', teks)
    parts = [x.strip() for x in teks.split(",") if x.strip() != ""]
    return len(parts)

def fcm_type1_eval(X_fcm, c_min=2, c_max=10, m=3.0, error=0.001, maxiter=300, seed=42):
    rows = []
    best = None
    for c in range(c_min, c_max + 1):
        cntr, U, U0, d, jm, p, fpc = fuzz.cluster.cmeans(
            X_fcm, c=c, m=m, error=error, maxiter=maxiter, init=None, seed=seed
        )
        row = {"c": c, "iter": int(p), "PC": float(fpc), "MPC": mpc(U)}
        rows.append(row)
        if best is None or row["MPC"] > best["MPC"]:
            best = {"c": c, "cntr": cntr, "U": U, "iter": int(p), "PC": float(fpc), "MPC": row["MPC"]}
    return pd.DataFrame(rows), best

def run_fcm_type2_interval(X_fcm, k, m1=1.8, m2=3.0, seed=0, error=0.001, maxiter=300):
    cntr1, U1, U01, d1, jm1, p1, fpc1 = fuzz.cluster.cmeans(
        X_fcm, c=k, m=m1, error=error, maxiter=maxiter, init=None, seed=seed
    )
    cntr2, U2, U02, d2, jm2, p2, fpc2 = fuzz.cluster.cmeans(
        X_fcm, c=k, m=m2, error=error, maxiter=maxiter, init=None, seed=seed
    )
    U_low = np.minimum(U1, U2)
    U_up  = np.maximum(U1, U2)
    U_bar = (U_low + U_up) / 2.0
    return {"k": k, "seed": seed, "iter_m1": int(p1), "iter_m2": int(p2),
            "U_low": U_low, "U_up": U_up, "U_bar": U_bar,
            "PC_bar": pc(U_bar), "MPC_T2": mpc(U_bar)}

def best_seed_type2(X_fcm, k, seeds=range(0,30), m1=1.8, m2=3.0, error=0.001, maxiter=300):
    best = None
    for s in seeds:
        res = run_fcm_type2_interval(X_fcm, k=k, m1=m1, m2=m2, seed=s, error=error, maxiter=maxiter)
        if best is None or res["MPC_T2"] > best["MPC_T2"]:
            best = res
    return best

def fcm_type2_eval(X_fcm, k_min=2, k_max=10, seeds=range(0,30), m1=1.8, m2=3.0, error=0.001, maxiter=300):
    rows = []
    best_models = {}
    for k in range(k_min, k_max + 1):
        best_k = best_seed_type2(X_fcm, k=k, seeds=seeds, m1=m1, m2=m2, error=error, maxiter=maxiter)
        best_models[k] = best_k
        rows.append({"k": k, "best_seed": int(best_k["seed"]),
                     "iter_lower": int(best_k["iter_m1"]), "iter_upper": int(best_k["iter_m2"]),
                     "PC_bar": float(best_k["PC_bar"]), "MPC_T2": float(best_k["MPC_T2"])})
    df_eval = pd.DataFrame(rows)
    k_opt = int(df_eval.loc[df_eval["MPC_T2"].idxmax(), "k"])
    return df_eval, k_opt, best_models[k_opt]

def interpret_correlation(r):
    """Interpret Pearson/Spearman correlation value."""
    abs_r = abs(r)
    if abs_r >= 0.80:
        strength = "Sangat Kuat"
        css_class = "corr-strong-pos" if r > 0 else "corr-negative"
    elif abs_r >= 0.60:
        strength = "Kuat"
        css_class = "corr-moderate-pos" if r > 0 else "corr-negative"
    elif abs_r >= 0.40:
        strength = "Sedang"
        css_class = "corr-moderate-pos" if r > 0 else "corr-weak"
    elif abs_r >= 0.20:
        strength = "Lemah"
        css_class = "corr-weak"
    else:
        strength = "Sangat Lemah / Tidak Ada"
        css_class = "corr-weak"
    direction = "Positif" if r > 0 else "Negatif"
    return f"{direction} {strength}", css_class

# =========================
# Plotly Chart Helpers
# =========================
BG = BG_CARD = "#ffffff"
CYAN   = "#2563eb"
ORANGE = "#ea580c"
PURPLE = "#7c3aed"
PINK   = "#db2777"
YELLOW = "#d97706"
TEAL   = "#0891b2"
TEXT   = "#0f172a"
MUTED  = "#94a3b8"
GRID   = "rgba(99,102,241,0.08)"
BORDER = "rgba(99,102,241,0.12)"

CLUSTER_PALETTE = ["#2563eb","#ea580c","#7c3aed","#db2777","#059669",
                   "#0891b2","#d97706","#dc2626","#65a30d","#0e7490"]

_XAXIS_BASE = dict(gridcolor=GRID, zerolinecolor=GRID, tickfont=dict(color=MUTED, size=10), title_font=dict(color=TEXT, size=11))
_YAXIS_BASE = dict(gridcolor=GRID, zerolinecolor=GRID, tickfont=dict(color=MUTED, size=10), title_font=dict(color=TEXT, size=11))

def _hex_to_rgb(h):
    h = h.lstrip("#")
    return int(h[0:2],16), int(h[2:4],16), int(h[4:6],16)

def mpc_line_chart(df_eval, x_col, y_col, title, color=CYAN):
    r,g,b = _hex_to_rgb(color)
    best_idx = df_eval[y_col].idxmax()
    best_x   = df_eval.loc[best_idx, x_col]
    best_y   = df_eval.loc[best_idx, y_col]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df_eval[x_col], y=df_eval[y_col],
        fill="tozeroy", fillcolor=f"rgba({r},{g},{b},0.08)",
        line=dict(color="rgba(0,0,0,0)"), showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=df_eval[x_col], y=df_eval[y_col],
        mode="lines+markers", name=y_col,
        line=dict(color=color, width=2.5),
        marker=dict(size=7, color=color, line=dict(color=BG_CARD, width=2)),
        hovertemplate=f"<b>{x_col}=%{{x}}</b><br>{y_col}=%{{y:.4f}}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=[best_x], y=[best_y], mode="markers+text", name="Optimal",
        marker=dict(size=14, color=color, symbol="star", line=dict(color="white", width=1.5)),
        text=[f" ★ {best_y:.4f}"], textposition="top right",
        textfont=dict(color=color, size=11),
        hovertemplate=f"<b>OPTIMAL {x_col}={best_x}</b><br>{y_col}={best_y:.4f}<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text=title, font=dict(size=13, color=TEXT), x=0),
        xaxis_title=x_col, yaxis_title=y_col, height=290,
        paper_bgcolor=BG_CARD, plot_bgcolor=BG_CARD,
        font=dict(family="Space Mono, monospace", color=TEXT, size=11),
        margin=dict(l=55, r=20, t=50, b=50),
        legend=dict(bgcolor="rgba(255,255,255,0.03)", bordercolor=BORDER, borderwidth=1, font=dict(size=10)),
        xaxis=dict(**_XAXIS_BASE, dtick=1), yaxis=dict(**_YAXIS_BASE),
    )
    return fig

def bar_cluster_chart(labels, title):
    counts = pd.Series(labels).value_counts().sort_index()
    n = len(counts)
    colors = CLUSTER_PALETTE[:n]
    fig = go.Figure(go.Bar(
        x=[f"Klaster {i+1}" for i in counts.index],
        y=counts.values,
        marker=dict(color=colors, line=dict(color=BG_CARD, width=1.5)),
        text=counts.values, textposition="outside",
        textfont=dict(color=TEXT, size=12),
        hovertemplate="<b>%{x}</b><br>Anggota: %{y}<extra></extra>",
        width=0.55,
    ))
    fig.update_layout(
        title=dict(text=title, font=dict(size=13, color=TEXT), x=0),
        xaxis_title="Klaster", yaxis_title="Jumlah Anggota", height=290,
        paper_bgcolor=BG_CARD, plot_bgcolor=BG_CARD,
        font=dict(family="Space Mono, monospace", color=TEXT, size=11),
        margin=dict(l=55, r=20, t=50, b=50),
        legend=dict(bgcolor="rgba(255,255,255,0.03)", bordercolor=BORDER, borderwidth=1, font=dict(size=10)),
        xaxis=dict(**_XAXIS_BASE, showgrid=False),
        yaxis=dict(**_YAXIS_BASE),
    )
    return fig

def membership_heatmap(U, title, color_scale="Teal"):
    n_show = min(U.shape[1], 60)
    U_show = U[:, :n_show]
    fig = go.Figure(go.Heatmap(
        z=U_show,
        x=[f"#{i+1}" for i in range(n_show)],
        y=[f"C{i+1}" for i in range(U.shape[0])],
        colorscale=color_scale,
        colorbar=dict(title=dict(text="μ", font=dict(color=TEXT)), tickfont=dict(color=MUTED), thickness=12),
        hovertemplate="Data %{x}<br>Klaster %{y}<br>μ = %{z:.4f}<extra></extra>",
        zmin=0, zmax=1,
    ))
    fig.update_layout(
        title=dict(text=title, font=dict(size=13, color=TEXT), x=0),
        xaxis_title="Data (60 sampel pertama)", yaxis_title="Klaster", height=230,
        paper_bgcolor=BG_CARD, plot_bgcolor=BG_CARD,
        font=dict(family="Space Mono, monospace", color=TEXT, size=11),
        margin=dict(l=55, r=20, t=50, b=60),
        xaxis=dict(**_XAXIS_BASE, showgrid=False, tickangle=-45),
        yaxis=dict(**_YAXIS_BASE, showgrid=False),
    )
    return fig

def radar_centroid(cntr, feature_names, title):
    fig = go.Figure()
    cats = feature_names + [feature_names[0]]
    for i, row in enumerate(cntr):
        vals = list(row) + [row[0]]
        r,g,b = _hex_to_rgb(CLUSTER_PALETTE[i % len(CLUSTER_PALETTE)])
        fig.add_trace(go.Scatterpolar(
            r=vals, theta=cats, fill="toself",
            fillcolor=f"rgba({r},{g},{b},0.12)",
            line=dict(color=CLUSTER_PALETTE[i % len(CLUSTER_PALETTE)], width=2),
            name=f"Klaster {i+1}",
            hovertemplate=f"Klaster {i+1}<br>%{{theta}}: %{{r:.3f}}<extra></extra>",
        ))
    fig.update_layout(
        polar=dict(
            bgcolor=BG_CARD,
            radialaxis=dict(visible=True, gridcolor=GRID, tickfont=dict(color=MUTED, size=9)),
            angularaxis=dict(gridcolor=GRID, tickfont=dict(color=TEXT, size=10)),
        ),
        title=dict(text=title, font=dict(size=13, color=TEXT), x=0),
        height=350, paper_bgcolor=BG_CARD, plot_bgcolor=BG_CARD,
        font=dict(family="Space Mono, monospace", color=TEXT),
        margin=dict(l=60, r=60, t=50, b=40),
        legend=dict(bgcolor="rgba(255,255,255,0.03)", bordercolor=BORDER, borderwidth=1, font=dict(size=10)),
    )
    return fig

def comparison_bar(mpc_t1, mpc_t2, sil_t1, sil_t2):
    metrics = ["MPC", "Silhouette"]
    v1 = [round(mpc_t1, 4), round(sil_t1, 4) if not np.isnan(sil_t1) else 0]
    v2 = [round(mpc_t2, 4), round(sil_t2, 4) if not np.isnan(sil_t2) else 0]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="FCM Type-1", x=metrics, y=v1,
        marker=dict(color=CYAN, line=dict(color=BG_CARD, width=1)),
        text=[f"{x:.4f}" for x in v1], textposition="outside",
        textfont=dict(color=CYAN, size=12), width=0.3,
        hovertemplate="Type-1 %{x}: %{y:.4f}<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        name="FCM Type-2", x=metrics, y=v2,
        marker=dict(color=ORANGE, line=dict(color=BG_CARD, width=1)),
        text=[f"{x:.4f}" for x in v2], textposition="outside",
        textfont=dict(color=ORANGE, size=12), width=0.3,
        hovertemplate="Type-2 %{x}: %{y:.4f}<extra></extra>",
    ))
    fig.update_layout(
        barmode="group",
        title=dict(text="Perbandingan Metrik Evaluasi", font=dict(size=13, color=TEXT), x=0),
        height=300,
        paper_bgcolor=BG_CARD, plot_bgcolor=BG_CARD,
        font=dict(family="Space Mono, monospace", color=TEXT, size=11),
        margin=dict(l=55, r=20, t=50, b=50),
        legend=dict(bgcolor="rgba(255,255,255,0.03)", bordercolor=BORDER, borderwidth=1, font=dict(size=10)),
        xaxis=dict(**_XAXIS_BASE, showgrid=False),
        yaxis=dict(**_YAXIS_BASE, range=[0, 1.2]),
        bargap=0.25,
    )
    return fig

def mpc_overlay_chart(df_t1, df_t2):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df_t1["c"], y=df_t1["MPC"], fill="tozeroy",
        fillcolor="rgba(37,99,235,0.07)", line=dict(color="rgba(0,0,0,0)"),
        showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=df_t1["c"], y=df_t1["MPC"], mode="lines+markers", name="MPC Type-1",
        line=dict(color=CYAN, width=2.5),
        marker=dict(size=7, color=CYAN, line=dict(color=BG_CARD, width=2)),
        hovertemplate="<b>Type-1 c=%{x}</b><br>MPC=%{y:.4f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=df_t2["k"], y=df_t2["MPC_T2"], fill="tozeroy",
        fillcolor="rgba(234,88,12,0.07)", line=dict(color="rgba(0,0,0,0)"),
        showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=df_t2["k"], y=df_t2["MPC_T2"], mode="lines+markers", name="MPC Type-2",
        line=dict(color=ORANGE, width=2.5, dash="dot"),
        marker=dict(size=7, color=ORANGE, symbol="diamond", line=dict(color=BG_CARD, width=2)),
        hovertemplate="<b>Type-2 k=%{x}</b><br>MPC=%{y:.4f}<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text="Kurva MPC Overlay: Type-1 vs Type-2", font=dict(size=13, color=TEXT), x=0),
        xaxis_title="Jumlah Klaster (c / k)", yaxis_title="Nilai MPC", height=300,
        paper_bgcolor=BG_CARD, plot_bgcolor=BG_CARD,
        font=dict(family="Space Mono, monospace", color=TEXT, size=11),
        margin=dict(l=55, r=20, t=50, b=50),
        legend=dict(bgcolor="rgba(255,255,255,0.03)", bordercolor=BORDER, borderwidth=1, font=dict(size=10)),
        xaxis=dict(**_XAXIS_BASE, dtick=1), yaxis=dict(**_YAXIS_BASE),
    )
    return fig

def iter_chart(df_t1, df_t2):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df_t1["c"], y=df_t1["iter"], mode="lines+markers", name="Iterasi Type-1",
        line=dict(color=CYAN, width=2), marker=dict(size=6, color=CYAN),
        hovertemplate="c=%{x}<br>Iter=%{y}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=df_t2["k"], y=df_t2["iter_lower"], mode="lines+markers", name="Iter m₁ (Type-2)",
        line=dict(color=ORANGE, width=2, dash="dash"),
        marker=dict(size=6, color=ORANGE, symbol="triangle-up"),
        hovertemplate="k=%{x}<br>Iter m₁=%{y}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=df_t2["k"], y=df_t2["iter_upper"], mode="lines+markers", name="Iter m₂ (Type-2)",
        line=dict(color=PURPLE, width=2, dash="dot"),
        marker=dict(size=6, color=PURPLE, symbol="triangle-down"),
        hovertemplate="k=%{x}<br>Iter m₂=%{y}<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text="Konvergensi Iterasi per Klaster", font=dict(size=13, color=TEXT), x=0),
        xaxis_title="Jumlah Klaster", yaxis_title="Jumlah Iterasi", height=280,
        paper_bgcolor=BG_CARD, plot_bgcolor=BG_CARD,
        font=dict(family="Space Mono, monospace", color=TEXT, size=11),
        margin=dict(l=55, r=20, t=50, b=50),
        legend=dict(bgcolor="rgba(255,255,255,0.03)", bordercolor=BORDER, borderwidth=1, font=dict(size=10)),
        xaxis=dict(**_XAXIS_BASE, dtick=1), yaxis=dict(**_YAXIS_BASE),
    )
    return fig

# ─── HELPER: ANALISIS PROFIL KLASTER ─────────────────────────────────────────

def cluster_profile_stats(df_work, labels, k, col_modal, col_omset, col_tk):
    """Hitung statistik deskriptif tiap klaster + distribusi kategorikal."""
    df_p = df_work.copy()
    df_p["_cluster"] = labels
    num_cols = [col_modal, col_omset, col_tk]
    cat_cols = ["IzinUsaha_trans", "PlatformDigital_trans"]
    profiles = {}
    n_total = len(df_p)
    for c_id in range(k):
        sub = df_p[df_p["_cluster"] == c_id]
        size = len(sub)
        pct = size / n_total * 100
        num_stats = sub[num_cols].apply(pd.to_numeric, errors="coerce").describe().T[["mean", "std", "min", "max"]]
        num_stats.columns = ["Rata-rata", "Std Dev", "Min", "Max"]
        cat_stats = {}
        for cc in cat_cols:
            counts = sub[cc].value_counts().sort_index()
            dominant = int(counts.idxmax()) if len(counts) > 0 else 1
            cat_stats[cc] = {"dominant": dominant, "counts": counts.to_dict()}
        profiles[c_id] = {"size": size, "pct": pct, "num_stats": num_stats, "cat_stats": cat_stats}
    return profiles, df_p


def label_cluster_auto(profiles, col_modal, col_omset, col_tk):
    """Label semantik otomatis berdasarkan percentil modal, omset, TK."""
    k = len(profiles)
    means_modal = [profiles[i]["num_stats"].loc[col_modal, "Rata-rata"] for i in range(k)]
    means_omset = [profiles[i]["num_stats"].loc[col_omset, "Rata-rata"] for i in range(k)]
    means_tk    = [profiles[i]["num_stats"].loc[col_tk,    "Rata-rata"] for i in range(k)]

    def _tier(val, arr):
        q33, q66 = np.percentile(arr, 33), np.percentile(arr, 66)
        return "Rendah" if val <= q33 else ("Menengah" if val <= q66 else "Tinggi")

    izin_map = {1: "Izin Minimal (1–2)", 2: "Izin Cukup (3–4)", 3: "Izin Lengkap (5+)"}
    pd_map   = {1: "Non-Digital", 2: "Semi-Digital", 3: "Aktif Digital"}
    labels_sem = {}
    for i in range(k):
        p = profiles[i]
        izin_dom = p["cat_stats"]["IzinUsaha_trans"]["dominant"]
        pd_dom   = p["cat_stats"]["PlatformDigital_trans"]["dominant"]
        labels_sem[i] = {
            "modal_tier": _tier(means_modal[i], means_modal),
            "omset_tier": _tier(means_omset[i], means_omset),
            "tk_tier":    _tier(means_tk[i],    means_tk),
            "izin_str":   izin_map.get(izin_dom, str(izin_dom)),
            "pd_str":     pd_map.get(pd_dom,   str(pd_dom)),
            "izin_dom":   izin_dom,
            "pd_dom":     pd_dom,
        }
    return labels_sem


def _cat_label(val, mode="izin"):
    if mode == "izin":
        return {1: "Minimal (1–2)", 2: "Cukup (3–4)", 3: "Lengkap (5+)"}.get(int(val), str(val))
    return {1: "Non-Digital", 2: "Semi-Digital (1–2)", 3: "Aktif Digital (3+)"}.get(int(val), str(val))


def profile_heatmap(profiles, k, col_modal, col_omset, col_tk, title, colorscale="Blues"):
    """
    Heatmap profil klaster: baris = klaster, kolom = fitur (ternormalisasi 0-1).
    Nilai asli ditampilkan di tooltip dan anotasi.
    """
    feat_keys   = [col_modal, col_omset, col_tk, "IzinUsaha_trans", "PlatformDigital_trans"]
    feat_labels = ["Modal\n(Rp)", "Omset\n(Rp)", "Tenaga\nKerja", "Izin\nUsaha", "Platform\nDigital"]

    # Bangun matrix nilai asli
    raw = np.zeros((k, len(feat_keys)))
    for i in range(k):
        for j, fk in enumerate(feat_keys):
            if fk in profiles[i]["num_stats"].index:
                raw[i, j] = profiles[i]["num_stats"].loc[fk, "Rata-rata"]
            else:
                raw[i, j] = float(profiles[i]["cat_stats"].get(fk, {}).get("dominant", 1))

    # Normalisasi per kolom (0-1)
    col_max = raw.max(axis=0)
    col_max[col_max == 0] = 1
    norm = raw / col_max

    # Label baris klaster
    y_labels = [f"Klaster {i+1}  ({profiles[i]['size']} UMKM, {profiles[i]['pct']:.1f}%)"
                for i in range(k)]

    # Teks anotasi: tampilkan nilai asli
    annot = []
    for i in range(k):
        row_txt = []
        for j, fk in enumerate(feat_keys):
            val = raw[i, j]
            if fk in [col_modal, col_omset]:
                row_txt.append(f"Rp {val:,.0f}")
            elif fk == col_tk:
                row_txt.append(f"{val:.1f} org")
            else:
                cat_str = {1: "Minimal", 2: "Cukup", 3: "Lengkap"} if fk == "IzinUsaha_trans" \
                          else {1: "Non-Dig", 2: "Semi-Dig", 3: "Aktif"}
                row_txt.append(cat_str.get(int(round(val)), str(int(round(val)))))
        annot.append(row_txt)

    fig = go.Figure(go.Heatmap(
        z=norm,
        x=feat_labels,
        y=y_labels,
        text=annot,
        texttemplate="%{text}",
        textfont=dict(size=11, color="white"),
        colorscale=colorscale,
        zmin=0, zmax=1,
        colorbar=dict(
            title=dict(text="Nilai\n(norm)", font=dict(color=TEXT, size=10)),
            tickfont=dict(color=MUTED, size=9),
            thickness=12,
            tickvals=[0, 0.5, 1],
            ticktext=["Rendah", "Sedang", "Tinggi"],
        ),
        hovertemplate="<b>%{y}</b><br>Fitur: %{x}<br>Nilai: %{text}<br>Skor norm: %{z:.3f}<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text=title, font=dict(size=13, color=TEXT), x=0),
        height=max(280, k * 68 + 100),
        paper_bgcolor=BG_CARD, plot_bgcolor=BG_CARD,
        font=dict(family="Space Mono, monospace", color=TEXT, size=10),
        margin=dict(l=260, r=30, t=55, b=80),
        xaxis=dict(tickfont=dict(color=TEXT, size=11), showgrid=False, side="bottom"),
        yaxis=dict(tickfont=dict(color=TEXT, size=10), showgrid=False, autorange="reversed"),
    )
    return fig


def _get_policy(modal_tier, omset_tier, tk_tier, izin_dom, pd_dom):
    """
    Hasilkan rekomendasi kebijakan berdasarkan profil klaster.
    Return list of (icon, judul, isi).
    """
    recs = []

    # --- Modal ---
    if modal_tier == "Rendah":
        recs.append(("💰", "Akses Permodalan",
                     "UMKM di klaster ini memiliki modal terbatas. Prioritaskan program KUR (Kredit Usaha Rakyat) "
                     "dengan bunga rendah, fasilitasi akses ke Lembaga Keuangan Mikro (LKM), serta dorong "
                     "pembentukan koperasi simpan pinjam di sentra UMKM setempat."))
    elif modal_tier == "Menengah":
        recs.append(("💰", "Penguatan Modal Usaha",
                     "Modal usaha sudah cukup namun perlu dikembangkan. Rekomendasikan program penjaminan kredit "
                     "untuk ekspansi usaha, pelatihan manajemen keuangan, serta akses ke pembiayaan "
                     "non-bank seperti P2P lending dan modal ventura lokal."))
    else:
        recs.append(("💰", "Optimalisasi Modal",
                     "Modal usaha sudah tinggi. Arahkan ke optimalisasi struktur permodalan, investasi pada "
                     "teknologi produksi, dan diversifikasi usaha. Dorong menjadi anchor UMKM yang dapat "
                     "bermitra dengan UMKM modal rendah melalui program kemitraan daerah."))

    # --- Omset ---
    if omset_tier == "Rendah":
        recs.append(("📈", "Peningkatan Omset & Pasar",
                     "Omset masih rendah. Fokus pada perluasan akses pasar melalui pameran UMKM, "
                     "integrasi ke marketplace lokal dan nasional, serta pelatihan teknik pemasaran "
                     "digital dan strategi penetapan harga yang kompetitif."))
    elif omset_tier == "Menengah":
        recs.append(("📈", "Akselerasi Pertumbuhan Omset",
                     "Omset menengah — berpotensi tumbuh signifikan. Rekomendasikan program pendampingan "
                     "pemasaran digital, akses ke platform e-commerce, serta fasilitasi kerja sama B2B "
                     "dengan perusahaan besar melalui program CSR dan kemitraan strategis."))
    else:
        recs.append(("📈", "Stabilisasi & Ekspansi Pasar",
                     "Omset sudah tinggi. Fokuskan pada ekspansi ke pasar luar daerah atau ekspor, "
                     "diversifikasi produk, serta pembangunan brand yang kuat. Dukung dengan fasilitas "
                     "sertifikasi produk halal, SNI, dan standar ekspor."))

    # --- Tenaga Kerja ---
    if tk_tier == "Rendah":
        recs.append(("👥", "Pengembangan SDM Mikro",
                     "Usaha masih bersifat mikro dengan tenaga kerja minimal. Berikan pelatihan keterampilan "
                     "teknis (vokasi), fasilitasi program magang UMKM, serta dorong kolaborasi antar UMKM "
                     "kecil untuk berbagi tenaga kerja pada musim puncak produksi."))
    elif tk_tier == "Menengah":
        recs.append(("👥", "Peningkatan Kapasitas SDM",
                     "Jumlah tenaga kerja sedang. Rekomendasikan pelatihan manajerial dan kepemimpinan "
                     "bagi pemilik usaha, sertifikasi kompetensi karyawan, serta program produktivitas "
                     "tenaga kerja melalui Balai Latihan Kerja (BLK) setempat."))
    else:
        recs.append(("👥", "Tata Kelola SDM Profesional",
                     "Tenaga kerja besar — perlu tata kelola SDM yang baik. Dorong penerapan sistem "
                     "manajemen SDM, kepatuhan terhadap regulasi ketenagakerjaan, akses ke program "
                     "BPJS Ketenagakerjaan, serta pengembangan struktur organisasi yang formal."))

    # --- Izin Usaha ---
    if izin_dom == 1:
        recs.append(("📋", "Percepatan Legalisasi Usaha",
                     "Mayoritas UMKM memiliki izin minimal. Prioritaskan program fasilitasi pengurusan NIB "
                     "(Nomor Induk Berusaha) melalui OSS, sosialisasi manfaat legalitas usaha, serta "
                     "kemudahan akses layanan perizinan satu pintu (PTSP) di tingkat kecamatan."))
    elif izin_dom == 2:
        recs.append(("📋", "Peningkatan Kelengkapan Izin",
                     "Izin sudah cukup namun belum lengkap. Dorong pengurusan izin tambahan seperti PIRT, "
                     "sertifikat halal MUI, izin edar BPOM, dan SIUP sesuai bidang usaha untuk membuka "
                     "akses ke pasar yang lebih luas dan program pemerintah."))
    else:
        recs.append(("📋", "Pemanfaatan Legalitas untuk Ekspansi",
                     "Izin sudah lengkap — ini merupakan keunggulan kompetitif. Manfaatkan legalitas "
                     "untuk mengakses pengadaan pemerintah (e-Katalog LKPP), tender swasta besar, "
                     "dan program pendanaan berbasis legalitas seperti KUR Super Mikro."))

    # --- Platform Digital ---
    if pd_dom == 1:
        recs.append(("💻", "Transformasi Digital Tahap Awal",
                     "UMKM belum memanfaatkan platform digital. Berikan pelatihan literasi digital dasar, "
                     "fasilitasi pembuatan akun di marketplace (Tokopedia, Shopee, Bukalapak), "
                     "serta pendampingan onboarding digital oleh Dinas Koperasi dan UMKM setempat."))
    elif pd_dom == 2:
        recs.append(("💻", "Pendalaman Ekosistem Digital",
                     "Sudah menggunakan 1–2 platform digital. Tingkatkan ke strategi multi-channel: "
                     "kombinasikan marketplace, media sosial (Instagram, TikTok Shop), dan WhatsApp Business. "
                     "Berikan pelatihan content marketing, manajemen toko digital, dan analitik penjualan."))
    else:
        recs.append(("💻", "Digitalisasi Lanjutan & Inovasi",
                     "Aktif di banyak platform digital. Fokus ke digitalisasi proses bisnis internal: "
                     "sistem kasir digital (POS), manajemen stok, pembukuan digital (Jurnal, BukuWarung), "
                     "serta eksplorasi teknologi AI dan otomasi untuk efisiensi operasional."))

    return recs


def corr_heatmap(corr_df, title):
    """Heatmap korelasi interaktif."""
    labels = corr_df.columns.tolist()
    z = corr_df.values
    text = [[f"{v:.4f}" for v in row] for row in z]
    fig = go.Figure(go.Heatmap(
        z=z, x=labels, y=labels,
        text=text, texttemplate="%{text}",
        textfont=dict(size=13, color="white"),
        colorscale=[
            [0.0,  "#dc2626"],
            [0.25, "#f97316"],
            [0.5,  "#fef9c3"],
            [0.75, "#60a5fa"],
            [1.0,  "#1d4ed8"],
        ],
        zmin=-1, zmax=1,
        colorbar=dict(
            title=dict(text="r", font=dict(color=TEXT)),
            tickfont=dict(color=MUTED),
            thickness=14,
        ),
        hovertemplate="<b>%{y} ↔ %{x}</b><br>r = %{z:.4f}<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text=title, font=dict(size=13, color=TEXT), x=0),
        height=350,
        paper_bgcolor=BG_CARD, plot_bgcolor=BG_CARD,
        font=dict(family="Space Mono, monospace", color=TEXT, size=11),
        margin=dict(l=80, r=20, t=50, b=80),
        xaxis=dict(tickfont=dict(color=TEXT, size=11), showgrid=False),
        yaxis=dict(tickfont=dict(color=TEXT, size=11), showgrid=False),
    )
    return fig

def scatter_matrix_numeric(df_num, col_names):
    """Scatter matrix untuk 3 fitur numerik."""
    fig = px.scatter_matrix(
        df_num,
        dimensions=col_names,
        color_discrete_sequence=[CYAN],
        opacity=0.55,
        labels={c: c for c in col_names},
    )
    fig.update_traces(
        marker=dict(size=4, color=CYAN, line=dict(color=BG_CARD, width=0.5)),
        diagonal_visible=True,
        showupperhalf=True,
    )
    fig.update_layout(
        title=dict(text="Scatter Matrix — Fitur Numerik", font=dict(size=13, color=TEXT), x=0),
        height=500,
        paper_bgcolor=BG_CARD, plot_bgcolor=BG_CARD,
        font=dict(family="Space Mono, monospace", color=TEXT, size=10),
        margin=dict(l=60, r=20, t=50, b=60),
    )
    return fig


# =========================
# SESSION STATE — PAGE NAV
# =========================
if "page" not in st.session_state:
    st.session_state.page = "beranda"


# =========================
# SIDEBAR
# =========================
with st.sidebar:
    st.markdown("""
    <div style="background:linear-gradient(135deg,#1e3a8a,#4f46e5); border-radius:12px;
                 padding:1.2rem 1rem; margin-bottom:0.5rem; text-align:center;">
        <div style="font-size:2rem; margin-bottom:0.4rem;">📊</div>
        <div style="font-family:'Plus Jakarta Sans',sans-serif; font-size:0.92rem; font-weight:800;
                    color:#ffffff; line-height:1.3; margin-bottom:0.2rem;">Fuzzy C-Means Type-2 Clustering<br>UMKM Sidoarjo</div>
        <div style="font-family:'JetBrains Mono',monospace; font-size:0.56rem; color:rgba(191,219,254,0.8);
                    text-transform:uppercase; letter-spacing:0.12em;">Skripsi • Data Mining</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div style="font-family:\'JetBrains Mono\',monospace; font-size:0.6rem; color:#94a3b8; text-transform:uppercase; letter-spacing:0.12em; padding:0.3rem 0.2rem; margin-top:0.3rem;">📌 Navigasi</div>', unsafe_allow_html=True)

    pages = [
        ("🏠", "Beranda",  "beranda"),
        ("📂", "Analisis", "analisis"),
    ]

    for icon, label, key in pages:
        btn_label = f"{icon}  {label}"
        if st.button(btn_label, key=f"nav_{key}", use_container_width=True):
            st.session_state.page = key

    st.markdown(f"""
    <div style="margin: 0.3rem 0; padding: 8px 12px; border-radius: 8px;
                background: #eff6ff; border: 1.5px solid #bfdbfe;">
        <div style="font-family:'JetBrains Mono',monospace; font-size:0.58rem;
                     color:#3b82f6; letter-spacing:0.1em; margin-bottom:2px;">HALAMAN AKTIF</div>
        <div style="font-size:0.82rem; font-weight:700; color:#1e40af;">
            {'🏠 Beranda' if st.session_state.page == 'beranda' else '📂 Analisis'}
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<hr style="border-color:#e2e8f0; margin:0.5rem 0;">', unsafe_allow_html=True)

    if st.session_state.page == "analisis":
        st.markdown('<div style="font-family:\'JetBrains Mono\',monospace; font-size:0.6rem; color:#94a3b8; text-transform:uppercase; letter-spacing:0.12em; padding:0.3rem 0.2rem; margin-top:0.3rem;">⚙️ Konfigurasi</div>', unsafe_allow_html=True)

        st.markdown("""
        <div style="background:#f1f5f9; border-radius:6px; padding:5px 10px; margin:4px 0; border-left:3px solid #94a3b8;"><span style="font-family:'JetBrains Mono',monospace; font-size:0.62rem; color:#64748b; font-weight:700; letter-spacing:0.08em;">🔧 TRANSFORMASI</span></div>
        """, unsafe_allow_html=True)

        eps = st.number_input("Epsilon (anti zero-divide)", value=1e-9, format="%.10f")
        make_ratio_tk = st.checkbox("Rasio TK / OMSET", value=False)

        st.markdown("""
        <div style="background:#ecfeff; border-radius:6px; padding:5px 10px; margin:8px 0 4px 0; border-left:3px solid #0891b2;"><span style="font-family:'JetBrains Mono',monospace; font-size:0.62rem; color:#0e7490; font-weight:700; letter-spacing:0.08em;">🔍 KORELASI</span></div>
        """, unsafe_allow_html=True)

        corr_method = st.selectbox("Metode Korelasi", ["pearson", "spearman", "kendall"], index=0)

        st.markdown("""
        <div style="background:#f1f5f9; border-radius:6px; padding:5px 10px; margin:8px 0 4px 0; border-left:3px solid #94a3b8;"><span style="font-family:'JetBrains Mono',monospace; font-size:0.62rem; color:#64748b; font-weight:700; letter-spacing:0.08em;">⚙️ FCM UMUM</span></div>
        """, unsafe_allow_html=True)

        error   = st.number_input("Error tolerance", value=0.001, format="%.6f")
        maxiter = st.number_input("Max iterasi", value=300, step=50)

        st.markdown("""
        <div style="background:#eff6ff; border-radius:6px; padding:5px 10px; margin:8px 0 4px 0; border-left:3px solid #2563eb;"><span style="font-family:'JetBrains Mono',monospace; font-size:0.62rem; color:#1d4ed8; font-weight:700; letter-spacing:0.08em;">🔵 FCM TYPE-1</span></div>
        """, unsafe_allow_html=True)

        c_min, c_max = st.slider("Rentang c", 2, 15, (2, 10))
        m_t1   = st.number_input("Fuzzifier m", value=3.0, step=0.1, key="m_t1")
        seed_t1= st.number_input("Seed", value=42, step=1, key="seed_t1")

        st.markdown("""
        <div style="background:#fff7ed; border-radius:6px; padding:5px 10px; margin:8px 0 4px 0; border-left:3px solid #ea580c;"><span style="font-family:'JetBrains Mono',monospace; font-size:0.62rem; color:#c2410c; font-weight:700; letter-spacing:0.08em;">🟠 FCM TYPE-2</span></div>
        """, unsafe_allow_html=True)

        k_min, k_max = st.slider("Rentang k", 2, 15, (2, 10))
        m1 = st.number_input("m₁ (lower bound)", value=1.8, step=0.1)
        m2 = st.number_input("m₂ (upper bound)", value=3.0, step=0.1)
        seed_from = st.number_input("Seed dari", value=0, step=1)
        seed_to   = st.number_input("Seed sampai", value=30, step=1)

    else:
        eps = 1e-9
        make_ratio_tk = False
        corr_method = "pearson"
        error = 0.001
        maxiter = 300
        c_min, c_max = 2, 10
        m_t1 = 3.0
        seed_t1 = 42
        k_min, k_max = 2, 10
        m1, m2 = 1.8, 3.0
        seed_from, seed_to = 0, 30

    st.markdown('<hr style="border-color:#e2e8f0; margin:0.5rem 0;">', unsafe_allow_html=True)

    st.markdown("""
    <div style="padding:0.8rem 0.5rem; text-align:center; border-top:1px solid #e2e8f0; margin-top:0.5rem;">
        <div style="font-family:'JetBrains Mono',monospace; font-size:0.58rem; color:#94a3b8; letter-spacing:0.1em; line-height:1.8;">
            UNIVERSITAS<br>TRUNOJOYO MADURA<br>
            <span style="color:#2563eb;">© 2026 • SKRIPSI</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


# =========================
# PAGE: BERANDA
# =========================
if st.session_state.page == "beranda":

    st.markdown("""
    <div class="hero-header">
        <div class="hero-badge">📚 Tugas Akhir / Skripsi</div>
        <h1 class="hero-title">Implementasi<br><span>Fuzzy C-Means Type-2</span></h1>
        <p class="hero-subtitle">
            Dengan optimasi <strong>Modified Partition Coefficient (MPC)</strong>
            untuk pemetaan profil UMKM Kabupaten Sidoarjo.
        </p>
        <div class="hero-meta">
            <div class="hero-meta-item">
                <span class="hero-meta-label">👤 Peneliti</span>
                <span class="hero-meta-value">Rifqy Alifuddin Alfareza</span>
            </div>
            <div class="hero-meta-item">
                <span class="hero-meta-label">👤 NIM</span>
                <span class="hero-meta-value">220441100131</span>
            </div>
            <div class="hero-meta-item">
                <span class="hero-meta-label">🏫 Institusi</span>
                <span class="hero-meta-value">Universitas Trunojoyo Madura</span>
            </div>
            <div class="hero-meta-item">
                <span class="hero-meta-label">📍 Objek Penelitian</span>
                <span class="hero-meta-value">UMKM Kabupaten Sidoarjo</span>
            </div>
            <div class="hero-meta-item">
                <span class="hero-meta-label">📅 Tahun</span>
                <span class="hero-meta-value">2026</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="section-header">
        <span class="section-num">01</span>
        <h3 class="section-title">Tentang Sistem Ini</h3>
    </div>
    """, unsafe_allow_html=True)

    col_about1, col_about2 = st.columns([1.6, 1])
    with col_about1:
        st.markdown("""
        <div class="info-card blue-accent">
            <div style="font-size:0.82rem; color:#475569; line-height:1.9;">
                <p>
                Sistem ini merupakan implementasi metode <strong>Fuzzy C-Means (FCM) Type-2</strong> yang dikembangkan
                sebagai tugas akhir. FCM Type-2 merupakan perluasan dari FCM Type-1 konvensional yang menggunakan
                <em>interval-valued fuzzy sets</em> untuk merepresentasikan ketidakpastian dalam penentuan derajat keanggotaan data.
                </p>
                <p>
                Objek penelitian adalah <strong>data UMKM Kabupaten Sidoarjo 2026 </strong> , yang mencakup variabel modal usaha,
                omset per bulan, jumlah tenaga kerja, kelengkapan izin usaha, dan penggunaan platform digital.
                Sebelum pemodelan, dilakukan <strong>analisis korelasi</strong> terhadap tiga fitur numerik utama
                (Modal, Omset, Tenaga Kerja) untuk memahami hubungan antar variabel.
                </p>
                <p>
                Kriteria pemilihan klaster optimal menggunakan indeks <strong>Modified Partition Coefficient (MPC)</strong>,
                yang memberikan evaluasi kualitas klasterisasi lebih adil dengan mengoreksi bias akibat jumlah klaster.
                </p>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_about2:
        st.markdown("""
        <div style="background: linear-gradient(135deg, #1e3a8a, #4f46e5);
                    border-radius: 16px; padding: 1.8rem; text-align:center;
                    box-shadow: 0 8px 32px rgba(37,99,235,0.35);">
            <div style="font-size:3rem; margin-bottom:0.5rem;">🧩</div>
            <div style="font-family:'Plus Jakarta Sans',sans-serif; font-size:1rem;
                        font-weight:800; color:white; margin-bottom:0.5rem;">
                FCM Type-2
            </div>
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.65rem;
                        color:rgba(191,219,254,0.8); letter-spacing:0.1em; text-transform:uppercase;
                        margin-bottom:1rem;">
                Interval-Valued Fuzzy Sets
            </div>
            <div style="display:flex; justify-content:center; gap:0.5rem; flex-wrap:wrap;">
                <span style="background:rgba(255,255,255,0.15); border-radius:6px; padding:4px 10px;
                             font-size:0.72rem; color:white; font-weight:600;">U_lower</span>
                <span style="background:rgba(255,255,255,0.15); border-radius:6px; padding:4px 10px;
                             font-size:0.72rem; color:white; font-weight:600;">U_upper</span>
                <span style="background:rgba(255,255,255,0.3); border-radius:6px; padding:4px 10px;
                             font-size:0.72rem; color:white; font-weight:700;">Ū (U_bar)</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="section-header">
        <span class="section-num">02</span>
        <h3 class="section-title">Fitur Utama Sistem</h3>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="feature-grid">
        <div class="feature-card" style="--c1:#2563eb; --c2:#4f46e5;">
            <div class="feature-icon">📥</div>
            <div class="feature-title">Upload Dataset Fleksibel</div>
            <div class="feature-desc">Mendukung format CSV dan XLSX. Mapping kolom dapat disesuaikan dengan nama kolom di dataset Anda.</div>
        </div>
        <div class="feature-card" style="--c1:#059669; --c2:#0891b2;">
            <div class="feature-icon">⚙️</div>
            <div class="feature-title">Transformasi Otomatis</div>
            <div class="feature-desc">Ekstraksi jumlah izin dan platform digital dari teks secara otomatis ke nilai kategorikal.</div>
        </div>
        <div class="feature-card" style="--c1:#0891b2; --c2:#059669;">
            <div class="feature-icon">🔍</div>
            <div class="feature-title">Analisis Korelasi</div>
            <div class="feature-desc">Heatmap korelasi + scatter matrix untuk 3 fitur numerik (Modal, Omset, TK). Mendukung Pearson, Spearman, Kendall.</div>
        </div>
        <div class="feature-card" style="--c1:#7c3aed; --c2:#db2777;">
            <div class="feature-icon">🔵</div>
            <div class="feature-title">FCM Type-1</div>
            <div class="feature-desc">Klasterisasi fuzzy konvensional dengan pencarian c optimal menggunakan indeks MPC dan PC.</div>
        </div>
        <div class="feature-card" style="--c1:#ea580c; --c2:#d97706;">
            <div class="feature-icon">🟠</div>
            <div class="feature-title">FCM Type-2</div>
            <div class="feature-desc">Klasterisasi interval-valued fuzzy dengan optimasi seed dan pencarian k optimal berdasarkan MPC Type-2.</div>
        </div>
        <div class="feature-card" style="--c1:#db2777; --c2:#9333ea;">
            <div class="feature-icon">📊</div>
            <div class="feature-title">Visualisasi Interaktif</div>
            <div class="feature-desc">Grafik kurva MPC, heatmap membership, radar centroid, distribusi klaster, dan chart perbandingan.</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="section-header">
        <span class="section-num">03</span>
        <h3 class="section-title">Alur Kerja Sistem</h3>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="step-grid">
        <div class="step-card">
            <div class="step-num">STEP 01</div>
            <div class="step-title">📂 Upload Data</div>
            <div class="step-desc">Unggah dataset UMKM dalam format CSV atau Excel, lalu mapping kolom yang sesuai.</div>
        </div>
        <div class="step-card">
            <div class="step-num">STEP 02</div>
            <div class="step-title">🔧 Pra-pemrosesan</div>
            <div class="step-desc">Ekstraksi fitur teks (izin & platform) dan normalisasi MaxAbsScaler untuk fitur numerik.</div>
        </div>
        <div class="step-card">
            <div class="step-num">STEP 03</div>
            <div class="step-title">🔍 Cek Korelasi</div>
            <div class="step-desc">Analisis korelasi Pearson/Spearman/Kendall antar 3 fitur numerik utama + scatter matrix.</div>
        </div>
        <div class="step-card">
            <div class="step-num">STEP 04</div>
            <div class="step-title">🔵 FCM Type-1</div>
            <div class="step-desc">Jalankan FCM Type-1 untuk rentang c yang dipilih, evaluasi MPC setiap nilai c.</div>
        </div>
        <div class="step-card">
            <div class="step-num">STEP 05</div>
            <div class="step-title">🟠 FCM Type-2</div>
            <div class="step-desc">Jalankan FCM Type-2 dengan m₁ dan m₂, cari seed terbaik, evaluasi MPC_T2.</div>
        </div>
        <div class="step-card">
            <div class="step-num">STEP 06</div>
            <div class="step-title">⬇️ Ekspor</div>
            <div class="step-desc">Unduh hasil akhir klasterisasi dengan label klaster dan derajat keanggotaan tiap UMKM.</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="section-header">
        <span class="section-num">04</span>
        <h3 class="section-title">Landasan Teori Singkat</h3>
    </div>
    """, unsafe_allow_html=True)

    col_t1, col_t2, col_t3 = st.columns(3)

    with col_t1:
        st.markdown("""
        <div class="info-card blue-accent">
            <div style="font-size:1.4rem; margin-bottom:0.5rem;">🔵</div>
            <strong>FCM Type-1</strong>
            <div style="font-size:0.8rem; color:#475569; margin-top:0.5rem; line-height:1.7;">
                Metode klasterisasi fuzzy klasik dimana setiap data memiliki derajat keanggotaan
                <em>μ ∈ [0,1]</em> terhadap setiap klaster.
                Menggunakan satu nilai fuzzifier <strong>m</strong> untuk mengontrol tingkat
                kekaburan (fuzziness) partisi.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_t2:
        st.markdown("""
        <div class="info-card orange-accent">
            <div style="font-size:1.4rem; margin-bottom:0.5rem;">🟠</div>
            <strong>FCM Type-2</strong>
            <div style="font-size:0.8rem; color:#475569; margin-top:0.5rem; line-height:1.7;">
                Menggunakan <em>interval type-2 fuzzy sets</em> dengan dua fuzzifier
                <strong>m₁</strong> (lower) dan <strong>m₂</strong> (upper).
                Menghasilkan U_lower, U_upper, dan Ū (rata-rata)
                untuk merepresentasikan ketidakpastian lebih baik.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_t3:
        st.markdown("""
        <div class="info-card purple-accent">
            <div style="font-size:1.4rem; margin-bottom:0.5rem;">📐</div>
            <strong>Indeks MPC</strong>
            <div style="font-size:0.8rem; color:#475569; margin-top:0.5rem; line-height:1.7;">
                <em>Modified Partition Coefficient</em> mengoreksi PC agar tidak bias
                terhadap jumlah klaster.
                Nilai MPC mendekati <strong>1</strong> menandakan klaster yang
                kompak dan terpisah baik. Rumus: MPC = (PC − 1/c) / (1 − 1/c).
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="section-header">
        <span class="section-num">05</span>
        <h3 class="section-title">Variabel Penelitian</h3>
    </div>
    """, unsafe_allow_html=True)

    var_data = {
        "Variabel": ["Modal Usaha", "Omset per Bulan", "Tenaga Kerja", "Izin Usaha", "Platform Digital"],
        "Deskripsi": [
            "Besar modal awal yang dimiliki UMKM (Rp)",
            "Pendapatan kotor per bulan (Rp)",
            "Jumlah karyawan/tenaga kerja",
            "Jenis & jumlah izin yang dimiliki (NIB, SIUP, dll)",
            "Platform digital yang digunakan (Tokopedia, Shopee, dll)"
        ],
        "Tipe": ["Numerik", "Numerik", "Numerik", "Teks → Kategori", "Teks → Kategori"],
        "Peran": ["Fitur Modeling", "Fitur Modeling", "Fitur Modeling", "Fitur Modeling", "Fitur Modeling"],
        "Normalisasi": ["MaxAbsScaler", "MaxAbsScaler", "MaxAbsScaler", "Label [1,2,3]", "Label [1,2,3]"]
    }
    st.dataframe(pd.DataFrame(var_data), use_container_width=True, hide_index=True)

    # st.markdown("""
    # <div style="background:#fef9c3; border:1px solid #fde047; border-radius:10px; padding:0.9rem 1.2rem; margin:1rem 0;">
    #     <span style="font-family:'JetBrains Mono',monospace; font-size:0.72rem; font-weight:700; color:#854d0e;">
    #         ℹ️ CATATAN MODELING
    #     </span>
    #     <div style="font-size:0.82rem; color:#713f12; margin-top:0.4rem; line-height:1.6;">
    #         Fitur <strong>Rasio Modal/Omset</strong> <em>tidak digunakan</em> dalam proses clustering FCM.
    #         Modeling hanya menggunakan 5 fitur inti: Modal, Omset, Tenaga Kerja, Izin Usaha (trans), dan Platform Digital (trans).
    #     </div>
    # </div>
    # """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("📂  Mulai Analisis →", type="primary", use_container_width=True):
        st.session_state.page = "analisis"
        st.rerun()

    st.markdown("""
    <div style="text-align:center; padding: 2rem; margin-top:2rem; border-top: 2px solid rgba(99,102,241,0.12);">
        <span style="font-family:'JetBrains Mono',monospace; font-size:0.65rem; color:#94a3b8; letter-spacing:0.1em;">
            FCM TYPE-2 • OPTIMASI MPC • PEMETAAN UMKM SIDOARJO • SKRIPSI
        </span>
    </div>
    """, unsafe_allow_html=True)


# =========================
# PAGE: ANALISIS
# =========================
elif st.session_state.page == "analisis":

    st.markdown("""
    <div class="hero-header" style="padding:2rem 2.5rem;">
        <div class="hero-badge">📊 Dashboard</div>
        <h1 class="hero-title" style="font-size:2rem;">Analisis <span>Clustering Fuzzy C-Means Type-2</span></h1>
        <p class="hero-subtitle" style="font-size:0.9rem; margin-top:0.5rem;">
            Upload dataset UMKM, konfigurasi parameter di sidebar, lalu jalankan analisis FCM Type-1 &amp; Type-2.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── FILE UPLOAD ─────────────────────────────────────────────
    st.markdown("""
    <div class="section-header">
        <span class="section-num">01</span>
        <h3 class="section-title">Upload Dataset</h3>
    </div>
    """, unsafe_allow_html=True)

    col_modal_default = "MODAL"
    col_omset_default = "OMSET PER BULAN"
    col_tk_default    = "TENAGA KERJA"
    col_izin_default  = "IZIN"
    col_pd_default    = "PLATFORM DIGITAL"

    uploaded = st.file_uploader(
        "Dataset UMKM (CSV / XLSX)",
        type=["csv", "xlsx"],
        help="Upload file CSV atau Excel berisi data UMKM."
    )

    if uploaded is None:
        st.markdown("""
        <div style="background:#eff6ff; border:2px dashed rgba(37,99,235,0.25); border-radius:14px;
                     padding:2.5rem; text-align:center; margin:1rem 0;">
            <div style="font-size:2.5rem; margin-bottom:0.75rem;">📂</div>
            <div style="color:#475569; font-family:'JetBrains Mono',monospace; font-size:0.82rem;">
                Belum ada file — upload CSV atau XLSX untuk memulai analisis
            </div>
        </div>
        """, unsafe_allow_html=True)
        st.stop()

    if uploaded.name.lower().endswith(".csv"):
        df = pd.read_csv(uploaded)
    else:
        df = pd.read_excel(uploaded)

    st.markdown("""
    <div class="section-header">
        <span class="section-num">02</span>
        <h3 class="section-title">Preview Dataset</h3>
    </div>
    """, unsafe_allow_html=True)

    col_info1, col_info2, col_info3 = st.columns(3)
    with col_info1:
        st.metric("Total Baris", f"{len(df):,}")
    with col_info2:
        st.metric("Total Kolom", len(df.columns))
    with col_info3:
        fname = uploaded.name
        st.metric("File", fname[:20] + "..." if len(fname) > 20 else fname)

    st.dataframe(df.head(10), use_container_width=True)

    cols = df.columns.tolist()

    st.markdown("""
    <div class="section-header" style="margin-top:2rem;">
        <span class="section-num">03</span>
        <h3 class="section-title">Mapping Kolom</h3>
    </div>
    """, unsafe_allow_html=True)

    mc1, mc2, mc3 = st.columns(3)
    mc4, mc5 = st.columns(2)

    with mc1:
        col_modal = st.selectbox("Kolom MODAL", cols, index=cols.index(col_modal_default) if col_modal_default in cols else 0)
    with mc2:
        col_omset = st.selectbox("Kolom OMSET PER BULAN", cols, index=cols.index(col_omset_default) if col_omset_default in cols else 0)
    with mc3:
        col_tk    = st.selectbox("Kolom TENAGA KERJA", cols, index=cols.index(col_tk_default) if col_tk_default in cols else 0)
    with mc4:
        col_izin  = st.selectbox("Kolom IZIN (teks)", cols, index=cols.index(col_izin_default) if col_izin_default in cols else 0)
    with mc5:
        col_pd    = st.selectbox("Kolom PLATFORM DIGITAL (teks)", cols, index=cols.index(col_pd_default) if col_pd_default in cols else 0)

    st.markdown("<br>", unsafe_allow_html=True)
    run_btn = st.button("🚀  Jalankan Analisis Clustering", type="primary", use_container_width=True)
    if not run_btn:
        st.stop()

    # ── TRANSFORMASI ────────────────────────────────────────────
    st.markdown("""
    <div class="section-header">
        <span class="section-num">04</span>
        <h3 class="section-title">Transformasi Data</h3>
    </div>
    """, unsafe_allow_html=True)

    with st.spinner("Memproses transformasi data..."):
        df_work = df.copy()
        for col in [col_pd, col_izin]:
            df_work[col] = (df_work[col].astype(str)
                            .replace("nan", pd.NA)
                            .replace(r'^\s*$', pd.NA, regex=True)
                            .fillna("tidak ada"))

        # Rasio dibuat tapi TIDAK dipakai untuk modeling
        df_work["RASIO MODAL OMSET"] = df_work[col_modal].astype(float) / (df_work[col_omset].astype(float) + eps)

        if make_ratio_tk:
            df_work["RASIO TENAGA KERJA OMSET"] = df_work[col_tk].astype(float) / (df_work[col_omset].astype(float) + eps)

        df_work["jumlah_izin"] = df_work[col_izin].apply(hitung)
        df_work["jumlah_platform_digital"] = df_work[col_pd].apply(hitung)

        df_work["IzinUsaha_trans"] = pd.cut(
            df_work["jumlah_izin"],
            bins=[-1, 2, 4, float("inf")], labels=[1, 2, 3]
        ).astype(int)

        df_work["PlatformDigital_trans"] = pd.cut(
            df_work["jumlah_platform_digital"],
            bins=[-1, 0, 2, float("inf")], labels=[1, 2, 3]
        ).astype(int)

    st.markdown("<span class='tag tag-t1'>PREVIEW</span> Hasil transformasi kolom izin & platform digital", unsafe_allow_html=True)
    st.dataframe(
        df_work[[col_izin, "jumlah_izin", "IzinUsaha_trans",
                 col_pd, "jumlah_platform_digital", "PlatformDigital_trans"]].head(10),
        use_container_width=True
    )

    # ══════════════════════════════════════════════════════
    # ── CEK KORELASI FITUR NUMERIK ─────────────────────────
    # ══════════════════════════════════════════════════════
    st.markdown("""
    <div class="section-header">
        <span class="section-num">05</span>
        <h3 class="section-title">Analisis Korelasi — 3 Fitur Numerik</h3>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="info-card teal-accent">
        <div style="font-size:0.82rem; color:#475569; line-height:1.8;">
            Analisis korelasi dilakukan terhadap tiga fitur numerik utama:
            <strong>{col_modal}</strong>, <strong>{col_omset}</strong>, dan <strong>{col_tk}</strong>.
            Metode yang digunakan: <strong style="color:#0891b2;">{corr_method.capitalize()}</strong>.
            Nilai korelasi berkisar −1 (negatif sempurna) hingga +1 (positif sempurna).
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Hitung korelasi
    df_num_corr = df_work[[col_modal, col_omset, col_tk]].apply(pd.to_numeric, errors="coerce").dropna()
    corr_df = df_num_corr.corr(method=corr_method)

    # Label pendek untuk tampilan
    short_labels = {col_modal: "Modal", col_omset: "Omset", col_tk: "Tenaga Kerja"}
    corr_df_display = corr_df.rename(index=short_labels, columns=short_labels)

    # --- Row 1: Heatmap + Tabel ----
    corr_col1, corr_col2 = st.columns([1.4, 1])

    with corr_col1:
        st.markdown(f"<span class='tag tag-corr'>HEATMAP</span> Matriks korelasi {corr_method.capitalize()}", unsafe_allow_html=True)
        st.plotly_chart(
            corr_heatmap(corr_df_display, f"Heatmap Korelasi {corr_method.capitalize()} — Modal, Omset, Tenaga Kerja"),
            use_container_width=True
        )

    with corr_col2:
        st.markdown("<span class='tag tag-corr'>TABEL</span> Nilai korelasi lengkap", unsafe_allow_html=True)
        st.dataframe(
            corr_df_display.style.background_gradient(cmap="RdYlBu", vmin=-1, vmax=1).format("{:.4f}"),
            use_container_width=True
        )

        # --- Interpretasi pasangan ----
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("""
        <div style="font-family:'JetBrains Mono',monospace; font-size:0.62rem; color:#94a3b8;
                    text-transform:uppercase; letter-spacing:0.1em; margin-bottom:0.5rem;">
            📋 Interpretasi Pasangan
        </div>
        """, unsafe_allow_html=True)

        pairs = [
            (col_modal, col_omset, "Modal ↔ Omset"),
            (col_modal, col_tk,    "Modal ↔ TK"),
            (col_omset, col_tk,    "Omset ↔ TK"),
        ]
        for c1, c2, label in pairs:
            r_val = corr_df.loc[c1, c2]
            interp, css_cls = interpret_correlation(r_val)
            st.markdown(f"""
            <div class="corr-badge {css_cls}" style="width:100%; margin:4px 0; justify-content:space-between;">
                <span>{label}</span>
                <span style="font-family:'JetBrains Mono',monospace; font-size:0.72rem;">
                    r = {r_val:.4f} &nbsp;|&nbsp; {interp}
                </span>
            </div>
            """, unsafe_allow_html=True)

    # --- Row 2: Scatter Matrix ----
    st.markdown("<span class='tag tag-corr'>SCATTER MATRIX</span> Hubungan antar pasangan fitur numerik", unsafe_allow_html=True)
    st.plotly_chart(scatter_matrix_numeric(df_num_corr, [col_modal, col_omset, col_tk]), use_container_width=True)

    # --- Statistik Deskriptif ----
    with st.expander("📊 Statistik Deskriptif — 3 Fitur Numerik"):
        st.dataframe(
            df_num_corr.describe().T.rename(columns={
                "count":"N", "mean":"Rata-rata", "std":"Std. Dev",
                "min":"Min", "25%":"Q1", "50%":"Median", "75%":"Q3", "max":"Max"
            }).style.format("{:,.2f}"),
            use_container_width=True
        )

    # ── SCALING ─────────────────────────────────────────────────
    st.markdown("""
    <div class="section-header">
        <span class="section-num">06</span>
        <h3 class="section-title">Normalisasi Data — MaxAbsScaler</h3>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="background:#fef9c3; border:1px solid #fde047; border-radius:10px; padding:0.9rem 1.2rem; margin-bottom:1rem;">
        <span style="font-family:'JetBrains Mono',monospace; font-size:0.72rem; font-weight:700; color:#854d0e;">
            ℹ️ FITUR YANG DIGUNAKAN UNTUK MODELING FCM
        </span>
        <div style="font-size:0.82rem; color:#713f12; margin-top:0.4rem; line-height:1.6;">
            Modeling FCM menggunakan <strong>5 fitur</strong>:
            Modal, Omset per Bulan, Tenaga Kerja, Izin Usaha (trans), Platform Digital (trans).
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Hanya 3 fitur numerik + 2 kategorikal (TANPA rasio)
    SCALE_COLS = [col_modal, col_omset, col_tk]
    CAT_COLS   = ["IzinUsaha_trans", "PlatformDigital_trans"]
    ALL_COLS   = SCALE_COLS + CAT_COLS

    fitur_kolom_raw = df_work[ALL_COLS].copy()
    fitur_kolom = fitur_kolom_raw.copy()
    scaler = MaxAbsScaler()
    fitur_kolom[SCALE_COLS] = scaler.fit_transform(fitur_kolom[SCALE_COLS])

    X     = fitur_kolom.to_numpy(dtype=float)
    X_fcm = X.T

    sc1, sc2, sc3 = st.columns(3)
    with sc1:
        st.metric("Fitur Diskala (Numerik)", len(SCALE_COLS))
    with sc2:
        st.metric("Fitur Kategorikal", len(CAT_COLS))
    with sc3:
        st.metric("Total Fitur Modeling", len(ALL_COLS))

    st.markdown("<span class='tag tag-t1'>SEBELUM</span> Data Asli (5 baris pertama)", unsafe_allow_html=True)
    st.dataframe(fitur_kolom_raw.head(5).style.format({
        col_modal: "{:,.0f}", col_omset: "{:,.0f}", col_tk: "{:,.0f}"
    }), use_container_width=True)

    st.markdown("<span class='tag tag-t2'>SESUDAH</span> Data Setelah MaxAbsScaler (nilai ∈ [-1, 1])", unsafe_allow_html=True)
    st.dataframe(
        fitur_kolom.head(5).style.format("{:.6f}").background_gradient(
            cmap="Blues", subset=SCALE_COLS, vmin=0, vmax=1
        ),
        use_container_width=True
    )

    with st.expander("🔍 Lihat nilai MaxAbs per fitur (faktor pembagi)"):
        max_abs_vals = pd.DataFrame({
            "Fitur": SCALE_COLS,
            "Nilai Maksimum Absolut": scaler.max_abs_,
            "Keterangan": [f"Setiap nilai dibagi {v:,.2f}" for v in scaler.max_abs_]
        })
        st.dataframe(max_abs_vals, use_container_width=True, hide_index=True)
        st.markdown("<span class='tag tag-t1'>STATISTIK</span> Setelah scaling", unsafe_allow_html=True)
        st.dataframe(fitur_kolom[ALL_COLS].describe().round(6), use_container_width=True)

    # ── TABS ────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs(["🔵  FCM Type-1", "🟠  FCM Type-2", "📊  Perbandingan", "🔬  Analisis Profil Klaster"])

    # ---- TYPE-1 ----
    with tab1:
        st.markdown("""
        <div class="section-header">
            <span class="section-num">07</span>
            <h3 class="section-title">FCM Type-1 — Optimasi MPC</h3>
        </div>
        """, unsafe_allow_html=True)

        with st.spinner("Menjalankan FCM Type-1..."):
            df_eval_t1, best_t1 = fcm_type1_eval(
                X_fcm, c_min=c_min, c_max=c_max, m=m_t1,
                error=float(error), maxiter=int(maxiter), seed=int(seed_t1)
            )
            c_opt    = best_t1["c"]
            U1       = best_t1["U"]
            labels_t1 = np.argmax(U1, axis=0)
            sil_t1   = safe_silhouette(X, labels_t1)

        df_out = df_work.copy()
        df_out["cluster_t1"] = labels_t1
        for i in range(c_opt):
            df_out[f"mu_t1_c{i+1}"] = U1[i, :]

        m_col1, m_col2, m_col3, m_col4, m_col5 = st.columns(5)
        with m_col1: st.metric("Klaster Optimal (c)", c_opt)
        with m_col2: st.metric("MPC", f"{best_t1['MPC']:.4f}")
        with m_col3: st.metric("PC / FPC", f"{best_t1['PC']:.4f}")
        with m_col4: st.metric("Iterasi", best_t1["iter"])
        with m_col5: st.metric("Silhouette", "NaN" if np.isnan(sil_t1) else f"{sil_t1:.4f}")

        col_table, col_chart = st.columns([1.1, 1])
        with col_table:
            st.markdown("<span class='tag tag-t1'>TABEL</span> Evaluasi semua nilai c", unsafe_allow_html=True)
            st.dataframe(df_eval_t1.style.highlight_max(subset=["MPC"], color="#dbeafe"), use_container_width=True)
        with col_chart:
            st.markdown("<span class='tag tag-t1'>GRAFIK</span> Kurva MPC vs Jumlah Klaster", unsafe_allow_html=True)
            st.plotly_chart(
                mpc_line_chart(df_eval_t1, "c", "MPC", "Nilai MPC per Jumlah Klaster (Type-1)", color=CYAN),
                use_container_width=True
            )

        gc1, gc2 = st.columns(2)
        with gc1:
            st.markdown("<span class='tag tag-t1'>DISTRIBUSI</span> Anggota per klaster", unsafe_allow_html=True)
            st.plotly_chart(bar_cluster_chart(labels_t1, "Distribusi Klaster — FCM Type-1"), use_container_width=True)
        with gc2:
            st.markdown("<span class='tag tag-t1'>HEATMAP</span> Membership matrix (sampel pertama)", unsafe_allow_html=True)
            st.plotly_chart(membership_heatmap(U1, "Derajat Keanggotaan μ — Type-1", color_scale="Teal"), use_container_width=True)

        st.markdown("<span class='tag tag-t1'>RADAR</span> Profil centroid tiap klaster", unsafe_allow_html=True)
        feature_names = [col_modal, col_omset, col_tk, "Izin Trans", "Platform Trans"]
        st.plotly_chart(radar_centroid(best_t1["cntr"], feature_names, "Radar Centroid Klaster — Type-1"), use_container_width=True)

    # ---- TYPE-2 ----
    with tab2:
        st.markdown("""
        <div class="section-header">
            <span class="section-num">08</span>
            <h3 class="section-title">FCM Type-2 — Interval Low–Up–Bar + Best Seed</h3>
        </div>
        """, unsafe_allow_html=True)

        with st.spinner(f"Menjalankan FCM Type-2 (seed {seed_from}–{seed_to}, k {k_min}–{k_max})…"):
            seeds = range(int(seed_from), int(seed_to))
            df_eval_t2, k_opt_t2, best_t2 = fcm_type2_eval(
                X_fcm, k_min=k_min, k_max=k_max, seeds=seeds,
                m1=float(m1), m2=float(m2), error=float(error), maxiter=int(maxiter)
            )
            U_low, U_up, U_bar = best_t2["U_low"], best_t2["U_up"], best_t2["U_bar"]
            labels_t2 = np.argmax(U_bar, axis=0)
            sil_t2    = safe_silhouette(X, labels_t2)

        df_out["cluster_t2"] = labels_t2
        for i in range(k_opt_t2):
            df_out[f"mu_low_c{i+1}"] = U_low[i, :]
            df_out[f"mu_up_c{i+1}"]  = U_up[i, :]
            df_out[f"mu_bar_c{i+1}"] = U_bar[i, :]

        m2_col1, m2_col2, m2_col3, m2_col4, m2_col5, m2_col6 = st.columns(6)
        with m2_col1: st.metric("Klaster Optimal (k)", k_opt_t2)
        with m2_col2: st.metric("MPC Type-2", f"{best_t2['MPC_T2']:.4f}")
        with m2_col3: st.metric("PC_bar", f"{best_t2['PC_bar']:.4f}")
        with m2_col4: st.metric("Seed Terbaik", best_t2["seed"])
        with m2_col5: st.metric("Iter m₁/m₂", f"{best_t2['iter_m1']}/{best_t2['iter_m2']}")
        with m2_col6: st.metric("Silhouette", "NaN" if np.isnan(sil_t2) else f"{sil_t2:.4f}")

        col_table2, col_chart2 = st.columns([1.1, 1])
        with col_table2:
            st.markdown("<span class='tag tag-t2'>TABEL</span> Evaluasi semua nilai k", unsafe_allow_html=True)
            st.dataframe(df_eval_t2.style.highlight_max(subset=["MPC_T2"], color="#fed7aa"), use_container_width=True)
        with col_chart2:
            st.markdown("<span class='tag tag-t2'>GRAFIK</span> Kurva MPC_T2 vs Jumlah Klaster", unsafe_allow_html=True)
            st.plotly_chart(
                mpc_line_chart(df_eval_t2, "k", "MPC_T2", "Nilai MPC per Jumlah Klaster (Type-2)", color=ORANGE),
                use_container_width=True
            )

        gc3, gc4 = st.columns(2)
        with gc3:
            st.markdown("<span class='tag tag-t2'>DISTRIBUSI</span> Anggota per klaster", unsafe_allow_html=True)
            st.plotly_chart(bar_cluster_chart(labels_t2, "Distribusi Klaster — FCM Type-2"), use_container_width=True)
        with gc4:
            st.markdown("<span class='tag tag-t2'>HEATMAP</span> Membership matrix U_bar (sampel pertama)", unsafe_allow_html=True)
            st.plotly_chart(membership_heatmap(U_bar, "Derajat Keanggotaan μ̄ — Type-2", color_scale="Oranges"), use_container_width=True)

        st.markdown("<span class='tag tag-t2'>RADAR</span> Profil centroid interval Type-2", unsafe_allow_html=True)
        feature_names2 = [col_modal, col_omset, col_tk, "Izin Trans", "Platform Trans"]
        cntr_t2_approx = (U_bar @ X) / (U_bar.sum(axis=1, keepdims=True) + 1e-9)
        st.plotly_chart(radar_centroid(cntr_t2_approx, feature_names2, "Radar Centroid Klaster — Type-2 (U_bar weighted)"), use_container_width=True)

    # ---- PERBANDINGAN ----
    with tab3:
        st.markdown("""
        <div class="section-header">
            <span class="section-num">09</span>
            <h3 class="section-title">Ringkasan Perbandingan</h3>
        </div>
        """, unsafe_allow_html=True)

        winner = "FCM Type-1" if best_t1["MPC"] >= best_t2["MPC_T2"] else "FCM Type-2"
        winner_mpc = max(best_t1["MPC"], best_t2["MPC_T2"])

        st.markdown(f"""
        <div class="info-card blue-accent">
            <div class="metric-label">🏆 Model Terbaik Berdasarkan MPC</div>
            <div class="winner-badge">⭐ {winner} — MPC {winner_mpc:.4f}</div>
        </div>
        """, unsafe_allow_html=True)

        comparison_df = pd.DataFrame({
            "Algoritma":       ["FCM Type-1", "FCM Type-2"],
            "Klaster Optimal": [int(c_opt), int(k_opt_t2)],
            "MPC":             [round(best_t1["MPC"], 4), round(best_t2["MPC_T2"], 4)],
            "Silhouette":      ["NaN" if np.isnan(sil_t1) else round(sil_t1, 4),
                                "NaN" if np.isnan(sil_t2) else round(sil_t2, 4)],
            "Iterasi":         [int(best_t1["iter"]), f"{best_t2['iter_m1']}/{best_t2['iter_m2']}"],
            "Fitur Modeling":  ["Modal, Omset, TK, Izin, Platform (5 fitur)"] * 2,
        })
        st.dataframe(comparison_df, use_container_width=True, hide_index=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.plotly_chart(comparison_bar(best_t1["MPC"], best_t2["MPC_T2"], sil_t1, sil_t2), use_container_width=True)
        st.plotly_chart(mpc_overlay_chart(df_eval_t1, df_eval_t2), use_container_width=True)
        st.plotly_chart(iter_chart(df_eval_t1, df_eval_t2), use_container_width=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("""
        <div class="section-header">
            <span class="section-num">10</span>
            <h3 class="section-title">Unduh Hasil</h3>
        </div>
        """, unsafe_allow_html=True)

        csv_bytes = df_out.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️  Download Hasil Clustering (CSV)",
            data=csv_bytes,
            file_name="hasil_fcm_clustering.csv",
            mime="text/csv",
            use_container_width=True
        )

    # ---- ANALISIS PROFIL KLASTER ----
    with tab4:
        st.markdown("""
        <div class="section-header">
            <span class="section-num">10</span>
            <h3 class="section-title">Analisis Profil Hasil Klaster</h3>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="info-card blue-accent">
            <div style="font-size:0.83rem; color:#475569; line-height:1.9;">
                Tab ini menyajikan <strong>heatmap profil tiap klaster</strong> hasil FCM Type-1 dan Type-2,
                dilengkapi <strong>interpretasi karakteristik</strong> masing-masing klaster serta
                <strong>rekomendasi kebijakan</strong> yang terdiferensiasi berdasarkan profil tiap segmen UMKM.
                Nilai pada heatmap sudah dinormalisasi (0–1) agar perbandingan antar fitur lebih adil,
                dengan nilai asli ditampilkan di setiap sel.
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Hitung profil
        profiles_t1, _ = cluster_profile_stats(df_work, labels_t1, c_opt,    col_modal, col_omset, col_tk)
        profiles_t2, _ = cluster_profile_stats(df_work, labels_t2, k_opt_t2, col_modal, col_omset, col_tk)
        sem_t1 = label_cluster_auto(profiles_t1, col_modal, col_omset, col_tk)
        sem_t2 = label_cluster_auto(profiles_t2, col_modal, col_omset, col_tk)

        prof_tab1, prof_tab2 = st.tabs([
            f"🔵  Profil FCM Type-1  (c = {c_opt})",
            f"🟠  Profil FCM Type-2  (k = {k_opt_t2})",
        ])

        # ══════════════════════════════════════
        # SUB-TAB TYPE-1
        # ══════════════════════════════════════
        with prof_tab1:

            # ── Heatmap ──────────────────────────────────────────
            st.markdown("""
            <div class="section-header" style="margin-top:1rem;">
                <span class="section-num" style="background:linear-gradient(135deg,#2563eb,#4f46e5);">A</span>
                <h3 class="section-title">Heatmap Profil Klaster — FCM Type-1</h3>
            </div>
            """, unsafe_allow_html=True)
            st.markdown("<span class='tag tag-t1'>HEATMAP</span> Rata-rata tiap fitur per klaster (nilai dinormalisasi, angka = nilai asli)", unsafe_allow_html=True)
            st.plotly_chart(
                profile_heatmap(profiles_t1, c_opt, col_modal, col_omset, col_tk,
                                "Heatmap Profil Klaster — FCM Type-1", colorscale="Blues"),
                use_container_width=True
            )

            # ── Interpretasi ─────────────────────────────────────
            st.markdown("""
            <div class="section-header" style="margin-top:1.5rem;">
                <span class="section-num" style="background:linear-gradient(135deg,#2563eb,#4f46e5);">B</span>
                <h3 class="section-title">Interpretasi Tiap Klaster</h3>
            </div>
            """, unsafe_allow_html=True)

            T1_COLORS = ["#2563eb","#7c3aed","#059669","#db2777","#0891b2",
                         "#d97706","#dc2626","#65a30d","#0e7490","#ea580c"]

            for i in range(c_opt):
                p   = profiles_t1[i]
                sm  = sem_t1[i]
                c_h = T1_COLORS[i % len(T1_COLORS)]
                r_c, g_c, b_c = _hex_to_rgb(c_h)
                modal_mean  = p["num_stats"].loc[col_modal, "Rata-rata"]
                omset_mean  = p["num_stats"].loc[col_omset, "Rata-rata"]
                tk_mean     = p["num_stats"].loc[col_tk,    "Rata-rata"]
                izin_dom    = sm["izin_dom"]
                pd_dom      = sm["pd_dom"]
                izin_label  = _cat_label(izin_dom, "izin").lower()
                pd_label    = _cat_label(pd_dom, "pd").lower()
                modal_lower = sm["modal_tier"].lower()
                omset_lower = sm["omset_tier"].lower()
                tk_lower    = sm["tk_tier"].lower()
                modal_fmt   = f"Rp {modal_mean:,.0f}"
                omset_fmt   = f"Rp {omset_mean:,.0f}"
                tk_fmt      = f"{tk_mean:.1f} orang"
                pct_fmt     = f"{p['pct']:.1f}"
                if sm["modal_tier"] == "Rendah" and sm["omset_tier"] == "Rendah":
                    skala_label = "skala mikro yang masih berkembang"
                elif sm["modal_tier"] == "Menengah":
                    skala_label = "skala kecil menengah yang mulai tumbuh"
                else:
                    skala_label = "skala usaha yang relatif mapan dan berpotensi ekspansi"

                html_interp = (
                    f'<div style="background:rgba({r_c},{g_c},{b_c},0.06); border-left:5px solid {c_h};'
                    f' border-radius:12px; padding:1.1rem 1.4rem; margin:0.7rem 0;">'
                    f'<div style="display:flex; flex-wrap:wrap; gap:0.45rem; align-items:center; margin-bottom:0.75rem;">'
                    f'<span style="background:{c_h}; color:white; border-radius:6px; padding:3px 13px;'
                    f' font-size:0.75rem; font-weight:700; font-family:JetBrains Mono,monospace;">Klaster {i+1}</span>'
                    f'<span style="background:#f1f5f9; color:#334155; border-radius:6px; padding:3px 10px; font-size:0.72rem; font-weight:600;">'
                    f'{p["size"]} UMKM &nbsp;&middot;&nbsp; {pct_fmt}%</span>'
                    f'<span style="background:#dbeafe; color:#1d4ed8; border-radius:6px; padding:3px 10px; font-size:0.72rem; font-weight:600;">'
                    f'Modal {sm["modal_tier"]}</span>'
                    f'<span style="background:#dcfce7; color:#166534; border-radius:6px; padding:3px 10px; font-size:0.72rem; font-weight:600;">'
                    f'Omset {sm["omset_tier"]}</span>'
                    f'<span style="background:#fef3c7; color:#92400e; border-radius:6px; padding:3px 10px; font-size:0.72rem; font-weight:600;">'
                    f'TK {sm["tk_tier"]}</span>'
                    f'<span style="background:#f3e8ff; color:#6b21a8; border-radius:6px; padding:3px 10px; font-size:0.72rem; font-weight:600;">'
                    f'{sm["izin_str"]}</span>'
                    f'<span style="background:#fce7f3; color:#9d174d; border-radius:6px; padding:3px 10px; font-size:0.72rem; font-weight:600;">'
                    f'{sm["pd_str"]}</span>'
                    f'</div>'
                    f'<div style="font-size:0.83rem; color:#374151; line-height:1.85;">'
                    f'Klaster ini mencakup <strong>{p["size"]} UMKM ({pct_fmt}%)</strong> dari total data. '
                    f'Rata-rata modal usaha sebesar <strong>{modal_fmt}</strong>, '
                    f'omset bulanan <strong>{omset_fmt}</strong>, dan '
                    f'tenaga kerja rata-rata <strong>{tk_fmt}</strong>, '
                    f'menempatkan klaster ini dalam kategori '
                    f'modal <em>{modal_lower}</em>, omset <em>{omset_lower}</em>, dan TK <em>{tk_lower}</em>. '
                    f'Dari sisi legalitas, mayoritas UMKM memiliki <strong>izin {izin_label}</strong>, '
                    f'sedangkan adopsi teknologi digital menunjukkan pola <strong>{pd_label}</strong>. '
                    f'Secara keseluruhan, klaster ini menggambarkan segmen UMKM dengan profil '
                    f'<strong>{skala_label}</strong>.'
                    f'</div></div>'
                )
                st.markdown(html_interp, unsafe_allow_html=True)

            # ── Rekomendasi Kebijakan ─────────────────────────────
            st.markdown("""
            <div class="section-header" style="margin-top:1.5rem;">
                <span class="section-num" style="background:linear-gradient(135deg,#059669,#0891b2);">C</span>
                <h3 class="section-title">Rekomendasi Kebijakan per Klaster — FCM Type-1</h3>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("""
            <div class="info-card green-accent" style="margin-bottom:1rem;">
                <div style="font-size:0.82rem; color:#374151; line-height:1.8;">
                    Rekomendasi berikut disusun berdasarkan <strong>profil dominan tiap klaster</strong>
                    dan ditujukan kepada <em>Dinas Koperasi dan UMKM Kabupaten Sidoarjo</em>
                    sebagai acuan pengambilan kebijakan yang terdiferensiasi dan berbasis data.
                </div>
            </div>
            """, unsafe_allow_html=True)

            for i in range(c_opt):
                p   = profiles_t1[i]
                sm  = sem_t1[i]
                c_h = T1_COLORS[i % len(T1_COLORS)]
                r_c, g_c, b_c = _hex_to_rgb(c_h)
                recs = _get_policy(sm["modal_tier"], sm["omset_tier"], sm["tk_tier"],
                                   sm["izin_dom"], sm["pd_dom"])

                with st.expander(
                    f"🏛️  Klaster {i+1}  ·  {p['size']} UMKM ({p['pct']:.1f}%)  "
                    f"·  Modal {sm['modal_tier']} · Omset {sm['omset_tier']} · {sm['pd_str']}",
                    expanded=(i == 0)
                ):
                    st.markdown(f"""
                    <div style="font-family:'JetBrains Mono',monospace; font-size:0.62rem; color:{c_h};
                                text-transform:uppercase; letter-spacing:0.1em; margin-bottom:0.8rem; font-weight:700;">
                        📌 {len(recs)} Rekomendasi Kebijakan untuk Klaster {i+1}
                    </div>
                    """, unsafe_allow_html=True)

                    for idx, (icon, judul, isi) in enumerate(recs):
                        st.markdown(f"""
                        <div style="background:#f8fafc; border:1px solid #e2e8f0; border-left:4px solid {c_h};
                                    border-radius:10px; padding:0.9rem 1.2rem; margin:0.5rem 0;">
                            <div style="font-size:0.88rem; font-weight:700; color:#1e293b; margin-bottom:0.4rem;">
                                {icon} {judul}
                            </div>
                            <div style="font-size:0.81rem; color:#475569; line-height:1.8;">
                                {isi}
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

        # ══════════════════════════════════════
        # SUB-TAB TYPE-2
        # ══════════════════════════════════════
        with prof_tab2:

            # ── Heatmap ──────────────────────────────────────────
            st.markdown("""
            <div class="section-header" style="margin-top:1rem;">
                <span class="section-num" style="background:linear-gradient(135deg,#ea580c,#d97706);">A</span>
                <h3 class="section-title">Heatmap Profil Klaster — FCM Type-2</h3>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("""
            <div class="info-card orange-accent" style="margin-bottom:0.8rem;">
                <div style="font-size:0.8rem; color:#7c2d12; line-height:1.7;">
                    ℹ️ Label klaster diturunkan dari <strong>U_bar</strong> (rata-rata U_lower dan U_upper).
                    Kolom tambahan <em>μ̄ (U_bar)</em>, <em>μ_low</em>, dan <em>μ_up</em>
                    mencerminkan ketidakpastian keanggotaan khas Fuzzy Type-2.
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<span class='tag tag-t2'>HEATMAP</span> Rata-rata tiap fitur per klaster (nilai dinormalisasi, angka = nilai asli)", unsafe_allow_html=True)
            st.plotly_chart(
                profile_heatmap(profiles_t2, k_opt_t2, col_modal, col_omset, col_tk,
                                "Heatmap Profil Klaster — FCM Type-2", colorscale="Oranges"),
                use_container_width=True
            )

            # Tambahkan baris μ̄ ke heatmap (info interval)
            st.markdown("<span class='tag tag-t2'>INTERVAL μ</span> Rata-rata keanggotaan fuzzy Type-2 per klaster", unsafe_allow_html=True)
            mu_rows = []
            for i in range(k_opt_t2):
                mu_rows.append({
                    "Klaster":       f"Klaster {i+1}",
                    "N UMKM":        profiles_t2[i]["size"],
                    "μ̄ (U_bar)":    round(float(U_bar[i].mean()), 4),
                    "μ_low":         round(float(U_low[i].mean()), 4),
                    "μ_up":          round(float(U_up[i].mean()), 4),
                    "Lebar Interval": round(float((U_up[i] - U_low[i]).mean()), 4),
                    "Ketidakpastian": "Rendah ✅" if (U_up[i]-U_low[i]).mean() < 0.05
                                      else ("Menengah ⚠️" if (U_up[i]-U_low[i]).mean() < 0.15
                                            else "Tinggi 🔴"),
                })
            st.dataframe(pd.DataFrame(mu_rows), use_container_width=True, hide_index=True)

            # ── Interpretasi ─────────────────────────────────────
            st.markdown("""
            <div class="section-header" style="margin-top:1.5rem;">
                <span class="section-num" style="background:linear-gradient(135deg,#ea580c,#d97706);">B</span>
                <h3 class="section-title">Interpretasi Tiap Klaster</h3>
            </div>
            """, unsafe_allow_html=True)

            T2_COLORS = ["#ea580c","#7c3aed","#2563eb","#059669","#db2777",
                         "#0891b2","#d97706","#dc2626","#65a30d","#0e7490"]

            for i in range(k_opt_t2):
                p   = profiles_t2[i]
                sm  = sem_t2[i]
                c_h = T2_COLORS[i % len(T2_COLORS)]
                r_c, g_c, b_c = _hex_to_rgb(c_h)
                modal_mean  = p["num_stats"].loc[col_modal, "Rata-rata"]
                omset_mean  = p["num_stats"].loc[col_omset, "Rata-rata"]
                tk_mean     = p["num_stats"].loc[col_tk,    "Rata-rata"]
                izin_dom    = sm["izin_dom"]
                pd_dom      = sm["pd_dom"]
                lebar_mu    = float((U_up[i] - U_low[i]).mean())
                izin_label  = _cat_label(izin_dom, "izin").lower()
                pd_label    = _cat_label(pd_dom, "pd").lower()
                pct_fmt     = f"{p['pct']:.1f}"
                modal_fmt   = f"Rp {modal_mean:,.0f}"
                omset_fmt   = f"Rp {omset_mean:,.0f}"
                tk_fmt      = f"{tk_mean:.1f} orang"
                lebar_fmt   = f"{lebar_mu:.4f}"
                cert_short  = "Rendah" if lebar_mu < 0.05 else ("Menengah" if lebar_mu < 0.15 else "Tinggi")
                cert_full   = ("rendah — keanggotaan tegas" if lebar_mu < 0.05
                               else "menengah" if lebar_mu < 0.15
                               else "tinggi — banyak ambiguitas keanggotaan")
                if lebar_mu < 0.05:
                    arti_mu = "batas antar klaster cukup jelas untuk segmen ini, sehingga intervensi kebijakan dapat lebih tepat sasaran."
                elif lebar_mu < 0.15:
                    arti_mu = "sebagian UMKM di klaster ini memiliki karakteristik yang berada di perbatasan klaster lain, sehingga pendekatan kebijakan perlu lebih fleksibel."
                else:
                    arti_mu = "banyak UMKM di klaster ini memiliki profil yang tumpang tindih dengan klaster lain — intervensi kebijakan perlu lebih hati-hati dan berbasis survei lanjutan."

                html_t2 = (
                    f'<div style="background:rgba({r_c},{g_c},{b_c},0.06); border-left:5px solid {c_h};'
                    f' border-radius:12px; padding:1.1rem 1.4rem; margin:0.7rem 0;">'
                    f'<div style="display:flex; flex-wrap:wrap; gap:0.45rem; align-items:center; margin-bottom:0.75rem;">'
                    f'<span style="background:{c_h}; color:white; border-radius:6px; padding:3px 13px;'
                    f' font-size:0.75rem; font-weight:700; font-family:JetBrains Mono,monospace;">Klaster {i+1}</span>'
                    f'<span style="background:#f1f5f9; color:#334155; border-radius:6px; padding:3px 10px; font-size:0.72rem; font-weight:600;">'
                    f'{p["size"]} UMKM &nbsp;&middot;&nbsp; {pct_fmt}%</span>'
                    f'<span style="background:#dbeafe; color:#1d4ed8; border-radius:6px; padding:3px 10px; font-size:0.72rem; font-weight:600;">'
                    f'Modal {sm["modal_tier"]}</span>'
                    f'<span style="background:#dcfce7; color:#166534; border-radius:6px; padding:3px 10px; font-size:0.72rem; font-weight:600;">'
                    f'Omset {sm["omset_tier"]}</span>'
                    f'<span style="background:#fef3c7; color:#92400e; border-radius:6px; padding:3px 10px; font-size:0.72rem; font-weight:600;">'
                    f'TK {sm["tk_tier"]}</span>'
                    f'<span style="background:#f3e8ff; color:#6b21a8; border-radius:6px; padding:3px 10px; font-size:0.72rem; font-weight:600;">'
                    f'{sm["izin_str"]}</span>'
                    f'<span style="background:#fce7f3; color:#9d174d; border-radius:6px; padding:3px 10px; font-size:0.72rem; font-weight:600;">'
                    f'{sm["pd_str"]}</span>'
                    f'<span style="background:#fef9c3; color:#854d0e; border-radius:6px; padding:3px 10px; font-size:0.72rem; font-weight:600;">'
                    f'Ketidakpastian &#956;: {cert_short}</span>'
                    f'</div>'
                    f'<div style="font-size:0.83rem; color:#374151; line-height:1.85;">'
                    f'Klaster ini mencakup <strong>{p["size"]} UMKM ({pct_fmt}%)</strong> dari total data. '
                    f'Rata-rata modal usaha <strong>{modal_fmt}</strong>, '
                    f'omset bulanan <strong>{omset_fmt}</strong>, '
                    f'dan tenaga kerja rata-rata <strong>{tk_fmt}</strong>. '
                    f'Profil legalitas didominasi <strong>izin {izin_label}</strong>, '
                    f'dengan adopsi digital berpola <strong>{pd_label}</strong>. '
                    f'Dari perspektif Fuzzy Type-2, lebar interval keanggotaan rata-rata '
                    f'sebesar <strong>{lebar_fmt}</strong> menunjukkan tingkat ketidakpastian '
                    f'yang <strong>{cert_full}</strong> &mdash; artinya {arti_mu}'
                    f'</div></div>'
                )
                st.markdown(html_t2, unsafe_allow_html=True)

            # ── Rekomendasi Kebijakan ─────────────────────────────
            st.markdown("""
            <div class="section-header" style="margin-top:1.5rem;">
                <span class="section-num" style="background:linear-gradient(135deg,#059669,#0891b2);">C</span>
                <h3 class="section-title">Rekomendasi Kebijakan per Klaster — FCM Type-2</h3>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("""
            <div class="info-card green-accent" style="margin-bottom:1rem;">
                <div style="font-size:0.82rem; color:#374151; line-height:1.8;">
                    Rekomendasi berikut disusun berdasarkan <strong>profil dominan tiap klaster FCM Type-2</strong>.
                    Karena Type-2 memperhitungkan ketidakpastian keanggotaan, implementasi kebijakan
                    sebaiknya disertai <em>survei konfirmasi lapangan</em> terutama untuk klaster dengan
                    lebar interval μ yang tinggi.
                </div>
            </div>
            """, unsafe_allow_html=True)

            for i in range(k_opt_t2):
                p    = profiles_t2[i]
                sm   = sem_t2[i]
                c_h  = T2_COLORS[i % len(T2_COLORS)]
                r_c, g_c, b_c = _hex_to_rgb(c_h)
                lebar_mu = float((U_up[i] - U_low[i]).mean())
                recs = _get_policy(sm["modal_tier"], sm["omset_tier"], sm["tk_tier"],
                                   sm["izin_dom"], sm["pd_dom"])

                cert_warn = ""
                if lebar_mu >= 0.15:
                    cert_warn = f"""
                    <div style="background:#fef9c3; border:1px solid #fde047; border-radius:8px;
                                padding:0.6rem 1rem; margin-bottom:0.8rem; font-size:0.78rem; color:#854d0e;">
                        ⚠️ <strong>Catatan:</strong> Lebar interval μ klaster ini = <strong>{lebar_mu:.4f}</strong>
                        (tinggi). Rekomendasi perlu divalidasi dengan survei lapangan sebelum implementasi.
                    </div>"""
                elif lebar_mu >= 0.05:
                    cert_warn = f"""
                    <div style="background:#fff7ed; border:1px solid #fed7aa; border-radius:8px;
                                padding:0.6rem 1rem; margin-bottom:0.8rem; font-size:0.78rem; color:#92400e;">
                        ℹ️ Lebar interval μ = <strong>{lebar_mu:.4f}</strong> (menengah).
                        Rekomendasi cukup andal namun perlu penyesuaian di lapangan.
                    </div>"""

                with st.expander(
                    f"🏛️  Klaster {i+1}  ·  {p['size']} UMKM ({p['pct']:.1f}%)  "
                    f"·  Modal {sm['modal_tier']} · Omset {sm['omset_tier']} · {sm['pd_str']}  "
                    f"·  μ interval = {lebar_mu:.3f}",
                    expanded=(i == 0)
                ):
                    if cert_warn:
                        st.markdown(cert_warn, unsafe_allow_html=True)

                    st.markdown(f"""
                    <div style="font-family:'JetBrains Mono',monospace; font-size:0.62rem; color:{c_h};
                                text-transform:uppercase; letter-spacing:0.1em; margin-bottom:0.8rem; font-weight:700;">
                        📌 {len(recs)} Rekomendasi Kebijakan untuk Klaster {i+1}
                    </div>
                    """, unsafe_allow_html=True)

                    for idx, (icon, judul, isi) in enumerate(recs):
                        st.markdown(f"""
                        <div style="background:#f8fafc; border:1px solid #e2e8f0; border-left:4px solid {c_h};
                                    border-radius:10px; padding:0.9rem 1.2rem; margin:0.5rem 0;">
                            <div style="font-size:0.88rem; font-weight:700; color:#1e293b; margin-bottom:0.4rem;">
                                {icon} {judul}
                            </div>
                            <div style="font-size:0.81rem; color:#475569; line-height:1.8;">
                                {isi}
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

    st.markdown("""
    <div style="text-align:center; padding: 2rem; margin-top:2rem; border-top: 2px solid rgba(99,102,241,0.12);">
        <span style="font-family:'JetBrains Mono',monospace; font-size:0.65rem; color:#94a3b8; letter-spacing:0.1em;">
            FCM TYPE-1 & TYPE-2 • UMKM CLUSTERING DASHBOARD • MPC OPTIMIZATION
        </span>
    </div>
    """, unsafe_allow_html=True)