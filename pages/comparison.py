import streamlit as st
import pandas as pd
import numpy as np
from scipy import stats
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="DM Test · LSTM vs TFT",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
    font-size: 14px;
}

.stApp { background: #ffffff; color: #111111; }

h1, h2, h3 { font-family: 'IBM Plex Sans', sans-serif !important; font-weight: 600; }

.page-header {
    padding: 2.5rem 0 2rem;
    border-bottom: 1px solid #e0e0e0;
    margin-bottom: 2rem;
}
.page-title {
    font-size: 1.5rem;
    font-weight: 600;
    color: #111111;
    letter-spacing: -0.01em;
    margin: 0;
}
.page-sub {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    color: #888888;
    margin-top: 0.3rem;
    letter-spacing: 0.04em;
}

.section-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.65rem;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: #aaaaaa;
    margin: 2rem 0 0.8rem;
    padding-bottom: 0.4rem;
    border-bottom: 1px solid #f0f0f0;
}

.stat-card {
    border: 1px solid #e8e8e8;
    border-radius: 6px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 0.6rem;
    background: #ffffff;
}
.stat-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.62rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #aaaaaa;
    margin-bottom: 0.5rem;
}
.stat-value {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.8rem;
    font-weight: 500;
    color: #111111;
    line-height: 1;
}
.stat-row {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    color: #555555;
    margin-top: 0.8rem;
    line-height: 1.9;
    border-top: 1px solid #f0f0f0;
    padding-top: 0.7rem;
}
.stat-row b { color: #111111; font-weight: 500; }
.stat-highlight { color: #2563eb; }

.verdict {
    border: 1px solid #e8e8e8;
    border-radius: 6px;
    padding: 1.2rem 1.4rem;
    margin: 1rem 0;
    display: flex;
    align-items: flex-start;
    gap: 1rem;
}
.verdict-icon {
    font-size: 1.2rem;
    flex-shrink: 0;
    margin-top: 0.1rem;
}
.verdict-title {
    font-size: 0.9rem;
    font-weight: 600;
    color: #111111;
}
.verdict-detail {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.67rem;
    color: #888888;
    margin-top: 0.3rem;
    line-height: 1.6;
}
.accent-green { border-left: 3px solid #16a34a; }
.accent-blue  { border-left: 3px solid #2563eb; }
.accent-gray  { border-left: 3px solid #cccccc; }

.ticker-name {
    font-size: 1.1rem;
    font-weight: 600;
    color: #111111;
    margin-bottom: 0.15rem;
}
.ticker-meta {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem;
    color: #aaaaaa;
    margin-bottom: 1.5rem;
}

.info {
    background: #f8f8f8;
    border-radius: 6px;
    padding: 0.9rem 1.1rem;
    font-size: 0.82rem;
    color: #555555;
    line-height: 1.6;
    margin: 1rem 0;
}
.info b { color: #111111; }

.feat {
    border: 1px solid #e8e8e8;
    border-radius: 6px;
    padding: 1.4rem;
    background: #ffffff;
}
.feat-title {
    font-size: 0.85rem;
    font-weight: 600;
    color: #111111;
    margin-bottom: 0.35rem;
}
.feat-desc {
    font-size: 0.78rem;
    color: #777777;
    line-height: 1.55;
}

div[data-testid="stSidebar"] {
    background: #fafafa;
    border-right: 1px solid #e8e8e8;
}

.stButton > button {
    background: #111111;
    color: #ffffff;
    border: none;
    border-radius: 5px;
    font-family: 'IBM Plex Sans', sans-serif;
    font-weight: 500;
    font-size: 0.82rem;
    width: 100%;
    padding: 0.6rem 1rem;
}
.stButton > button:hover { background: #333333; }

.stTabs [data-baseweb="tab-list"] {
    background: #f4f4f4;
    border-radius: 6px;
    padding: 3px;
    gap: 2px;
}
.stTabs [data-baseweb="tab"] {
    font-family: 'IBM Plex Sans', sans-serif !important;
    font-size: 0.78rem;
    font-weight: 500;
    color: #888888;
}
.stTabs [aria-selected="true"] {
    background: #ffffff !important;
    color: #111111 !important;
    border-radius: 4px;
}

.footer {
    text-align: center;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.62rem;
    color: #cccccc;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 1.5rem 0 0.5rem;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# CORE FUNCTIONS
# ─────────────────────────────────────────────

def dm_test(actual, pred1, pred2, criterion="MSE", h=7):
    actual = np.array(actual, dtype=float)
    pred1  = np.array(pred1,  dtype=float)
    pred2  = np.array(pred2,  dtype=float)
    e1 = actual - pred1
    e2 = actual - pred2
    if criterion == "MAE":
        L1, L2 = np.abs(e1), np.abs(e2)
    elif criterion == "MSE":
        L1, L2 = e1**2, e2**2
    elif criterion == "MAPE":
        L1 = np.abs(e1 / actual) * 100
        L2 = np.abs(e2 / actual) * 100
    else:
        L1, L2 = e1**2, e2**2
    d = L1 - L2
    n = len(d)
    d_bar = np.mean(d)
    gamma_0 = np.var(d, ddof=1)
    gamma_sum = 0
    for k in range(1, h):
        if k < n:
            gamma_k = np.mean((d[k:] - d_bar) * (d[:-k] - d_bar))
            gamma_sum += 2 * (1 - k/h) * gamma_k
    long_run_var = (gamma_0 + gamma_sum) / n
    if long_run_var <= 0:
        long_run_var = gamma_0 / n
    dm_stat = d_bar / np.sqrt(max(long_run_var, 1e-12))
    p_value = 2 * (1 - stats.norm.cdf(abs(dm_stat)))
    return dm_stat, p_value, d_bar, d

def compute_metrics(actual, pred):
    actual = np.array(actual, dtype=float)
    pred   = np.array(pred,   dtype=float)
    e = actual - pred
    return {
        "MAE":  np.mean(np.abs(e)),
        "RMSE": np.sqrt(np.mean(e**2)),
        "MAPE": np.mean(np.abs(e / actual)) * 100
    }

def get_last7(df, col_ticker, col_date):
    df = df.copy()
    df[col_date] = pd.to_datetime(df[col_date], errors="coerce")
    df = df.sort_values([col_ticker, col_date])
    return df.groupby(col_ticker).tail(7).reset_index(drop=True)

def verdict_html(dm_stat, p_val, d_bar, alpha, crit):
    sig = p_val < alpha
    if not sig:
        cls, icon, title = "accent-gray", "—", "Tidak ada perbedaan signifikan"
        desc = "Kedua model setara secara statistik"
    elif d_bar > 0:
        cls, icon, title = "accent-green", "↑", "TFT lebih akurat"
        desc = "TFT unggul signifikan berdasarkan " + crit
    else:
        cls, icon, title = "accent-blue", "↑", "LSTM lebih akurat"
        desc = "LSTM unggul signifikan berdasarkan " + crit
    return f"""
    <div class="verdict {cls}">
        <div class="verdict-icon">{icon}</div>
        <div>
            <div class="verdict-title">{title}</div>
            <div class="verdict-detail">
                {desc}<br>
                DM = {dm_stat:.4f} &nbsp;·&nbsp; p-value = {p_val:.4f} &nbsp;·&nbsp; α = {alpha} &nbsp;·&nbsp; d̄ = {d_bar:.6f}
            </div>
        </div>
    </div>"""

PLOT_LAYOUT = dict(
    paper_bgcolor="#ffffff",
    plot_bgcolor="#ffffff",
    font=dict(family="IBM Plex Mono", color="#888888", size=10),
    legend=dict(bgcolor="#ffffff", bordercolor="#e8e8e8", borderwidth=1,
                font=dict(size=10)),
    margin=dict(l=0, r=0, t=40, b=0),
)

def axis_style(title=""):
    return dict(gridcolor="#f0f0f0", linecolor="#e8e8e8",
                tickfont=dict(size=10), title=title,
                title_font=dict(size=10))

def render_dm_block(actual, pred_lstm, pred_tft, criteria_selected, alpha):
    dm_results = {}
    for crit in criteria_selected:
        dm_s, p_v, d_b, d_ser = dm_test(actual, pred_lstm, pred_tft,
                                          criterion=crit, h=min(7, len(actual)))
        dm_results[crit] = dict(dm_stat=dm_s, p_val=p_v, d_bar=d_b, d_series=d_ser)

    cols = st.columns(len(criteria_selected))
    for i, crit in enumerate(criteria_selected):
        r = dm_results[crit]
        sig = r["p_val"] < alpha
        sig_text = "Signifikan" if sig else "Tidak signifikan"
        winner = ("TFT lebih baik" if r["d_bar"] > 0 else "LSTM lebih baik") if sig else "Setara"
        with cols[i]:
            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-label">{crit}</div>
                <div class="stat-value">{r['dm_stat']:+.4f}</div>
                <div class="stat-row">
                    p-value &nbsp; <b>{r['p_val']:.4f}</b><br>
                    d̄ &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; <b>{r['d_bar']:.6f}</b><br>
                    {sig_text}<br>
                    <span class="stat-highlight">{winner}</span>
                </div>
            </div>""", unsafe_allow_html=True)

    r0 = dm_results[criteria_selected[0]]
    st.markdown(verdict_html(r0["dm_stat"], r0["p_val"], r0["d_bar"], alpha, criteria_selected[0]),
                unsafe_allow_html=True)

    m1 = compute_metrics(actual, pred_lstm)
    m2 = compute_metrics(actual, pred_tft)
    mdf = pd.DataFrame({
        "Metrik":        ["MAE", "RMSE", "MAPE (%)"],
        "LSTM":          [f"{m1['MAE']:.4f}", f"{m1['RMSE']:.4f}", f"{m1['MAPE']:.4f}"],
        "TFT":           [f"{m2['MAE']:.4f}", f"{m2['RMSE']:.4f}", f"{m2['MAPE']:.4f}"],
        "Selisih (L−T)": [f"{m1['MAE']-m2['MAE']:.4f}", f"{m1['RMSE']-m2['RMSE']:.4f}",
                          f"{m1['MAPE']-m2['MAPE']:.4f}"],
        "Lebih Baik":    [
            "TFT"  if m1["MAE"]  > m2["MAE"]  else "LSTM",
            "TFT"  if m1["RMSE"] > m2["RMSE"] else "LSTM",
            "TFT"  if m1["MAPE"] > m2["MAPE"] else "LSTM",
        ]
    })
    st.dataframe(mdf, use_container_width=True, hide_index=True)
    return dm_results

def render_plots(df_plot, dm_results, criteria_selected, key_suffix=""):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df_plot["date"], y=df_plot["actual"],
        name="Actual", line=dict(color="#111111", width=2)))
    fig.add_trace(go.Scatter(x=df_plot["date"], y=df_plot["pred_lstm"],
        name="LSTM", line=dict(color="#2563eb", width=1.5, dash="dot")))
    fig.add_trace(go.Scatter(x=df_plot["date"], y=df_plot["pred_tft"],
        name="TFT", line=dict(color="#16a34a", width=1.5, dash="dash")))
    fig.update_layout(**PLOT_LAYOUT, height=300,
        title=dict(text="Actual vs Predicted", font=dict(size=11, color="#111111")))
    fig.update_xaxes(**axis_style())
    fig.update_yaxes(**axis_style())
    st.plotly_chart(fig, use_container_width=True, key=f"avp_{key_suffix}")

    crit_sel = st.selectbox("Kriteria loss differential", criteria_selected, key=f"dsel_{key_suffix}")
    d_vals = dm_results[crit_sel]["d_series"]
    colors_d = ["#2563eb" if v < 0 else "#16a34a" for v in d_vals]

    fig2 = go.Figure()
    fig2.add_hline(y=0, line_color="#cccccc", line_width=1)
    fig2.add_trace(go.Bar(x=list(range(1, len(d_vals)+1)), y=d_vals,
        marker_color=colors_d, marker_line_width=0, opacity=0.75, name="d_t"))
    fig2.add_trace(go.Scatter(
        x=list(range(1, len(d_vals)+1)), y=[np.mean(d_vals)]*len(d_vals),
        line=dict(color="#111111", width=1.5, dash="dot"),
        name=f"d̄ = {np.mean(d_vals):.5f}"))
    fig2.update_layout(**PLOT_LAYOUT, height=260,
        title=dict(text=f"Loss Differential · {crit_sel}", font=dict(size=11, color="#111111")),
        xaxis=dict(**axis_style("Hari ke-")),
        yaxis=dict(**axis_style("L(LSTM) − L(TFT)")))
    st.plotly_chart(fig2, use_container_width=True, key=f"ld_{key_suffix}")


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding:1.5rem 0 1rem">
        <div style="font-size:0.95rem;font-weight:600;color:#111111">DM Test</div>
        <div style="font-family:'IBM Plex Mono',monospace;font-size:0.62rem;color:#aaaaaa;margin-top:0.2rem">LSTM vs TFT</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-label">Upload Data</div>', unsafe_allow_html=True)
    file_lstm = st.file_uploader("File Prediksi LSTM", type=["csv"], key="lstm")
    file_tft  = st.file_uploader("File Prediksi TFT",  type=["csv"], key="tft")

    st.markdown('<div class="section-label">Nama Kolom</div>', unsafe_allow_html=True)
    col_actual = st.text_input("Kolom actual",    value="actual")
    col_pred   = st.text_input("Kolom predicted", value="predicted")
    col_ticker = st.text_input("Kolom ticker",    value="ticker")
    col_date   = st.text_input("Kolom tanggal",   value="date")

    st.markdown('<div class="section-label">Parameter DM Test</div>', unsafe_allow_html=True)
    criteria_selected = st.multiselect("Kriteria", ["MAE","MSE","MAPE"], default=["MAE","MSE","MAPE"])
    alpha = st.selectbox("Significance level (α)", [0.05, 0.01, 0.10], index=0)

    st.markdown("<br>", unsafe_allow_html=True)
    run_btn = st.button("Jalankan DM Test")

    st.markdown("""
    <div class="info" style="margin-top:1rem">
        Mengambil <b>7 baris terakhir</b> per ticker otomatis berdasarkan kolom tanggal.
        Kolom <b>ticker</b> &amp; <b>date</b> harus identik di kedua file.
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="page-header">
    <div class="page-title">Diebold–Mariano Test</div>
    <div class="page-sub">LSTM vs TFT &nbsp;·&nbsp; 7 data terakhir per ticker</div>
</div>
""", unsafe_allow_html=True)

if not run_btn or file_lstm is None or file_tft is None:
    st.markdown("""
    <div class="info">
        Upload file CSV prediksi LSTM &amp; TFT di sidebar, lalu klik <b>Jalankan DM Test</b>.
    </div>
    """, unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""<div class="feat">
            <div class="feat-title">7 Data Terakhir</div>
            <div class="feat-desc">Diambil otomatis per ticker berdasarkan kolom tanggal.</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""<div class="feat">
            <div class="feat-title">Tab Per Ticker</div>
            <div class="feat-desc">DM test, metrik, dan visualisasi untuk setiap saham.</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown("""<div class="feat">
            <div class="feat-title">Tab Overall</div>
            <div class="feat-desc">Gabungan semua ticker dengan heatmap ringkasan.</div>
        </div>""", unsafe_allow_html=True)
    st.stop()

if not criteria_selected:
    st.warning("Pilih minimal 1 kriteria DM Test.")
    st.stop()

# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
try:
    df_lstm_raw = pd.read_csv(file_lstm)
    df_tft_raw  = pd.read_csv(file_tft)
except Exception as e:
    st.error(f"Gagal membaca file: {e}")
    st.stop()

for col in [col_actual, col_pred, col_ticker, col_date]:
    if col not in df_lstm_raw.columns:
        st.error(f"Kolom '{col}' tidak ada di file LSTM.")
        st.stop()
    if col not in df_tft_raw.columns:
        st.error(f"Kolom '{col}' tidak ada di file TFT.")
        st.stop()

df_lstm_7 = get_last7(df_lstm_raw, col_ticker, col_date)
df_tft_7  = get_last7(df_tft_raw,  col_ticker, col_date)

df_lstm_7 = df_lstm_7.rename(columns={col_actual:"actual", col_pred:"pred_lstm",
                                        col_ticker:"ticker", col_date:"date"})
df_tft_7  = df_tft_7.rename(columns={col_actual:"actual", col_pred:"pred_tft",
                                       col_ticker:"ticker", col_date:"date"})

df = pd.merge(
    df_lstm_7[["ticker","date","actual","pred_lstm"]],
    df_tft_7[["ticker","date","pred_tft"]],
    on=["ticker","date"], how="inner"
)

if df.empty:
    st.error("Merge gagal — pastikan kolom ticker & date identik di kedua file.")
    st.stop()

tickers = sorted(df["ticker"].unique().tolist())

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tabs = st.tabs(tickers + ["Overall"])

for i, ticker in enumerate(tickers):
    with tabs[i]:
        df_t = df[df["ticker"] == ticker].sort_values("date").reset_index(drop=True)
        st.markdown(f'<div class="ticker-name">{ticker}</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="ticker-meta">{len(df_t)} data &nbsp;·&nbsp; '
            f'{df_t["date"].min().date()} – {df_t["date"].max().date()}</div>',
            unsafe_allow_html=True)

        if len(df_t) < 2:
            st.warning("Data tidak cukup untuk DM Test (min 2 baris).")
            continue

        st.markdown('<div class="section-label">DM Test</div>', unsafe_allow_html=True)
        dm_res = render_dm_block(
            df_t["actual"].values, df_t["pred_lstm"].values, df_t["pred_tft"].values,
            criteria_selected, alpha)

        st.markdown('<div class="section-label">Visualisasi</div>', unsafe_allow_html=True)
        render_plots(df_t, dm_res, criteria_selected, key_suffix=f"t_{ticker}")

with tabs[-1]:
    st.markdown('<div class="ticker-name">Overall</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="ticker-meta">{len(df)} data &nbsp;·&nbsp; '
        f'{len(tickers)} ticker &nbsp;·&nbsp; {", ".join(tickers)}</div>',
        unsafe_allow_html=True)

    df_all = df.sort_values(["ticker","date"]).reset_index(drop=True)

    st.markdown('<div class="section-label">DM Test — Semua Ticker</div>', unsafe_allow_html=True)
    dm_res_all = render_dm_block(
        df_all["actual"].values, df_all["pred_lstm"].values, df_all["pred_tft"].values,
        criteria_selected, alpha)

    st.markdown('<div class="section-label">Ringkasan per Ticker</div>', unsafe_allow_html=True)
    summary_rows = []
    for ticker in tickers:
        df_t = df[df["ticker"] == ticker]
        a, p1, p2 = df_t["actual"].values, df_t["pred_lstm"].values, df_t["pred_tft"].values
        m1 = compute_metrics(a, p1)
        m2 = compute_metrics(a, p2)
        row = {"Ticker": ticker, "n": len(df_t)}
        for crit in criteria_selected:
            dm_s, p_v, d_b, _ = dm_test(a, p1, p2, criterion=crit, h=min(7, len(a)))
            row[f"DM·{crit}"]     = round(dm_s, 4)
            row[f"p·{crit}"]      = round(p_v,  4)
            row[f"Sig·{crit}"]    = "Ya" if p_v < alpha else "—"
            row[f"Winner·{crit}"] = ("TFT" if d_b > 0 else "LSTM") if p_v < alpha else "Setara"
        row["MAE LSTM"]  = round(m1["MAE"],  4)
        row["MAE TFT"]   = round(m2["MAE"],  4)
        row["RMSE LSTM"] = round(m1["RMSE"], 4)
        row["RMSE TFT"]  = round(m2["RMSE"], 4)
        row["MAPE LSTM"] = round(m1["MAPE"], 4)
        row["MAPE TFT"]  = round(m2["MAPE"], 4)
        summary_rows.append(row)

    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    st.markdown('<div class="section-label">Heatmap DM Statistic</div>', unsafe_allow_html=True)
    dm_matrix = np.array([[r.get(f"DM·{c}", 0) for c in criteria_selected] for r in summary_rows])
    fig_hm = go.Figure(go.Heatmap(
        z=dm_matrix, x=criteria_selected, y=tickers,
        colorscale=[[0,"#2563eb"],[0.5,"#f8f8f8"],[1,"#16a34a"]],
        zmid=0,
        text=np.round(dm_matrix, 3), texttemplate="%{text}",
        textfont=dict(family="IBM Plex Mono", size=11, color="#111111"),
        colorbar=dict(
            title=dict(text="DM", font=dict(size=10, family="IBM Plex Mono")),
            tickfont=dict(family="IBM Plex Mono", size=9),
            bgcolor="#ffffff", bordercolor="#e8e8e8", borderwidth=1)
    ))
    fig_hm.update_layout(
        **PLOT_LAYOUT, height=260,
        title=dict(text="Biru = LSTM lebih baik  ·  Hijau = TFT lebih baik",
                   font=dict(size=10, color="#888888")),
        xaxis=dict(**axis_style("Kriteria")),
        yaxis=dict(**axis_style("Ticker")))
    st.plotly_chart(fig_hm, use_container_width=True, key="heatmap")

    st.markdown('<div class="section-label">Plot Semua Ticker</div>', unsafe_allow_html=True)
    fig_ov = make_subplots(rows=1, cols=len(tickers), subplot_titles=tickers)
    for j, ticker in enumerate(tickers):
        df_t = df[df["ticker"] == ticker].sort_values("date")
        show = j == 0
        fig_ov.add_trace(go.Scatter(x=df_t["date"], y=df_t["actual"],
            name="Actual", showlegend=show, line=dict(color="#111111", width=2)), row=1, col=j+1)
        fig_ov.add_trace(go.Scatter(x=df_t["date"], y=df_t["pred_lstm"],
            name="LSTM", showlegend=show, line=dict(color="#2563eb", width=1.5, dash="dot")), row=1, col=j+1)
        fig_ov.add_trace(go.Scatter(x=df_t["date"], y=df_t["pred_tft"],
            name="TFT", showlegend=show, line=dict(color="#16a34a", width=1.5, dash="dash")), row=1, col=j+1)
    fig_ov.update_layout(**PLOT_LAYOUT, height=320)
    for ax in fig_ov.layout:
        if ax.startswith("xaxis") or ax.startswith("yaxis"):
            fig_ov.layout[ax].update(gridcolor="#f0f0f0", linecolor="#e8e8e8")
    st.plotly_chart(fig_ov, use_container_width=True, key="plot_overall")

st.markdown("""
<div class="footer">
    Diebold–Mariano Test &nbsp;·&nbsp; Newey-West Long-Run Variance &nbsp;·&nbsp; 7 data terakhir per ticker
</div>
""", unsafe_allow_html=True)