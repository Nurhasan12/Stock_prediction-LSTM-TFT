import streamlit as st
import pandas as pd
import numpy as np
from scipy import stats
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="DM Test · LSTM vs TFT",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #0a0e1a; color: #e2e8f0; }
h1, h2, h3 { font-family: 'Space Mono', monospace !important; }

.main-title {
    font-family: 'Space Mono', monospace;
    font-size: 2rem; font-weight: 700;
    background: linear-gradient(135deg, #38bdf8, #818cf8, #f472b6);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text; margin-bottom: 0.2rem;
}
.subtitle {
    color: #64748b; font-size: 0.9rem;
    font-family: 'Space Mono', monospace; margin-bottom: 1.5rem;
}
.section-header {
    font-family: 'Space Mono', monospace; font-size: 0.72rem;
    text-transform: uppercase; letter-spacing: 0.15em; color: #38bdf8;
    border-bottom: 1px solid #1e293b; padding-bottom: 0.4rem; margin-bottom: 1.2rem;
}
.metric-card {
    background: #111827; border: 1px solid #1e293b;
    border-radius: 12px; padding: 1.2rem 1.4rem; margin-bottom: 0.8rem;
}
.metric-label {
    font-family: 'Space Mono', monospace; font-size: 0.68rem;
    color: #64748b; text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 0.3rem;
}
.metric-value {
    font-family: 'Space Mono', monospace; font-size: 1.7rem; font-weight: 700; color: #f1f5f9;
}
.metric-sub { font-size: 0.78rem; color: #475569; margin-top: 0.2rem; }

.verdict-win  { background: linear-gradient(135deg,#052e16,#14532d); border:1px solid #16a34a; border-radius:12px; padding:1.4rem; text-align:center; margin:1rem 0; }
.verdict-lose { background: linear-gradient(135deg,#1c0b0b,#450a0a); border:1px solid #dc2626; border-radius:12px; padding:1.4rem; text-align:center; margin:1rem 0; }
.verdict-tie  { background: linear-gradient(135deg,#0c1a2e,#1e3a5f); border:1px solid #3b82f6; border-radius:12px; padding:1.4rem; text-align:center; margin:1rem 0; }
.verdict-text { font-family:'Space Mono',monospace; font-size:1rem; font-weight:700; }

.info-box { background:#0f172a; border-left:3px solid #38bdf8; border-radius:0 8px 8px 0; padding:1rem 1.2rem; margin:1rem 0; font-size:0.85rem; color:#94a3b8; }
.ticker-header { font-family:'Space Mono',monospace; font-size:1.1rem; font-weight:700; color:#38bdf8; margin-bottom:0.2rem; }

.stButton > button {
    background: linear-gradient(135deg,#38bdf8,#818cf8); color:#0a0e1a;
    border:none; border-radius:8px; font-family:'Space Mono',monospace;
    font-weight:700; font-size:0.85rem; width:100%;
}
div[data-testid="stSidebar"] { background:#080c18; border-right:1px solid #1e293b; }
.stTabs [data-baseweb="tab-list"] { background:#111827; border-radius:8px; padding:4px; gap:4px; }
.stTabs [data-baseweb="tab"] { font-family:'Space Mono',monospace !important; font-size:0.78rem; color:#64748b; }
.stTabs [aria-selected="true"] { background:#1e293b !important; color:#38bdf8 !important; border-radius:6px; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# FUNCTIONS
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
            gamma_k    = np.mean((d[k:] - d_bar) * (d[:-k] - d_bar))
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
        cls, emoji = "verdict-tie", "🤝"
        msg = f"Tidak ada perbedaan signifikan · {crit}"
    elif d_bar > 0:
        cls, emoji = "verdict-win", "🏆"
        msg = f"TFT lebih akurat secara statistik · {crit}"
    else:
        cls, emoji = "verdict-lose", "🏆"
        msg = f"LSTM lebih akurat secara statistik · {crit}"
    return f"""
    <div class="{cls}">
        <div style="font-size:1.8rem">{emoji}</div>
        <div class="verdict-text" style="margin-top:0.4rem">{msg}</div>
        <div style="color:#64748b;font-size:0.75rem;font-family:'Space Mono',monospace;margin-top:0.3rem">
            DM = {dm_stat:.4f} &nbsp;·&nbsp; p = {p_val:.4f} &nbsp;·&nbsp; α = {alpha} &nbsp;·&nbsp; d̄ = {d_bar:.6f}
        </div>
    </div>"""

def render_dm_block(actual, pred_lstm, pred_tft, criteria_selected, alpha, key_prefix=""):
    dm_results = {}
    for crit in criteria_selected:
        dm_s, p_v, d_b, d_ser = dm_test(actual, pred_lstm, pred_tft,
                                          criterion=crit, h=min(7, len(actual)))
        dm_results[crit] = dict(dm_stat=dm_s, p_val=p_v, d_bar=d_b, d_series=d_ser)

    # Stat cards
    cols = st.columns(len(criteria_selected))
    for i, crit in enumerate(criteria_selected):
        r = dm_results[crit]
        color = "#f472b6" if r["dm_stat"] > 0 else "#34d399"
        sig_label = "✅ Signifikan" if r["p_val"] < alpha else "⬜ Tidak Signifikan"
        better = ("🟢 TFT lebih baik" if r["d_bar"] > 0 else "🔵 LSTM lebih baik") \
                 if r["p_val"] < alpha else "🤝 Setara"
        with cols[i]:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Kriteria · {crit}</div>
                <div class="metric-value" style="color:{color}">{r['dm_stat']:.4f}</div>
                <div class="metric-sub">DM Statistic</div>
                <hr style="border-color:#1e293b;margin:0.7rem 0">
                <div style="font-family:'Space Mono',monospace;font-size:0.78rem;color:#94a3b8">
                    p-value &nbsp;: <b style="color:#f1f5f9">{r['p_val']:.4f}</b><br>
                    d̄ &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;: <b style="color:#f1f5f9">{r['d_bar']:.6f}</b><br>
                    {sig_label}<br>
                    <span style="color:#38bdf8">{better}</span>
                </div>
            </div>""", unsafe_allow_html=True)

    # Verdict (pakai kriteria pertama)
    r0 = dm_results[criteria_selected[0]]
    st.markdown(verdict_html(r0["dm_stat"], r0["p_val"], r0["d_bar"], alpha, criteria_selected[0]),
                unsafe_allow_html=True)

    # Metrik tabel
    m1 = compute_metrics(actual, pred_lstm)
    m2 = compute_metrics(actual, pred_tft)
    mdf = pd.DataFrame({
        "Metrik":        ["MAE", "RMSE", "MAPE (%)"],
        "LSTM":          [f"{m1['MAE']:.4f}", f"{m1['RMSE']:.4f}", f"{m1['MAPE']:.4f}"],
        "TFT":           [f"{m2['MAE']:.4f}", f"{m2['RMSE']:.4f}", f"{m2['MAPE']:.4f}"],
        "Selisih (L−T)": [f"{m1['MAE']-m2['MAE']:.4f}", f"{m1['RMSE']-m2['RMSE']:.4f}", f"{m1['MAPE']-m2['MAPE']:.4f}"],
        "Lebih Baik":    [
            "🟢 TFT" if m1["MAE"]  > m2["MAE"]  else "🔵 LSTM",
            "🟢 TFT" if m1["RMSE"] > m2["RMSE"] else "🔵 LSTM",
            "🟢 TFT" if m1["MAPE"] > m2["MAPE"] else "🔵 LSTM",
        ]
    })
    st.dataframe(mdf, use_container_width=True, hide_index=True)
    return dm_results

def render_plots(df_plot, dm_results, criteria_selected, key_suffix=""):
    # Actual vs Predicted
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df_plot["date"], y=df_plot["actual"],
        name="Actual", line=dict(color="#f1f5f9", width=2)))
    fig.add_trace(go.Scatter(x=df_plot["date"], y=df_plot["pred_lstm"],
        name="LSTM", line=dict(color="#38bdf8", width=1.8, dash="dot")))
    fig.add_trace(go.Scatter(x=df_plot["date"], y=df_plot["pred_tft"],
        name="TFT",  line=dict(color="#f472b6", width=1.8, dash="dash")))
    fig.update_layout(
        paper_bgcolor="#0a0e1a", plot_bgcolor="#111827",
        font=dict(family="Space Mono", color="#94a3b8"),
        legend=dict(bgcolor="#111827", bordercolor="#1e293b", borderwidth=1),
        xaxis=dict(gridcolor="#1e293b"), yaxis=dict(gridcolor="#1e293b"),
        margin=dict(l=10,r=10,t=40,b=10), height=320,
        title=dict(text="Actual vs Predicted (7 data terakhir)", font=dict(size=12))
    )
    st.plotly_chart(fig, use_container_width=True, key=f"avp_{key_suffix}")

    # Loss differential
    crit_sel = st.selectbox("Kriteria d_t", criteria_selected, key=f"dsel_{key_suffix}")
    d_vals   = dm_results[crit_sel]["d_series"]
    colors_d = ["#34d399" if v < 0 else "#f87171" for v in d_vals]
    fig2 = go.Figure()
    fig2.add_hline(y=0, line_color="#475569", line_width=1)
    fig2.add_trace(go.Bar(x=list(range(1, len(d_vals)+1)), y=d_vals,
        marker_color=colors_d, name="d_t", opacity=0.85))
    fig2.add_trace(go.Scatter(
        x=list(range(1, len(d_vals)+1)),
        y=[np.mean(d_vals)]*len(d_vals),
        line=dict(color="#f472b6", width=2, dash="dot"),
        name=f"d̄ = {np.mean(d_vals):.5f}"))
    fig2.update_layout(
        paper_bgcolor="#0a0e1a", plot_bgcolor="#111827",
        font=dict(family="Space Mono", color="#94a3b8"),
        legend=dict(bgcolor="#111827", bordercolor="#1e293b", borderwidth=1),
        xaxis=dict(gridcolor="#1e293b", title="Hari ke-"),
        yaxis=dict(gridcolor="#1e293b", title="L(LSTM) − L(TFT)"),
        margin=dict(l=10,r=10,t=45,b=10), height=280,
        title=dict(text=f"Loss Differential · {crit_sel}  |  🟢 TFT lebih baik  |  🔴 LSTM lebih baik", font=dict(size=11))
    )
    st.plotly_chart(fig2, use_container_width=True, key=f"ld_{key_suffix}")


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown('<p class="section-header">📂 Upload Data</p>', unsafe_allow_html=True)
    file_lstm = st.file_uploader("File Prediksi LSTM", type=["csv"], key="lstm")
    file_tft  = st.file_uploader("File Prediksi TFT",  type=["csv"], key="tft")

    st.markdown('<p class="section-header" style="margin-top:1.5rem">⚙️ Nama Kolom</p>', unsafe_allow_html=True)
    col_actual = st.text_input("Kolom actual",    value="actual")
    col_pred   = st.text_input("Kolom predicted", value="predicted")
    col_ticker = st.text_input("Kolom ticker",    value="ticker")
    col_date   = st.text_input("Kolom tanggal",   value="date")

    st.markdown('<p class="section-header" style="margin-top:1.5rem">🧪 Parameter DM Test</p>', unsafe_allow_html=True)
    criteria_selected = st.multiselect("Kriteria", ["MAE","MSE","MAPE"], default=["MAE","MSE","MAPE"])
    alpha = st.selectbox("Significance level (α)", [0.05, 0.01, 0.10], index=0)

    run_btn = st.button("▶ Jalankan DM Test")

    st.markdown("""
    <div class="info-box">
    <b>Catatan:</b><br>
    App otomatis mengambil <b>7 baris terakhir</b> per ticker berdasarkan kolom tanggal.<br><br>
    Pastikan kolom <b>ticker</b> & <b>date</b> identik di kedua file.
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown('<p class="main-title">Diebold–Mariano Test</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">LSTM  ·vs·  TFT  —  7 Data Terakhir per Ticker</p>', unsafe_allow_html=True)

if not run_btn or file_lstm is None or file_tft is None:
    st.markdown("""
    <div class="info-box">
    👈 Upload file CSV hasil prediksi LSTM & TFT di sidebar, lalu klik <b>Jalankan DM Test</b>.
    </div>
    """, unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="metric-card"><div class="metric-label">Cara Kerja</div><div style="color:#94a3b8;font-size:0.88rem;margin-top:.5rem">7 baris terakhir per ticker diambil otomatis berdasarkan kolom tanggal</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="metric-card"><div class="metric-label">Tab Per Ticker</div><div style="color:#94a3b8;font-size:0.88rem;margin-top:.5rem">Analisis individual setiap saham secara terpisah</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="metric-card"><div class="metric-label">Tab Overall</div><div style="color:#94a3b8;font-size:0.88rem;margin-top:.5rem">Gabungan 3 saham — DM test dari semua 21 prediksi sekaligus</div></div>', unsafe_allow_html=True)
    st.stop()

if not criteria_selected:
    st.warning("⚠️ Pilih minimal 1 kriteria DM Test.")
    st.stop()

# ─────────────────────────────────────────────
# LOAD & PREP DATA
# ─────────────────────────────────────────────
try:
    df_lstm_raw = pd.read_csv(file_lstm)
    df_tft_raw  = pd.read_csv(file_tft)
except Exception as e:
    st.error(f"❌ Gagal membaca file: {e}")
    st.stop()

for col in [col_actual, col_pred, col_ticker, col_date]:
    if col not in df_lstm_raw.columns:
        st.error(f"❌ Kolom '{col}' tidak ada di file LSTM.")
        st.stop()
    if col not in df_tft_raw.columns:
        st.error(f"❌ Kolom '{col}' tidak ada di file TFT.")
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
    st.error("❌ Merge gagal — pastikan kolom ticker & date identik di kedua file.")
    st.stop()

tickers = sorted(df["ticker"].unique().tolist())

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab_labels = tickers + ["🌐 Overall"]
tabs = st.tabs(tab_labels)

# ── Per Ticker ──
for i, ticker in enumerate(tickers):
    with tabs[i]:
        df_t = df[df["ticker"] == ticker].sort_values("date").reset_index(drop=True)

        st.markdown(f'<div class="ticker-header">📌 {ticker}</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div style="color:#475569;font-family:Space Mono,monospace;font-size:0.75rem;margin-bottom:1rem">'
            f'{len(df_t)} data terakhir · {df_t["date"].min().date()} → {df_t["date"].max().date()}'
            f'</div>', unsafe_allow_html=True)

        if len(df_t) < 2:
            st.warning("Data tidak cukup untuk DM Test (min 2 baris).")
            continue

        actual    = df_t["actual"].values
        pred_lstm = df_t["pred_lstm"].values
        pred_tft  = df_t["pred_tft"].values

        st.markdown('<p class="section-header">📐 DM Test</p>', unsafe_allow_html=True)
        dm_res = render_dm_block(actual, pred_lstm, pred_tft, criteria_selected, alpha)

        st.markdown('<p class="section-header" style="margin-top:1.5rem">📈 Visualisasi</p>', unsafe_allow_html=True)
        render_plots(df_t, dm_res, criteria_selected, key_suffix=f"ticker_{ticker}")

# ── Overall ──
with tabs[-1]:
    st.markdown('<div class="ticker-header">🌐 Overall — Gabungan 3 Saham</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div style="color:#475569;font-family:Space Mono,monospace;font-size:0.75rem;margin-bottom:1rem">'
        f'{len(df)} total data (7 per ticker × {len(tickers)} ticker) · Ticker: {", ".join(tickers)}'
        f'</div>', unsafe_allow_html=True)

    df_all = df.sort_values(["ticker","date"]).reset_index(drop=True)

    st.markdown('<p class="section-header">📐 DM Test — Semua Ticker Digabung</p>', unsafe_allow_html=True)
    dm_res_all = render_dm_block(
        df_all["actual"].values,
        df_all["pred_lstm"].values,
        df_all["pred_tft"].values,
        criteria_selected, alpha
    )

    # Ringkasan per ticker
    st.markdown('<p class="section-header" style="margin-top:1.5rem">📋 Ringkasan per Ticker</p>', unsafe_allow_html=True)
    summary_rows = []
    for ticker in tickers:
        df_t = df[df["ticker"] == ticker]
        a  = df_t["actual"].values
        p1 = df_t["pred_lstm"].values
        p2 = df_t["pred_tft"].values
        m1 = compute_metrics(a, p1)
        m2 = compute_metrics(a, p2)
        row = {"Ticker": ticker, "n": len(df_t)}
        for crit in criteria_selected:
            dm_s, p_v, d_b, _ = dm_test(a, p1, p2, criterion=crit, h=min(7, len(a)))
            row[f"DM·{crit}"]     = round(dm_s, 4)
            row[f"p·{crit}"]      = round(p_v,  4)
            row[f"Sig·{crit}"]    = "✅" if p_v < alpha else "—"
            row[f"Winner·{crit}"] = ("🟢 TFT" if d_b > 0 else "🔵 LSTM") if p_v < alpha else "🤝"
        row["MAE LSTM"]  = round(m1["MAE"],  4)
        row["MAE TFT"]   = round(m2["MAE"],  4)
        row["RMSE LSTM"] = round(m1["RMSE"], 4)
        row["RMSE TFT"]  = round(m2["RMSE"], 4)
        row["MAPE LSTM"] = round(m1["MAPE"], 4)
        row["MAPE TFT"]  = round(m2["MAPE"], 4)
        summary_rows.append(row)

    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    # Heatmap DM per ticker × kriteria
    st.markdown('<p class="section-header" style="margin-top:1.5rem">🗺️ Heatmap DM Statistic</p>', unsafe_allow_html=True)
    dm_matrix = np.array([[r.get(f"DM·{c}", 0) for c in criteria_selected] for r in summary_rows])
    fig_hm = go.Figure(go.Heatmap(
        z=dm_matrix, x=criteria_selected, y=tickers,
        colorscale=[[0,"#34d399"],[0.5,"#1e293b"],[1,"#f87171"]],
        zmid=0,
        text=np.round(dm_matrix, 3), texttemplate="%{text}",
        textfont=dict(family="Space Mono", size=12),
        colorbar=dict(title="DM Stat", tickfont=dict(family="Space Mono", size=10))
    ))
    fig_hm.update_layout(
        paper_bgcolor="#0a0e1a", plot_bgcolor="#111827",
        font=dict(family="Space Mono", color="#94a3b8"),
        title=dict(text="🟢 LSTM lebih baik (DM < 0)  ·  🔴 TFT lebih baik (DM > 0)", font=dict(size=11)),
        margin=dict(l=10,r=10,t=50,b=10), height=300,
        xaxis=dict(title="Kriteria"), yaxis=dict(title="Ticker")
    )
    st.plotly_chart(fig_hm, use_container_width=True, key="heatmap_overall")

    # Plot 3 ticker side by side
    st.markdown('<p class="section-header" style="margin-top:1.5rem">📈 Plot Semua Ticker</p>', unsafe_allow_html=True)
    fig_ov = make_subplots(rows=1, cols=len(tickers), subplot_titles=tickers)
    for j, ticker in enumerate(tickers):
        df_t = df[df["ticker"] == ticker].sort_values("date")
        show = j == 0
        fig_ov.add_trace(go.Scatter(x=df_t["date"], y=df_t["actual"],
            name="Actual", showlegend=show, line=dict(color="#f1f5f9", width=2)), row=1, col=j+1)
        fig_ov.add_trace(go.Scatter(x=df_t["date"], y=df_t["pred_lstm"],
            name="LSTM", showlegend=show, line=dict(color="#38bdf8", width=1.8, dash="dot")), row=1, col=j+1)
        fig_ov.add_trace(go.Scatter(x=df_t["date"], y=df_t["pred_tft"],
            name="TFT", showlegend=show, line=dict(color="#f472b6", width=1.8, dash="dash")), row=1, col=j+1)
    fig_ov.update_layout(
        paper_bgcolor="#0a0e1a", plot_bgcolor="#111827",
        font=dict(family="Space Mono", color="#94a3b8"),
        legend=dict(bgcolor="#111827", bordercolor="#1e293b", borderwidth=1),
        margin=dict(l=10,r=10,t=50,b=10), height=340,
    )
    for ax in fig_ov.layout:
        if ax.startswith("xaxis") or ax.startswith("yaxis"):
            fig_ov.layout[ax].update(gridcolor="#1e293b", showgrid=True)
    st.plotly_chart(fig_ov, use_container_width=True, key="plot_overall")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align:center;color:#334155;font-family:'Space Mono',monospace;font-size:0.68rem;padding:.8rem">
    Diebold–Mariano Test · Newey-West Long-Run Variance · 7 data terakhir per ticker
</div>
""", unsafe_allow_html=True)