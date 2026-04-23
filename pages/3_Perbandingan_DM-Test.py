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

def render_dm_block(actual, pred_lstm, pred_tft, criteria_selected, alpha, key_suffix=""):
    dm_results = {}
    for crit in criteria_selected:
        dm_s, p_v, d_b, d_ser = dm_test(actual, pred_lstm, pred_tft,
                                          criterion=crit, h=min(7, len(actual)))
        dm_results[crit] = dict(dm_stat=dm_s, p_val=p_v, d_bar=d_b, d_series=d_ser)

    # DM stat cards
    cols = st.columns(len(criteria_selected))
    for i, crit in enumerate(criteria_selected):
        r = dm_results[crit]
        sig = r["p_val"] < alpha
        winner = ("TFT lebih baik" if r["d_bar"] > 0 else "LSTM lebih baik") if sig else "Setara"
        with cols[i]:
            st.metric(
                label=f"DM Stat ({crit})",
                value=f"{r['dm_stat']:+.4f}",
                delta=f"p={r['p_val']:.4f} · {winner}"
            )

    # Verdict
    r0 = dm_results[criteria_selected[0]]
    sig0 = r0["p_val"] < alpha
    if not sig0:
        st.info(f"**Tidak ada perbedaan signifikan** — Kedua model setara secara statistik.\n\n"
                f"DM = {r0['dm_stat']:.4f} · p-value = {r0['p_val']:.4f} · α = {alpha} · d̄ = {r0['d_bar']:.6f}")
    elif r0["d_bar"] > 0:
        st.success(f"**TFT lebih akurat** — TFT unggul signifikan berdasarkan {criteria_selected[0]}.\n\n"
                   f"DM = {r0['dm_stat']:.4f} · p-value = {r0['p_val']:.4f} · α = {alpha} · d̄ = {r0['d_bar']:.6f}")
    else:
        st.success(f"**LSTM lebih akurat** — LSTM unggul signifikan berdasarkan {criteria_selected[0]}.\n\n"
                   f"DM = {r0['dm_stat']:.4f} · p-value = {r0['p_val']:.4f} · α = {alpha} · d̄ = {r0['d_bar']:.6f}")

    # Metrics comparison table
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
        name="Actual", line=dict(color="#1f77b4", width=1.8)))
    fig.add_trace(go.Scatter(x=df_plot["date"], y=df_plot["pred_lstm"],
        name="LSTM", line=dict(color="red", width=1.8, dash="dot")))
    fig.add_trace(go.Scatter(x=df_plot["date"], y=df_plot["pred_tft"],
        name="TFT", line=dict(color="orange", width=1.8, dash="dash")))
    fig.update_layout(
        title=f"Actual vs Predicted",
        hovermode="x unified",
        height=320,
    )
    st.plotly_chart(fig, use_container_width=True, key=f"avp_{key_suffix}")

    crit_sel = st.selectbox("Kriteria loss differential", criteria_selected, key=f"dsel_{key_suffix}")
    d_vals = dm_results[crit_sel]["d_series"]
    colors_d = ["red" if v < 0 else "orange" for v in d_vals]

    fig2 = go.Figure()
    fig2.add_hline(y=0, line_color="gray", line_width=1)
    fig2.add_trace(go.Bar(x=list(range(1, len(d_vals)+1)), y=d_vals,
        marker_color=colors_d, marker_line_width=0, opacity=0.75, name="d_t"))
    fig2.add_trace(go.Scatter(
        x=list(range(1, len(d_vals)+1)), y=[np.mean(d_vals)]*len(d_vals),
        line=dict(color="#1f77b4", width=1.5, dash="dot"),
        name=f"d̄ = {np.mean(d_vals):.5f}"))
    fig2.update_layout(
        title=f"Loss Differential · {crit_sel}",
        xaxis_title="Hari ke-",
        yaxis_title="L(LSTM) − L(TFT)",
        hovermode="x unified",
        height=280,
    )
    st.plotly_chart(fig2, use_container_width=True, key=f"ld_{key_suffix}")


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.title("📊 DM Test")
    st.caption("LSTM vs TFT — Diebold–Mariano")
    st.divider()

    st.subheader("Upload Data")
    file_lstm = st.file_uploader("File Prediksi LSTM", type=["csv"], key="lstm")
    file_tft  = st.file_uploader("File Prediksi TFT",  type=["csv"], key="tft")

    st.subheader("Nama Kolom")
    col_actual = st.text_input("Kolom actual",    value="actual")
    col_pred   = st.text_input("Kolom predicted", value="predicted")
    col_ticker = st.text_input("Kolom ticker",    value="ticker")
    col_date   = st.text_input("Kolom tanggal",   value="date")

    st.subheader("Parameter DM Test")
    criteria_selected = st.multiselect("Kriteria", ["MAE","MSE","MAPE"], default=["MAE","MSE","MAPE"])
    alpha = st.selectbox("Significance level (α)", [0.05, 0.01, 0.10], index=0)

    st.divider()
    run_btn = st.button("Jalankan DM Test")
    st.caption("Mengambil 7 baris terakhir per ticker berdasarkan kolom tanggal.")


# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.title("Perbandingan Model: LSTM vs TFT")
st.caption("Diebold–Mariano Test · 7 data terakhir per ticker")
st.divider()

if not run_btn or file_lstm is None or file_tft is None:
    st.info("Upload file CSV prediksi LSTM & TFT di sidebar, lalu klik **Jalankan DM Test**.")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.success("**7 Data Terakhir**\n\nDiambil otomatis per ticker berdasarkan kolom tanggal.")
    with c2:
        st.info("**Tab Per Ticker**\n\nDM test, metrik, dan visualisasi untuk setiap saham.")
    with c3:
        st.warning("**Tab Overall**\n\nGabungan semua ticker dengan heatmap ringkasan.")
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

        st.subheader(ticker)
        st.caption(f"{len(df_t)} data · {df_t['date'].min().date()} – {df_t['date'].max().date()}")

        if len(df_t) < 2:
            st.warning("Data tidak cukup untuk DM Test (min 2 baris).")
            continue

        st.subheader("DM Test")
        dm_res = render_dm_block(
            df_t["actual"].values, df_t["pred_lstm"].values, df_t["pred_tft"].values,
            criteria_selected, alpha, key_suffix=f"t_{ticker}")

        st.divider()
        st.subheader("Visualisasi")
        render_plots(df_t, dm_res, criteria_selected, key_suffix=f"t_{ticker}")

with tabs[-1]:
    st.subheader("Overall")
    st.caption(f"{len(df)} data · {len(tickers)} ticker · {', '.join(tickers)}")

    df_all = df.sort_values(["ticker","date"]).reset_index(drop=True)

    st.subheader("DM Test — Semua Ticker")
    dm_res_all = render_dm_block(
        df_all["actual"].values, df_all["pred_lstm"].values, df_all["pred_tft"].values,
        criteria_selected, alpha, key_suffix="all")

    st.divider()
    st.subheader("Ringkasan per Ticker")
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

    st.divider()
    st.subheader("Heatmap DM Statistic")
    st.caption("Merah = LSTM lebih baik  ·  Oranye = TFT lebih baik")
    dm_matrix = np.array([[r.get(f"DM·{c}", 0) for c in criteria_selected] for r in summary_rows])
    fig_hm = go.Figure(go.Heatmap(
        z=dm_matrix, x=criteria_selected, y=tickers,
        colorscale=[[0,"red"],[0.5,"#f8f8f8"],[1,"orange"]],
        zmid=0,
        text=np.round(dm_matrix, 3), texttemplate="%{text}",
        colorbar=dict(title=dict(text="DM Stat"))
    ))
    fig_hm.update_layout(
        height=260,
        xaxis_title="Kriteria",
        yaxis_title="Ticker",
        hovermode="closest",
    )
    st.plotly_chart(fig_hm, use_container_width=True, key="heatmap")

    st.subheader("Plot Semua Ticker")
    fig_ov = make_subplots(rows=1, cols=len(tickers), subplot_titles=tickers)
    for j, ticker in enumerate(tickers):
        df_t = df[df["ticker"] == ticker].sort_values("date")
        show = j == 0
        fig_ov.add_trace(go.Scatter(x=df_t["date"], y=df_t["actual"],
            name="Actual", showlegend=show, line=dict(color="#1f77b4", width=1.8)), row=1, col=j+1)
        fig_ov.add_trace(go.Scatter(x=df_t["date"], y=df_t["pred_lstm"],
            name="LSTM", showlegend=show, line=dict(color="red", width=1.5, dash="dot")), row=1, col=j+1)
        fig_ov.add_trace(go.Scatter(x=df_t["date"], y=df_t["pred_tft"],
            name="TFT", showlegend=show, line=dict(color="orange", width=1.5, dash="dash")), row=1, col=j+1)
    fig_ov.update_layout(height=320, hovermode="x unified")
    st.plotly_chart(fig_ov, use_container_width=True, key="plot_overall")

st.divider()
st.caption("Comparison Module · Diebold–Mariano Test · Newey-West Long-Run Variance")