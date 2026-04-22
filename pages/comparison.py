import streamlit as st

st.title("⚖️ Perbandingan Model (Diebold-Mariano)")
ticker = st.selectbox("Pilih Saham:", ["ADRO", "BBRI", "TLKM"])

col1, col2 = st.columns(2)
col1.metric("DM Statistic", "-2.45")
col2.metric("P-Value", "0.014")

st.info("Statistik ini menunjukkan model mana yang secara signifikan lebih akurat.")