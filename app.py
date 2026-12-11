"""Démo : streamlit run app.py"""
import joblib, pandas as pd, streamlit as st
bundle = joblib.load("outputs/modele.joblib")
data = pd.read_csv("outputs/dataset.csv", keep_default_na=False, na_values=[""])
clusters = pd.read_csv("outputs/clusters_pays.csv", index_col="geo", keep_default_na=False)

st.title("Déchets municipaux : prévision et profil")
future = data[data.year == data.year.max()].dropna(subset=["gen_lag1", "gen_lag2", "gen_lag3"])
if future.empty:
    st.stop()
geo = st.selectbox("Pays (code Eurostat)", sorted(future.geo))
x = future[future.geo == geo].copy()
st.subheader("Historique (kg/hab)")
st.line_chart(data[data.geo == geo].dropna(subset=["y"]).set_index("year").y)

st.subheader("Scénario")
dg = st.slider("Variation supposée du PIB/hab (%)", -10, 10, 0)
x["gdp_lag1"] *= 1 + dg / 100
x["gdp_croissance"] += dg / 100
if "recyclage_lag1" in x and x.recyclage_lag1.notna().all():
    x["recyclage_lag1"] = st.slider("Part du recyclage matière", 0.0, 1.0, float(x.recyclage_lag1.iloc[0]))
pred = bundle["model"].predict(x[bundle["features"]])[0]
if bundle["mode"] == "variation":
    pred += x.gen_lag1.iloc[0]
st.metric(f"Prévision {int(x.year.iloc[0])} ({bundle['name']})", f"{pred:.0f} kg/hab",
          f"{pred - x.gen_lag1.iloc[0]:+.1f} vs année précédente", delta_color="off")
st.caption("Un scénario montre la réaction du modèle, pas un effet causal.")
if geo in clusters.index:
    c = clusters.loc[geo, "cluster"]
    st.subheader(f"Profil : cluster {c}")
    st.write("Pays du même groupe :", ", ".join(clusters[clusters.cluster == c].index))
    st.dataframe(clusters[clusters.cluster == c])
