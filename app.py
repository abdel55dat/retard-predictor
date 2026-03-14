import streamlit as st
import pandas as pd
import plotly.express as px
from src.generate_data import generate_livraisons
from src.model import train_model, predict, save_model

st.set_page_config(page_title="Prédicteur de Retards", layout="wide")
st.title("Prédicteur de Retards — Logistique & Transport")

#ENTRAÎNEMENT
@st.cache_resource
def get_model():
    df = generate_livraisons(n=1000)
    model, encoders, results = train_model(df)
    return model, encoders, results, df

model, encoders, results, df = get_model()

#KPIs
st.subheader("Performance du modèle")
col1, col2, col3 = st.columns(3)
col1.metric("Précision globale", f"{results['accuracy']}%")
col2.metric("Livraisons analysées", len(df))
col3.metric("Taux de retard observé", f"{round(df['retard'].mean()*100, 1)}%")

st.markdown("---")

#FEATURE IMPORTANCE
st.subheader("🔍 Facteurs de risque de retard")
fi = pd.DataFrame({
    "Feature": list(results["feature_importance"].keys()),
    "Importance (%)": [round(v*100, 1) for v in results["feature_importance"].values()]
}).sort_values("Importance (%)", ascending=True)

fig = px.bar(fi, x="Importance (%)", y="Feature", orientation="h",
             color="Importance (%)", color_continuous_scale="Reds")
fig.update_layout(coloraxis_showscale=False)
st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

#SIMULATEUR
st.subheader("Simuler une livraison")
st.markdown("Remplis les paramètres pour prédire si la livraison sera en retard.")

col1, col2, col3 = st.columns(3)

with col1:
    client = st.selectbox("Client", ["MEDIA MARKT", "FNAC", "DARTY", "BOULANGER", "CDISCOUNT"])
    destination = st.selectbox("Destination", ["Paris", "Lyon", "Marseille", "Bordeaux", "Lille"])
    transporteur = st.selectbox("Transporteur", ["DHL", "XPO", "GEODIS", "DB SCHENKER", "KUEHNE+NAGEL"])

with col2:
    nb_palettes = st.slider("Nombre de palettes", 1, 33, 10)
    distance_km = st.slider("Distance (km)", 50, 900, 300)
    nb_arrets = st.slider("Nombre d'arrêts", 1, 5, 2)

with col3:
    jour_semaine = st.selectbox("Jour de départ", ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi"])
    meteo = st.selectbox("Météo prévue", ["Beau", "Pluie", "Neige", "Brouillard"])
    heure_depart = st.slider("Heure de départ", 6, 18, 9)

if st.button("Prédictions", use_container_width=True):
    input_dict = {
        "client": client,
        "destination": destination,
        "transporteur": transporteur,
        "nb_palettes": nb_palettes,
        "distance_km": distance_km,
        "jour_semaine": jour_semaine,
        "meteo": meteo,
        "heure_depart": heure_depart,
        "nb_arrets": nb_arrets,
    }
    
    result = predict(model, encoders, input_dict)
    
    st.markdown("---")
    if result["prediction"] == 1:
        st.error(f"⚠️ Risque de retard élevé — {result['probabilite_retard']}% de probabilité")
    else:
        st.success(f"✅ Livraison à l'heure — {result['probabilite_a_lheure']}% de probabilité")
    
    col1, col2 = st.columns(2)
    col1.metric("Probabilité de retard", f"{result['probabilite_retard']}%")
    col2.metric("Probabilité à l'heure", f"{result['probabilite_a_lheure']}%")

st.markdown("---")

#ANALYSE
st.subheader("Analyse des données d'entraînement")

col1, col2 = st.columns(2)

with col1:
    retard_meteo = df.groupby("meteo")["retard"].mean().reset_index()
    retard_meteo["retard"] = round(retard_meteo["retard"] * 100, 1)
    fig2 = px.bar(retard_meteo, x="meteo", y="retard",
                  title="Taux de retard par météo (%)",
                  color="retard", color_continuous_scale="Reds")
    fig2.update_layout(coloraxis_showscale=False)
    st.plotly_chart(fig2, use_container_width=True)

with col2:
    retard_jour = df.groupby("jour_semaine")["retard"].mean().reset_index()
    retard_jour["retard"] = round(retard_jour["retard"] * 100, 1)
    fig3 = px.bar(retard_jour, x="jour_semaine", y="retard",
                  title="Taux de retard par jour (%)",
                  color="retard", color_continuous_scale="Blues")
    fig3.update_layout(coloraxis_showscale=False)
    st.plotly_chart(fig3, use_container_width=True)