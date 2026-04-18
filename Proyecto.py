import streamlit as st
import pandas as pd
import numpy as np
from scipy import stats
import plotly.graph_objects as go
import plotly.figure_factory as ff
import plotly.express as px
import google.generativeai as genai

# 1. CONFIGURACIÓN DE LA API
genai.configure(api_key=st.secrets["GEMINI_API_KEY"])
model = genai.GenerativeModel('models/gemini-1.5-flash')
st.set_page_config(page_title="StatWise - Proyecto Probabilidad", layout="wide")

# --- 2. FUNCIONES DE APOYO ---

def realizar_prueba_z(df, variable):
    st.divider()
    st.header(f"🧪 Prueba de Hipótesis Z: {variable}")
    
    datos = df[variable].dropna()
    n = len(datos)
    media_muestral = datos.mean()
    
    col_in1, col_in2 = st.columns(2)
    with col_in1:
        mu_0 = st.number_input("Hipótesis Nula (μ₀)", value=float(round(media_muestral, 2)))
        sigma_pop = st.number_input("Varianza poblacional conocida (σ²)", value=1.0, min_value=0.01)
        sigma = np.sqrt(sigma_pop)
        alpha = st.slider("Nivel de significancia (α)", 0.01, 0.10, 0.05)
    with col_in2:
        tipo_test = st.selectbox("Tipo de Prueba (H1)", ["Bilateral (≠)", "Cola Izquierda (<)", "Cola Derecha (>)"])

    # Cálculos Estadísticos
    error_estandar = sigma / np.sqrt(n)
    z_calc = (media_muestral - mu_0) / error_estandar
    
    if tipo_test == "Bilateral (≠)":
        z_crit_inf, z_crit_sup = stats.norm.ppf(alpha/2), stats.norm.ppf(1 - alpha/2)
        p_value = 2 * (1 - stats.norm.cdf(abs(z_calc)))
        decision_auto = "Rechazar H0" if abs(z_calc) > z_crit_sup else "No Rechazar H0"
    elif tipo_test == "Cola Izquierda (<)":
        z_crit_inf, z_crit_sup = stats.norm.ppf(alpha), None
        p_value = stats.norm.cdf(z_calc)
        decision_auto = "Rechazar H0" if z_calc < z_crit_inf else "No Rechazar H0"
    else:
        z_crit_inf, z_crit_sup = None, stats.norm.ppf(1 - alpha)
        p_value = 1 - stats.norm.cdf(z_calc)
        decision_auto = "Rechazar H0" if z_calc > z_crit_sup else "No Rechazar H0"