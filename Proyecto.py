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

#  2. FUNCIONES DE APOYO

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

         # Resultados y Gráfico
    res1, res2, res3 = st.columns(3)
    res1.metric("Z Calculado", f"{z_calc:.4f}")
    res2.metric("P-Value", f"{p_value:.4f}")
    res3.metric("Decisión", decision_auto)

    # Gráfico de Región Crítica
    x = np.linspace(-4, 4, 500)
    y = stats.norm.pdf(x, 0, 1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode='lines', name='Normal', line=dict(color='blue')))
    
    if z_crit_inf:
        x_c = x[x <= z_crit_inf]
        fig.add_trace(go.Scatter(x=list(x_c)+[x_c[-1], x_c[0]], y=list(stats.norm.pdf(x_c, 0, 1))+[0,0], fill='toself', fillcolor='rgba(255,0,0,0.3)', name='Rechazo'))
    if z_crit_sup:
        x_c = x[x >= z_crit_sup]
        fig.add_trace(go.Scatter(x=list(x_c)+[x_c[-1], x_c[0]], y=list(stats.norm.pdf(x_c, 0, 1))+[0,0], fill='toself', fillcolor='rgba(255,0,0,0.3)', name='Rechazo'))
    
    fig.add_vline(x=z_calc, line_dash="dash", line_color="green", annotation_text=f"Z_calc: {z_calc:.2f}")
    st.plotly_chart(fig, use_container_width=True)
     # IA
    st.subheader("🤖 Análisis Gemini IA")
    if st.button("Generar Informe"):
        prompt = f"Profesor de estadística analizando Prueba Z: H0={mu_0}, H1={tipo_test}, Z={z_calc:.4f}, p={p_value:.4f}, n={n}, alpha={alpha}. ¿Se rechaza H0? Explica detalladamente."
        with st.spinner("Pensando..."):
            response = model.generate_content(prompt)
            st.markdown(response.text)

# 3. CUERPO PRINCIPAL
st.title("📊 StatWise: Analizador Estadístico Pro")

# Barra Lateral: Carga
st.sidebar.header("Módulo 1: Carga")
fuente = st.sidebar.radio("Fuente", ["Subir CSV", "Sintético"])

if fuente == "Subir CSV":
    archivo = st.sidebar.file_uploader("Archivo CSV", type=["csv"])
    if archivo:
        df_final = pd.read_csv(archivo)
    else: df_final = None
else:
    n_s = st.sidebar.slider("N muestras", 100, 1000, 500)
    df_final = pd.DataFrame({'Variable_A': np.random.normal(50, 10, n_s)})

if df_final is not None:
    # Módulo 2: Selección
    st.sidebar.header("Módulo 2: Selección")
    col_num = df_final.select_dtypes(include=[np.number]).columns.tolist()
    var_sel = st.sidebar.selectbox("Variable a analizar", col_num)

# Módulo 3: Visualización
    tab_dist, tab_prueba = st.tabs(["📈 Distribución", "🧪 Prueba de Hipótesis"])
    
    with tab_dist:
        st.header(f"Análisis de {var_sel}")
        c_v1, c_v2 = st.columns(2)
        with c_v1:
            # Histograma + KDE
            fig_d = ff.create_distplot([df_final[var_sel].dropna()], [var_sel], show_rug=False)
            st.plotly_chart(fig_d, use_container_width=True)
        with c_v2:
            # Boxplot
            fig_b = px.box(df_final, y=var_sel, points="all", title="Boxplot (Outliers)")
            st.plotly_chart(fig_b, use_container_width=True)

 # Respuestas automáticas
        st.subheader("Diagnóstico Visual")
        skew = df_final[var_sel].skew()
        st.write(f"**¿Sesgo?**: {'Sí' if abs(skew) > 0.5 else 'No'} (Valor: {skew:.2f})")
        st.write(f"**¿Normal?**: {'Probablemente' if abs(skew) < 0.5 else 'Poco probable'}")

    with tab_prueba:
        realizar_prueba_z(df_final, var_sel)
else:
    st.info("👈 Comienza cargando o generando datos en la barra lateral.")