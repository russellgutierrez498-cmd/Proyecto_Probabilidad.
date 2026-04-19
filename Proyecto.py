import streamlit as st
import pandas as pd
import numpy as np
from scipy import stats
import plotly.graph_objects as go
import plotly.figure_factory as ff
import plotly.express as px
import google.generativeai as genai

# --- 1. CONFIGURACIÓN DE PÁGINA Y TEMA ---
st.set_page_config(
    page_title="StatWise Pro | Analizador Estadístico",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 2. CONFIGURACIÓN SEGURA DE IA (GEMINI 2.5) ---
try:
    # Intenta obtener la clave desde el archivo .streamlit/secrets.toml
    api_key = st.secrets["GEMINI_API_KEY"]
    genai.configure(api_key=api_key)
    # Inicialización del modelo 2.5 (Más rápido y preciso para estadística)
    model = genai.GenerativeModel('gemini-2.5-flash')
except KeyError:
    # Error amigable si falta el archivo de secretos
    st.error("⚠️ Error: No se encontró la GEMINI_API_KEY en los secretos. "
             "Asegúrate de tener el archivo .streamlit/secrets.toml configurado.")
    st.stop() # Detiene la ejecución si no hay API Key

# --- 3. DISEÑO DE INTERFAZ (CSS) ---
st.markdown("""
    <style>
    [data-testid="stMetricValue"] { font-size: 1.8rem; color: #00d4ff; }
    .stButton>button {
        border-radius: 10px;
        width: 100%;
        background-color: #007bff;
        color: white;
        transition: 0.3s;
    }
    .stButton>button:hover { background-color: #0056b3; border: 1px solid white; }
    .ia-report {
        background-color: #1e2630;
        padding: 20px;
        border-radius: 15px;
        border-left: 5px solid #00d4ff;
        margin-top: 20px;
    }
    </style>
    """, unsafe_allow_html=True)

# --- 4. FUNCIONES DE MÓDULO ---

def mostrar_prueba_z(df, variable):
    st.markdown("### 🧪 Configuración de Prueba de Hipótesis")
    
    datos = df[variable].dropna()
    n = len(datos)
    media_muestral = datos.mean()
    
    with st.container():
        c_p1, c_p2 = st.columns(2)
        with c_p1:
            mu_0 = st.number_input("Hipótesis Nula (μ₀)", value=float(round(media_muestral, 2)))
            sigma_pop = st.number_input("Varianza Poblacional (σ²)", value=1.0, min_value=0.01)
            alpha = st.select_slider("Nivel de Significancia (α)", options=[0.01, 0.05, 0.10], value=0.05)
        
        with c_p2:
            tipo_test = st.selectbox("Tipo de Prueba", ["Bilateral (≠)", "Cola Izquierda (<)", "Cola Derecha (>)"])
            st.caption(f"Tamaño de muestra actual: n = {n}")

    # Advertencia de muestra pequeña (Rúbrica)
    if n < 30:
        st.warning("⚠️ Nota: Muestra menor a 30. Se recomienda precaución con la prueba Z.")

    # Cálculos estadísticos
    sigma = np.sqrt(sigma_pop)
    error_estandar = sigma / np.sqrt(n)
    z_calc = (media_muestral - mu_0) / error_estandar
    
    if tipo_test == "Bilateral (≠)":
        z_crit_inf, z_crit_sup = stats.norm.ppf(alpha/2), stats.norm.ppf(1 - alpha/2)
        p_value = 2 * (1 - stats.norm.cdf(abs(z_calc)))
        decision = "Rechazar H0" if abs(z_calc) > z_crit_sup else "No Rechazar H0"
    elif tipo_test == "Cola Izquierda (<)":
        z_crit_inf, z_crit_sup = stats.norm.ppf(alpha), None
        p_value = stats.norm.cdf(z_calc)
        decision = "Rechazar H0" if z_calc < z_crit_inf else "No Rechazar H0"
    else:
        z_crit_inf, z_crit_sup = None, stats.norm.ppf(1 - alpha)
        p_value = 1 - stats.norm.cdf(z_calc)
        decision = "Rechazar H0" if z_calc > z_crit_sup else "No Rechazar H0"

    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Estadístico Z", f"{z_calc:.4f}")
    m2.metric("P-Value", f"{p_value:.4f}")
    m3.metric("Alpha (α)", alpha)
    m4.metric("Decisión", decision)

    # Gráfica de la Curva Normal
    x = np.linspace(-4, 4, 500)
    y = stats.norm.pdf(x, 0, 1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode='lines', name='Distribución Z', line=dict(color='#00d4ff', width=3)))
    
    # Sombreado de regiones críticas
    if z_crit_inf:
        x_c = x[x <= z_crit_inf]
        fig.add_trace(go.Scatter(x=list(x_c)+[x_c[-1], x_c[0]], y=list(stats.norm.pdf(x_c, 0, 1))+[0,0], fill='toself', fillcolor='rgba(255, 75, 75, 0.4)', name='Zona Rechazo'))
    if z_crit_sup:
        x_c = x[x >= z_crit_sup]
        fig.add_trace(go.Scatter(x=list(x_c)+[x_c[-1], x_c[0]], y=list(stats.norm.pdf(x_c, 0, 1))+[0,0], fill='toself', fillcolor='rgba(255, 75, 75, 0.4)', name='Zona Rechazo'))
    
    fig.add_vline(x=z_calc, line_dash="dash", line_color="#00ff00", annotation_text="Z calc")
    fig.update_layout(template="plotly_dark", height=400)
    st.plotly_chart(fig, use_container_width=True)

    # --- INFORME AUTOMÁTICO CON IA ---
    st.markdown("### 🤖 Interpretación Experta (Gemini 2.5)")
    if st.button("Generar Informe Detallado"):
        prompt = (f"Actúa como un experto en estadística. Interpreta estos resultados: "
                  f"H0={mu_0}, H1={tipo_test}, Z_calc={z_calc:.4f}, p={p_value:.4f}, alpha={alpha}. "
                  f"Dime qué significa esto para la toma de decisiones de forma profesional.")
        with st.spinner("La IA está analizando los datos..."):
            try:
                response = model.generate_content(prompt)
                st.markdown(f'<div class="ia-report">{response.text}</div>', unsafe_allow_html=True)
            except Exception as e:
                st.error(f"Error al conectar con la IA: {e}")

# --- 5. LÓGICA DE LA APLICACIÓN ---

st.sidebar.title("StatWise Control")
source = st.sidebar.radio("Carga de datos:", ["Datos Sintéticos", "Subir CSV"])

if source == "Subir CSV":
    uploaded_file = st.sidebar.file_uploader("Sube tu archivo .csv", type="csv")
    df = pd.read_csv(uploaded_file) if uploaded_file else None
else:
    # Generación sintética para pruebas rápidas
    df = pd.DataFrame({'Ventas': np.random.normal(100, 15, 200)})

if df is not None:
    var_list = df.select_dtypes(include=[np.number]).columns.tolist()
    variable = st.sidebar.selectbox("Selecciona la variable:", var_list)
    
    tab_desc, tab_inf = st.tabs(["📊 Exploración", "🧪 Inferencia"])
    
    with tab_desc:
        st.header(f"Diagnóstico de {variable}")
        c1, c2 = st.columns([2, 1])
        with c1:
            fig_dist = ff.create_distplot([df[variable].dropna()], [variable], colors=['#00d4ff'], show_rug=False)
            fig_dist.update_layout(template="plotly_dark")
            st.plotly_chart(fig_dist, use_container_width=True)
        with c2:
            fig_box = px.box(df, y=variable, color_discrete_sequence=['#00d4ff'])
            fig_box.update_layout(template="plotly_dark")
            st.plotly_chart(fig_box, use_container_width=True)
            
        # Respuestas automáticas para la rúbrica
        skew = df[variable].skew()
        st.info(f"**Sesgo:** {skew:.2f} ({'Simétrica' if abs(skew) < 0.5 else 'Sesgada'})")

    with tab_inf:
        mostrar_prueba_z(df, variable)
else:
    st.info("👋 Sube un archivo en la barra lateral para comenzar.")