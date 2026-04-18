import streamlit as st
import pandas as pd
import numpy as np
from scipy import stats
import plotly.graph_objects as go
import plotly.figure_factory as ff
import plotly.express as px
import google.generativeai as genai

# --- 1. CONFIGURACIÓN DE LA API ---
# Tu clave ya está integrada aquí
genai.configure(api_key=st.secrets["GEMINI_API_KEY"])
model = genai.GenerativeModel('models/gemini-1.5-flash')
st.set_page_config(page_title="StatWise - Proyecto Probabilidad", layout="wide")
