import os
import pickle
import streamlit as st
import pandas as pd
import backend

st.set_page_config(page_title="Proyecto Gutenberg - PySpark", layout="wide")
st.title("Analisis y Recomendacion de Libros - Proyecto Gutenberg")

libros = [f for f in os.listdir(backend.DIR_LIBROS) if f.endswith(".txt")]
archivo_modelo = os.path.join(backend.DIR_SALIDA, "datos_gutenberg.pkl")
ya_procesado = os.path.exists(archivo_modelo)

libros_modelo = []
if ya_procesado:
    with open(archivo_modelo, "rb") as f:
        libros_modelo = pickle.load(f)["titulos"]

# Descarga de libros
st.subheader("Descargar libros (Top 100 Gutenberg)")
c1, c2 = st.columns([1, 2])

with c1:
    n_libros = st.number_input("Cantidad de libros:", min_value=1, max_value=100, value=5, step=1)
    if st.button("Descargar libros"):
        with st.spinner("Descargando archivos..."):
            descargados = backend.descargar_libros(n_libros)
            st.success(f"Listo, se descargaron {len(descargados)} libros.")
            st.rerun()

    if st.button("Limpiar archivos"):
        backend.limpiar_todo()
        st.rerun()

with c2:
    st.write(f"Libros en carpeta ({len(libros)}):")
    if libros:
        st.dataframe(pd.DataFrame(libros, columns=["Archivo"]), height=160, use_container_width=True)
    else:
        st.info("No hay libros descargados todavia.")

st.divider()

# Calculo con PySpark
st.subheader("Calcular vectores de pesos y matriz de similitudes")
if st.button("Calcular matriz de similitudes"):
    if len(libros) < 2:
        st.error("Necesitas descargar al menos 2 libros primero.")
    else:
        with st.spinner("Procesando textos"):
            total = backend.calcular_matriz_similitudes()
            st.success(f"Calculo terminado para {total} libros")
            st.rerun()

st.divider()

# Consultas sobre los datos guardados
col_a, col_b = st.columns(2)

with col_a:
    st.subheader("Palabras representativas por libro")
    if not ya_procesado:
        st.warning("Ejecuta el paso 2 para habilitar esta opcion")
    else:
        libro_palabras = st.selectbox("Selecciona un libro:", libros_modelo, key="sb_palabras")
        k_palabras = st.number_input("Numero de palabras:", min_value=1, max_value=50, value=10, step=1)

        if st.button("Mostrar palabras"):
            res_palabras = backend.obtener_palabras_representativas(libro_palabras, k_palabras)
            df_pal = pd.DataFrame(res_palabras, columns=["Palabra", "Peso TF-IDF"])
            df_pal.index = range(1, len(df_pal) + 1)
            st.table(df_pal)

with col_b:
    st.subheader("Recomendador de libros")
    if not ya_procesado:
        st.warning("Ejecuta el paso 2 para habilitar esta opcion.")
    else:
        libro_gusto = st.selectbox("Libro que te gusto:", libros_modelo, key="sb_recs")
        max_recs = max(1, len(libros_modelo) - 1)
        k_recs = st.number_input("Cantidad a recomendar:", min_value=1, max_value=max_recs, value=min(3, max_recs), step=1)

        if st.button("Recomendar libros"):
            res_recs = backend.recomendar_libros(libro_gusto, k_recs)
            df_rec = pd.DataFrame(res_recs, columns=["Libro recomendado", "Similitud"])
            df_rec.index = range(1, len(df_rec) + 1)
            st.table(df_rec)
