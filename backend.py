import os
import sys
import re
import platform
import pyspark
import string
import pickle
import requests
import numpy as np
from bs4 import BeautifulSoup
import nltk
from nltk.corpus import stopwords

# Configurar rutas solo si se ejecuta en Windows (en Linux/Streamlit Cloud Java ya esta en el sistema)
if platform.system() == "Windows":
    ruta_env = sys.prefix
    os.environ["JAVA_HOME"] = os.path.join(ruta_env, "Library")
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

    ruta_spark = os.path.dirname(pyspark.__file__)
    os.environ["SPARK_HOME"] = ruta_spark

    os.environ["PATH"] = ";".join([
        os.path.join(ruta_env, "Library", "bin"),
        os.path.join(ruta_spark, "bin"),
        r"C:\Windows\System32",
        os.environ.get("PATH", "")
    ])

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, lower, regexp_replace, split, expr
from pyspark.ml.feature import StopWordsRemover, CountVectorizer, IDF

nltk.download('stopwords', quiet=True)

DIR_LIBROS = "libros"
DIR_SALIDA = "datos_procesados"
os.makedirs(DIR_LIBROS, exist_ok=True)
os.makedirs(DIR_SALIDA, exist_ok=True)


def descargar_libros(n):
    url = "https://www.gutenberg.org/browse/scores/top"
    res = requests.get(url)
    soup = BeautifulSoup(res.text, "html.parser")

    lista_top = soup.find("ol")
    enlaces = lista_top.find_all("a")[:n]

    guardados = []
    for a in enlaces:
        titulo = re.sub(r'\s*\(\d+\)$', '', a.text)
        nombre_archivo = re.sub(r'[\\/*?:"<>|]', "", titulo).strip() + ".txt"

        id_libro = a.get("href").split("/")[-1]
        url_txt = f"https://www.gutenberg.org/files/{id_libro}/{id_libro}-0.txt"
        r = requests.get(url_txt)

        if r.status_code != 200:
            url_txt = f"https://www.gutenberg.org/cache/epub/{id_libro}/pg{id_libro}.txt"
            r = requests.get(url_txt)

        if r.status_code == 200:
            ruta = os.path.join(DIR_LIBROS, nombre_archivo)
            with open(ruta, "w", encoding="utf-8", errors="ignore") as f:
                f.write(r.text)
            guardados.append(nombre_archivo)

    return guardados


def calcular_matriz_similitudes():
    # 700m evita desbordar el limite de 1GB de RAM gratuita en Streamlit Cloud
    spark = SparkSession.builder.appName("ProyectoGutenberg").master("local[1]").config("spark.driver.memory", "700m").getOrCreate()

    archivos = [f for f in os.listdir(DIR_LIBROS) if f.endswith(".txt")]
    if len(archivos) < 2:
        spark.stop()
        raise ValueError("Se necesitan al menos 2 libros para comparar.")
     
    archivos = [f for f in os.listdir(DIR_LIBROS) if f.endswith(".txt")]
    if len(archivos) < 2:
        spark.stop()
        raise ValueError("Se necesitan al menos 2 libros para comparar.")

    #Leer los .txt directo desde Java/Spark sin pasar por serializacion de Python
    from pyspark.sql.functions import input_file_name, regexp_extract, collect_list, concat_ws
    df_raw = spark.read.text(os.path.join(DIR_LIBROS, "*.txt"))
    df_con_archivo = df_raw.withColumn("titulo", regexp_extract(input_file_name(), r"([^/\\]+\.txt)$", 1))
    df = df_con_archivo.groupBy("titulo").agg(concat_ws(" ", collect_list("value")).alias("contenido")) 
    
   # registros = []
    #for arch in archivos:
       # ruta = os.path.join(DIR_LIBROS, arch)
        #with open(ruta, "r", encoding="utf-8", errors="ignore") as f:
           # registros.append((arch, f.read()))

    #df = spark.createDataFrame(registros, ["titulo", "contenido"])
    #La parte anterior comentada, causaba un error al craar un dataframe y querer serisializar libros descargados y esta vez lo hice por spark y se haga lectura directa
    patron_punt = "[" + re.escape(string.punctuation) + "]"
    df_limpio = df.withColumn("sin_punt", regexp_replace(lower(col("contenido")), patron_punt, " "))
    df_split = df_limpio.withColumn("raw_tokens", split(col("sin_punt"), r"\s+"))
    df_alpha = df_split.withColumn("alpha_tokens", expr("filter(raw_tokens, x -> x rlike '^[a-z]+$')"))

    lista_stop = list(stopwords.words("english"))
    remover = StopWordsRemover(inputCol="alpha_tokens", outputCol="tokens", stopWords=lista_stop)
    df_tokens = remover.transform(df_alpha)

    cv = CountVectorizer(inputCol="tokens", outputCol="tf", minDF=1.0)
    modelo_cv = cv.fit(df_tokens)
    df_tf = modelo_cv.transform(df_tokens)
    vocabulario = modelo_cv.vocabulary

    idf = IDF(inputCol="tf", outputCol="tfidf")
    modelo_idf = idf.fit(df_tf)
    df_tfidf = modelo_idf.transform(df_tf)

    filas = df_tfidf.select("titulo", "tfidf").collect()
    titulos = [fila["titulo"] for fila in filas]
    vectores = np.array([fila["tfidf"].toArray() for fila in filas])

    normas = np.linalg.norm(vectores, axis=1, keepdims=True)
    normas[normas == 0] = 1e-10
    vectores_norm = vectores / normas
    matriz_sim = np.dot(vectores_norm, vectores_norm.T)

    datos_guardar = {
        "titulos": titulos,
        "vocabulario": vocabulario,
        "pesos": vectores,
        "similitudes": matriz_sim
    }

    with open(os.path.join(DIR_SALIDA, "datos_gutenberg.pkl"), "wb") as f:
        pickle.dump(datos_guardar, f)

    spark.stop()
    return len(titulos)


def obtener_palabras_representativas(libro, k):
    with open(os.path.join(DIR_SALIDA, "datos_gutenberg.pkl"), "rb") as f:
        datos = pickle.load(f)

    idx = datos["titulos"].index(libro)
    vector = datos["pesos"][idx]
    vocab = datos["vocabulario"]

    top_indices = np.argsort(vector)[::-1][:k]
    return [(vocab[i], round(float(vector[i]), 4)) for i in top_indices if vector[i] > 0]


def recomendar_libros(libro, k):
    with open(os.path.join(DIR_SALIDA, "datos_gutenberg.pkl"), "rb") as f:
        datos = pickle.load(f)

    titulos = datos["titulos"]
    idx = titulos.index(libro)
    fila_sim = datos["similitudes"][idx]

    ordenados = np.argsort(fila_sim)[::-1]
    recs = []
    for i in ordenados:
        if i != idx:
            recs.append((titulos[i], round(float(fila_sim[i]), 4)))
        if len(recs) == k:
            break

    return recs


def limpiar_todo():
    for carpeta in [DIR_LIBROS, DIR_SALIDA]:
        for archivo in os.listdir(carpeta):
            os.remove(os.path.join(carpeta, archivo))
