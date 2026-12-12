# Análisis y Recomendador de Libros — Proyecto Gutenberg con PySpark y Streamlit
**Autor:** Daniel Rigoberto Franco Flores  
**Carrera:** Ciencia de Datos  
**Fecha:** 11/12/2026  

---

## ¿De qué trata este proyecto?

Esta es una aplicación web hecha en Python que descarga libros reales del Top 100 diario de **Project Gutenberg**, limpia sus textos usando procesamiento distribuido con **PySpark**, calcula qué palabras son más importantes en cada libro (usando **TF-IDF**) y te recomienda otros libros parecidos según el que más te guste (usando **Similitud Coseno**).

Todo está dividido en dos archivos principales para mantener el orden:
* `backend.py`: Hace todo el trabajo pesado (web scraping, limpieza con Spark, cálculos matemáticos y guardado en disco).
* `proyecto.py`: La interfaz web interactiva hecha con **Streamlit** donde el usuario solo tiene que dar clics y elegir opciones.

---

## ¿Qué hace la aplicación paso a paso?

1. **Descarga automática de libros (Web Scraping):**
   Con `requests` y `BeautifulSoup`, entra a la página de los libros más populares de Project Gutenberg, obtiene los enlaces de los primeros *n* libros que pida el usuario y guarda sus archivos `.txt` en la carpeta `libros/`.
2. **Limpieza y cálculo de similitudes con PySpark:**
   Carga los libros descargados en un DataFrame de Spark, convierte todo a minúsculas, quita signos de puntuación y números, elimina palabras vacías (*stopwords* en inglés con `NLTK`), calcula los vectores **TF-IDF** (`CountVectorizer` + `IDF`) y obtiene la matriz de **similitud coseno** entre todos los libros. Todo se guarda en `datos_procesados/datos_gutenberg.pkl` para no tener que recalcularlo cada vez.
3. **Palabras más representativas:**
   Lee el modelo guardado y muestra una tabla con las *k* palabras que tienen mayor peso TF-IDF dentro de un libro específico.
4. **Recomendador de libros:**
   A partir de un libro seleccionado por el usuario, busca en la matriz de similitudes cuáles son los *k* libros más parecidos (descartando el mismo libro) y los ordena de mayor a menor similitud.
5. **Limpieza de archivos:**
   Incluye un botón extra para vaciar las carpetas locales y poder hacer pruebas desde cero fácilmente.

---

## Problemas que surgieron en el camino y cómo los resolví

Durante el desarrollo en Windows (usando un entorno virtual de Miniconda) aparecieron varios errores técnicos que fui depurando junto con apoyo de IA:

1. **Error de rutas de Java y Spark (`WinError 2` / Java no encontrado):**
   * *Qué pasó:* PySpark necesita Java para funcionar por debajo, pero en Windows no encontraba automáticamente los ejecutables dentro de mi entorno virtual.
   * *Cómo se arregló:* Configuré dinámicamente las variables `JAVA_HOME`, `SPARK_HOME`, `PYSPARK_PYTHON` y el `PATH` al inicio de `backend.py` apuntando directo a mi entorno `proyecto_py` (y agregué una validación con `platform.system() == "Windows"` para que no estorbe al subirlo a la nube en Linux).

2. **Caída de los trabajadores de Python (`Python worker exited unexpectedly / crashed`):**
   * *Qué pasó:* La primera vez funcionó con pocos libros, pero al procesar más textos usando una función personalizada (`udf`) de Python y varios hilos (`local[*]`), los procesos de Windows colapsaban por memoria y sockets.
   * *Cómo se arregló:* Eliminé el `udf` de Python y pasé toda la limpieza de texto a funciones nativas de PySpark (`regexp_replace`, `lower`, `split`, `StopWordsRemover`) que corren directo en Java mucho más rápido. Además, fijé `.master("local[1]")` y ajusté la memoria del driver.

3. **Errores de sintaxis e indentación al editar el código:**
   * *Qué pasó:* Al dividir instrucciones largas en varias líneas con barra invertida (`\`) y agregar comentarios al lado, Python lanzó `SyntaxError: unexpected character after line continuation character`, además de algunos desfases de sangría (`IndentationError`) y un salto de línea faltante en Streamlit (`st.rerun()with c2:`).
   * *Cómo se arregló:* Escribí la configuración de `SparkSession` en una sola línea limpia, alineé los bloques a 4 espacios y separé correctamente las columnas de Streamlit.

4. **Preparación para desplegar en Streamlit Cloud:**
   * *Qué pasó:* Los servidores gratuitos de Streamlit corren sobre Linux (sin Java preinstalado) y tienen un límite de 1 GB de RAM.
   * *Cómo se arregló:* Agregué `packages.txt` con `default-jre` para que el servidor instale Java automáticamente, bajé la memoria del driver de Spark a `700m` para no desbordar la RAM gratuita y añadí `.gitignore` para no subir archivos temporales al repositorio.
  
5. **Incompatibilidad de PySpark con Python 3.14 en Streamlit Cloud (`_pickle.PicklingError` / `RecursionError`):**
   * *Qué pasó:* Al subir la app a Streamlit Cloud y presionar el botón para calcular las similitudes, falló con un error de serialización en `cloudpickle` al intentar crear el DataFrame desde una lista de Python (`spark.createDataFrame`), porque el servidor en la nube usaba por defecto **Python 3.14**, versión que `PySpark 3.5.3` todavía no soporta.
   * *Cómo se arregló:* Agregué un archivo `.python-version` en la raíz del repositorio indicando la versión `3.11` (la misma que en mi entorno local) y cambié la lectura de los libros en `backend.py` para usar `spark.read.text()`, dejando que Java/Spark lea los archivos `.txt` directamente del disco sin pasar por el serializador de Python.

6. **Desincronización de nombres de libros (`ValueError: ... is not in list`):**
   * *Qué pasó:* Al leer los archivos con `input_file_name()`, Spark guardaba los títulos codificados como URL (`%20` en vez de espacios, `%3B` en vez de `;`), mientras que los desplegables de Streamlit mostraban el nombre normal del archivo en disco, provocando un error al buscar el índice del libro.
   * *Cómo se arregló:* Decodifiqué los títulos con `urllib.parse.unquote()` antes de guardarlos en `datos_gutenberg.pkl` y conecté los `st.selectbox` de `proyecto.py` directamente a la lista `titulos` del modelo guardado para garantizar que siempre coincidan.


## Link del proyecto
* https://proyectopysparkrecomendacion-frqj3lapmpdkin8o6cfyna.streamlit.app/
