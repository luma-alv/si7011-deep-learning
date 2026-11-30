# Evento 3 · Parte A: respuestas

Respuestas a `examen_parte_a.pdf` (S05–S06). Cada literal va en una o dos frases, con números leídos de las figuras y tablas.

## 1. Partir una serie de tiempo

**a)** Con la partición barajada, la validación promete una mejora de 0.14 °C (2.44 → 2.30), pero en prueba el MLP solo mejora **0.05 °C** (2.62 → 2.57). Con la partición en el tiempo, la validación habría dicho que el MLP es **peor** que la línea base (2.50 frente a 2.44, −0.06 °C), y la prueba lo confirma (2.67 frente a 2.62).

**b)** Porque las ventanas se solapan: dos ventanas consecutivas comparten 119 de sus 120 horas, así que al barajar, ventanas vecinas caen en entrenamiento y en validación y el modelo ya vio casi los mismos datos (y los valores a predecir) que luego se le piden. No se repite ninguna ventana, pero sí las horas.

**c)** Con la media del **bloque de entrenamiento (8.82 °C)**. Usar la de toda la serie (9.44 °C) filtraría información de validación y de prueba (el futuro) al preprocesamiento, que en producción no se conoce.

## 2. El gradiente a lo largo de la ventana

**a)** La RNN simple es el **modelo B** (la curva roja): su gradiente cae de ≈10⁻⁴ en la última hora a ≈10⁻¹⁴ a las 60 h y por debajo de 10⁻²⁴ pasadas las 105 h, mientras que A y C se mantienen entre ≈10⁻⁷ y ≈10⁻⁴ en toda la ventana. La forma viene de que la retropropagación en el tiempo multiplica el gradiente por un factor menor que 1 en cada hora (peso recurrente y derivada de tanh), lo que da un **desvanecimiento exponencial** (una recta en escala logarítmica).

**b)** La celda de la LSTM tiene un **estado de celda** que se actualiza de forma aditiva, cₜ = fₜ⊙cₜ₋₁ + iₜ⊙g̃ₜ, con **puertas** (olvido, entrada, salida): el gradiente viaja por cₜ multiplicado solo por la puerta de olvido (≈ 1), sin pasar por una matriz y una no linealidad en cada paso.

**c)** Que la RNN no usa las horas lejanas: como su gradiente allí es ≈ 0, alargar la ventana de 24 a 120 h no le da información (MAE 2.33 en ambos casos). La LSTM casi no le gana (2.32; la GRU 2.30) porque en esta tarea lo que predice la temperatura a 24 h está en las horas recientes y en el ciclo diario, y la línea base ya es fuerte (2.44); conservar el gradiente de horas lejanas aporta poco a la predicción.

## 3. Barajar las palabras

**a)** **Modelo Y = bolsa de embeddings:** su exactitud no cambia al barajar (0.854 → 0.854), mientras que X baja de 0.841 a 0.796 y Z de 0.826 a 0.807. Es exacto porque el promedio de los vectores es **invariante a la permutación** (la suma es conmutativa), así que la entrada del clasificador es literalmente la misma.

**b)** Que para el sentimiento en IMDB el orden aporta poco: la bolsa, que ignora el orden, es la mejor (0.854, frente a 0.841 y 0.826 de los modelos que lo usan), y los otros solo pierden 2–5 puntos al barajar. Las palabras sueltas bastan para casi todo; el orden solo ayuda en casos como la negación.

**c)** Los vectores de GloVe se entrenaron para capturar co-ocurrencia general, donde «bueno» y «malo» aparecen en contextos parecidos y quedan cerca. Congelados, el clasificador solo puede combinarlos tal cual (0.753); ajustados a IMDB, los vectores se mueven para separar las palabras positivas de las negativas y para incluir el vocabulario de reseñas (0.859).

## 4. El cuello de botella del seq2seq

**a)** Sin atención, el decoder recibe **un solo vector**, el último estado oculto del encoder (de tamaño d), que resume toda la frase. Con d = 24 no cabe la fecha completa (exacta 0.004), con d = 96 sí (1.000).

**b)** En la frase el día y el mes van **al principio** («el primero de mayo…») y el año **al final** («…2 0 2 6»). El último estado recuerda mejor lo reciente, y lo del principio se va olvidando (mes 0.76 / 0.15, día 0.32 / 0.09), mientras que el año se conserva (1.00 / 0.98).

**c)** Con atención, el decoder puede **leer todos los estados del encoder** y en cada paso de salida elige con pesos α la posición relevante (el día, el mes), en lugar de depender de un único vector. Por eso funciona con d = 24, con solo 16 220 − 14 204 = 2 016 parámetros más.

## 5. Máscaras y posiciones

**a)** **P = causal + relleno:** el mapa es triangular (cada token solo ve los anteriores; «me» tiene 1.00 en sí mismo y 0.00 hacia delante) y las columnas [PAD] valen 0. **Q = ninguna:** todas las posiciones reciben peso, incluidas las [PAD] (p. ej. «banco» pone 0.31 en un [PAD]). **R = solo relleno:** las columnas [PAD] valen 0.00 pero cada token ve a todos los demás, también a los posteriores (no es triangular).

**b)** Que los tokens atienden a [PAD], que no tiene significado: se mezcla información de relleno en las representaciones, y el resultado de una misma frase cambia según cuánto relleno le toque en el lote.

**c)** Sin posición, la autoatención es **equivariante a permutaciones**: reordenar las palabras solo reordena las salidas (diferencia de 9·10⁻⁸, ruido numérico). Con embeddings de posición, cada token lleva su lugar y reordenar cambia las salidas (diferencia 0.23). Sin posición, «el perro mordió al hombre» y «el hombre mordió al perro» serían la misma bolsa de palabras y el modelo no podría saber quién muerde a quién.

## 6. El Transformer de las fechas y su costo

**a)** «mayo» es un token con significado propio, que no depende de dónde esté, por eso el mes nunca falla. Los dígitos sueltos «2 0 2 6» solo se distinguen por su **orden**: sin posición el modelo ve la bolsa {2, 0, 2, 6} y no sabe cuál es la decena y cuál la unidad (0.72 y 0.67), mientras que las dos primeras cifras (20) casi siempre son iguales (0.99).

**b)** La matriz de atención es T × T, así que al duplicar T la memoria crece por un factor de **4** (0.25 → 1 → 4 → 16 → 64 MB). Con T = 4 096 ocuparía 64 · 4 = **256 MB**.

**c)** Cada matriz (con sesgo) tiene 64·64 + 64 = **4 160** parámetros, y las cuatro suman **16 640**. **No cambia con T**: los parámetros no dependen de la longitud de la secuencia (lo que crece con T es la memoria y el cómputo de la atención).

## 7. La pérdida del ajuste supervisado

**a)** Entran en J solo las barras de **respuesta y fin** (las naranjas, incluido `<fin>`), porque es lo que el modelo debe aprender a escribir; la plantilla (gris) y la pregunta (azul) son la entrada, que se da en inferencia, y no hay que aprender a predecirlas. El SFT optimiza **2.82** (el promedio de las que cuentan), no 3.36.

**b)** Perplejidad: e^2.060 ≈ **7.8** pasa a e^1.903 ≈ **6.7**. Es el número efectivo de tokens entre los que el modelo duda en cada paso: pasa de dudar entre ≈7.8 opciones por token a ≈6.7.

**c)** Aprendió el **formato** de la conversación: a responder con la forma de la plantilla y a **detenerse** con el fin de turno (de 2 a 9 de 12 preguntas). No aprendió **conocimiento ni a ser correcto**: «Ballena: aves» imita una forma de respuesta corta sin hechos. En 250 pasos el SFT enseña el estilo y el comportamiento, no hechos.

**d)** **No.** J es la NLL por token y depende del tokenizador: otro tokenizador parte el mismo texto en otro número de tokens y de otra manera, así que las nats por token no miden lo mismo (habría que comparar por carácter o por byte).

## 8. Elegir cómo usar un modelo preentrenado

**a)** El **preentrenamiento**: DistilBERT ya trae conocimiento del lenguaje aprendido de enormes corpus y LoRA solo lo adapta (740 mil parámetros, 0.891), mientras que la LSTM entrena 4.2 M de parámetros desde cero con solo 2 000 reseñas (0.778).

**b)** Porque el vector `[CLS]` de un modelo preentrenado sin adaptar no está afinado para el sentimiento, y la sonda tiene solo 769 parámetros para usarlo; los modelos ajustados (0.886 y 0.891) modifican sus capas internas para la tarea y el dominio, y el congelado no (0.801).

**c)** Elegiría **LoRA**, un adaptador por tarea sobre un mismo backbone congelado: se carga el modelo base una vez en la GPU de 16 GB y cada adaptador pesa unos MB. Cambiaría: (1) un modelo preentrenado en **español** o multilingüe (el DistilBERT en inglés no sirve para notas en español); (2) con solo 800 notas, validación cruzada y particiones por paciente para evitar fugas, con la métrica adecuada (F1 macro) y su incertidumbre; (3) datos clínicos: procesarlos de forma local. Línea base: una **sonda logística sobre el modelo congelado** (y TF-IDF con regresión logística), para ver cuánto ganan realmente los adaptadores.
