# Evento 3 · Parte A: respuestas

Respuestas a examen_parte_a.pdf (S05–S06).

## 1. Partir una serie de tiempo

a) Con la partición barajada, la validación promete una mejora de 0.14 °C (de 2.44 a 2.30), pero en prueba el MLP solo mejora 0.05 °C (de 2.62 a 2.57).

Con la partición por tiempo, la validación habría dicho que el MLP es peor que la línea base (2.50 contra 2.44, o sea −0.06 °C), y la prueba lo confirma (2.67 contra 2.62).

b) Porque las ventanas se solapan: dos ventanas seguidas comparten 119 de sus 120 horas. Al barajar, ventanas vecinas caen una en entrenamiento y otra en validación, y el modelo ya vio casi los mismos datos (y los valores que debe predecir). No se repite ninguna ventana completa, pero sí las horas.

c) Con la media del bloque de entrenamiento (8.82 °C). Usar la de toda la serie (9.44 °C) filtraría información de validación y de prueba, es decir del futuro, a la preparación de los datos, y en producción eso no se conoce.

## 2. El gradiente a lo largo de la ventana

a) La RNN simple es el modelo B (la curva roja). Su gradiente cae de 1e-4 en la última hora a 1e-14 a las 60 horas, y queda por debajo de 1e-24 pasadas las 105 horas. A y C se quedan entre 1e-7 y 1e-4 en toda la ventana.

La forma viene de que, al retroceder en el tiempo, el gradiente se multiplica en cada hora por algo menor que 1 (el peso recurrente y la derivada de tanh). Por eso se desvanece de forma exponencial, que en escala logarítmica se ve como una recta.

b) La celda de la LSTM tiene un estado de celda que se actualiza sumando: c_t = f_t · c_(t-1) + i_t · g_t, controlado por puertas (olvido, entrada y salida). El gradiente viaja por c_t multiplicado solo por la puerta de olvido (cerca de 1), sin pasar por una matriz y una no linealidad en cada paso.

c) Que la RNN no usa las horas lejanas: como su gradiente allí es casi 0, alargar la ventana de 24 a 120 horas no le aporta nada (MAE 2.33 en los dos casos).

La LSTM casi no gana (2.32, y la GRU 2.30). Para predecir la temperatura a 24 horas lo importante está en las horas recientes y en el ciclo diario, y la línea base ya es fuerte (2.44). Guardar el gradiente de horas lejanas aporta poco.

## 3. Barajar las palabras

a) Y es la bolsa de embeddings: su exactitud no cambia al barajar (0.854 y 0.854), mientras que X baja de 0.841 a 0.796 y Z de 0.826 a 0.807.

Es exacto porque promediar vectores no depende del orden (la suma da lo mismo en cualquier orden), así que el clasificador recibe literalmente la misma entrada.

b) Que para el sentimiento en IMDB el orden aporta poco. La bolsa, que ignora el orden, es la mejor (0.854, contra 0.841 y 0.826), y los otros pierden solo entre 2 y 5 puntos al barajar. Las palabras sueltas bastan para casi todo; el orden ayuda en casos como la negación.

c) Los vectores de GloVe se entrenaron para capturar qué palabras aparecen juntas en general, y «bueno» y «malo» aparecen en contextos parecidos, así que quedan cerca. Congelados, el clasificador solo puede combinarlos como vienen (0.753).

Al ajustarlos a IMDB, los vectores se mueven para separar las palabras positivas de las negativas y para incluir el vocabulario de reseñas (0.859).

## 4. El cuello de botella del seq2seq

a) Sin atención, el decoder recibe un solo vector: el último estado oculto del encoder (de tamaño d), que resume toda la frase. Con d = 24 no cabe la fecha completa (exacta 0.004). Con d = 96 sí (1.000).

b) En la frase, el día y el mes van al principio («el primero de mayo…») y el año al final («…2 0 2 6»). El último estado recuerda mejor lo reciente, y lo del principio se va olvidando (mes 0.76 y 0.15, día 0.32 y 0.09), mientras que el año se conserva (1.00 y 0.98).

c) Con atención, el decoder puede leer todos los estados del encoder y en cada paso de la salida elige, con unos pesos α, la posición que necesita (el día, el mes), en vez de depender de un solo vector. Por eso funciona con d = 24, con solo 16 220 − 14 204 = 2 016 parámetros más.

## 5. Máscaras y posiciones

a) P es causal más relleno: el mapa es triangular (cada token solo ve los anteriores; «me» tiene 1.00 en sí mismo y 0.00 hacia delante) y las columnas [PAD] valen 0.

Q no tiene máscara: todas las posiciones reciben peso, incluidos los [PAD] (por ejemplo, «banco» pone 0.31 en un [PAD]).

R solo tiene la máscara de relleno: las columnas [PAD] valen 0.00, pero cada token ve a todos los demás, también a los que vienen después (no es triangular).

b) Que los tokens miran a [PAD], que no significa nada. Se mezcla información de relleno en las representaciones, y el resultado para una misma frase cambia según cuánto relleno le toque en el lote.

c) Sin posición, la autoatención no distingue el orden: si se reordenan las palabras, solo se reordenan las salidas (diferencia de 9e-8, que es ruido numérico). Con embeddings de posición cada token lleva su lugar, y reordenar cambia las salidas (diferencia 0.23).

Sin posición, «el perro mordió al hombre» y «el hombre mordió al perro» serían la misma bolsa de palabras, y el modelo no sabría quién muerde a quién.

## 6. El Transformer de las fechas y su costo

a) «mayo» es un token con significado propio, que no depende de dónde esté, por eso el mes nunca falla.

Los dígitos sueltos «2 0 2 6» solo se distinguen por su orden. Sin posición, el modelo ve la bolsa {2, 0, 2, 6} y no sabe cuál es la decena y cuál la unidad (0.72 y 0.67). Las dos primeras cifras (20) casi siempre son iguales (0.99).

b) La matriz de atención es T×T, así que al duplicar T la memoria se multiplica por 4 (0.25, 1, 4, 16 y 64 MB). Con T = 4 096 ocuparía 64 · 4 = 256 MB.

c) Cada matriz (con sesgo) tiene 64·64 + 64 = 4 160 parámetros, y las cuatro suman 16 640. No cambia con T: los parámetros no dependen de la longitud de la secuencia. Lo que crece con T es la memoria y el cálculo de la atención.

## 7. La pérdida del ajuste supervisado

a) Entran en J solo las barras de respuesta y fin (las naranjas, incluido el token de fin), porque es lo que el modelo debe aprender a escribir. La plantilla (gris) y la pregunta (azul) son la entrada, que ya se da cuando se usa el modelo, y no hay que aprender a predecirlas.

El SFT optimiza 2.82 (el promedio de las que cuentan), no 3.36.

b) La perplejidad pasa de e^2.060 ≈ 7.8 a e^1.903 ≈ 6.7. Se puede leer como el número de opciones entre las que el modelo duda en cada paso: pasa de dudar entre unas 7.8 a unas 6.7 por token.

c) Aprendió el formato de la conversación: a responder con la forma de la plantilla y a detenerse con el fin de turno (de 2 a 9 de 12 preguntas). No aprendió conocimiento ni a acertar: «Ballena: aves» imita una respuesta corta, pero sin hechos.

En 250 pasos el SFT enseña estilo y comportamiento, no hechos.

d) No. J es el error por token y depende del tokenizador. Otro tokenizador parte el mismo texto en otra cantidad de tokens y de otra forma, así que no miden lo mismo (habría que comparar por carácter o por byte).

## 8. Elegir cómo usar un modelo preentrenado

a) El preentrenamiento. DistilBERT ya trae conocimiento del lenguaje aprendido de enormes cantidades de texto, y LoRA solo lo adapta (740 mil parámetros, 0.891). La LSTM entrena 4.2 millones de parámetros desde cero con solo 2 000 reseñas (0.778).

b) Porque el vector [CLS] de un modelo preentrenado sin adaptar no está afinado para el sentimiento, y la sonda tiene solo 769 parámetros para aprovecharlo. Los modelos ajustados (0.886 y 0.891) modifican sus capas internas para la tarea y el dominio. El congelado no (0.801).

c) Elegiría LoRA: un adaptador por tarea sobre el mismo backbone congelado. El modelo base se carga una sola vez en la GPU de 16 GB y cada adaptador pesa unos pocos MB.

Cambiaría tres cosas:

1. Usar un modelo preentrenado en español o multilingüe, porque el DistilBERT en inglés no sirve para notas en español.
2. Con solo 800 notas, usar validación cruzada y separar por paciente para evitar fugas, con una métrica adecuada (F1 macro) y su incertidumbre.
3. Como son datos clínicos, procesarlos de forma local.

Como línea base pondría una sonda logística sobre el modelo congelado (y TF-IDF con regresión logística), para ver cuánto ganan de verdad los adaptadores.
