# Evento 3 · Parte A: respuestas

Respuestas a examen_parte_a.pdf, sesiones S05 y S06.

## 1. Partir una serie de tiempo

a) Con la partición barajada la validación promete una mejora de 0.14 °C, de 2.44 a 2.30, pero en prueba el MLP solo mejora 0.05 °C, de 2.62 a 2.57.

Con la partición por tiempo la validación habría dicho que el MLP es peor que la línea base, 2.50 contra 2.44, y la prueba lo confirma con 2.67 contra 2.62.

b) Porque las ventanas se solapan y dos seguidas comparten 119 de sus 120 horas, así que al barajar quedan ventanas vecinas una en entrenamiento y otra en validación, y el modelo ya vio casi los mismos datos y hasta los valores que debe predecir. No se repite ninguna ventana completa, pero sí las horas.

c) Con la media del bloque de entrenamiento, 8.82 °C, porque usar la de toda la serie, 9.44 °C, le pasaría al preprocesamiento información de validación y de prueba, es decir del futuro, que en producción no se conoce.

## 2. El gradiente a lo largo de la ventana

a) La RNN simple es el modelo B, la curva roja. Su gradiente cae de 1e-4 en la última hora a 1e-14 a las 60 horas y a menos de 1e-24 pasadas las 105, mientras que A y C se quedan entre 1e-7 y 1e-4 en toda la ventana.

Esa forma aparece porque al retroceder en el tiempo el gradiente se multiplica en cada hora por algo menor que 1, y eso lo desvanece de forma exponencial, que en escala logarítmica se ve como una recta.

b) La celda de la LSTM tiene un estado que se actualiza sumando y está controlado por las puertas de olvido, entrada y salida. El gradiente viaja por ese estado multiplicado solo por la puerta de olvido, que está cerca de 1, sin pasar por una matriz y una no linealidad en cada paso.

c) Que la RNN no usa las horas lejanas. Como su gradiente allí es casi 0, alargar la ventana de 24 a 120 horas no le aporta nada y el MAE es 2.33 en los dos casos.

La LSTM casi no gana, con 2.32, y la GRU tampoco, con 2.30, porque para predecir la temperatura a 24 horas lo que importa son las horas recientes y el ciclo diario, y la línea base ya es fuerte, con 2.44. Guardar el gradiente de las horas lejanas aporta poco.

## 3. Barajar las palabras

a) Y es la bolsa de embeddings, porque su exactitud no cambia al barajar, 0.854 y 0.854, mientras que X baja de 0.841 a 0.796 y Z de 0.826 a 0.807. Es exacto porque promediar vectores no depende del orden, así que el clasificador recibe literalmente la misma entrada.

b) Que para el sentimiento en IMDB el orden aporta poco. La bolsa, que lo ignora, es la mejor con 0.854 contra 0.841 y 0.826, y los otros pierden solo entre 2 y 5 puntos al barajar. Las palabras sueltas bastan para casi todo, y el orden ayuda en casos como la negación.

c) Los vectores de GloVe se entrenaron para capturar qué palabras aparecen juntas en general, y «bueno» y «malo» aparecen en contextos parecidos, así que quedan cerca. Con los vectores congelados, el clasificador solo puede combinarlos como vienen y saca 0.753.

Al ajustarlos a IMDB se mueven para separar las palabras positivas de las negativas y para incluir el vocabulario de reseñas, y ahí llega a 0.859.

## 4. El cuello de botella del seq2seq

a) Sin atención, el decoder recibe un solo vector, el último estado oculto del encoder, de tamaño d, que tiene que resumir toda la frase. Con d = 24 no cabe la fecha completa y acierta 0.004, y con d = 96 sí cabe y acierta 1.000.

b) En la frase el día y el mes van al principio, «el primero de mayo», y el año al final, «2 0 2 6». Como el último estado recuerda mejor lo más reciente, lo del principio se va olvidando: el mes queda en 0.76 y 0.15 y el día en 0.32 y 0.09, mientras que el año se conserva en 1.00 y 0.98.

c) Con atención el decoder puede leer todos los estados del encoder y en cada paso elige, con unos pesos α, la posición que necesita, como el día o el mes, sin depender de un solo vector. Por eso funciona con d = 24 y con solo 16 220 − 14 204 = 2 016 parámetros más.

## 5. Máscaras y posiciones

a) P es causal más relleno, porque el mapa es triangular, cada token solo ve los anteriores, «me» tiene 1.00 en sí mismo y 0.00 hacia delante, y las columnas PAD valen 0.

Q no tiene máscara, así que todas las posiciones reciben peso, incluidos los PAD, y por ejemplo «banco» pone 0.31 en uno.

R solo tiene la máscara de relleno, por lo que las columnas PAD valen 0.00 pero cada token ve a todos los demás, también a los que vienen después, y el mapa no es triangular.

b) Que los tokens miran a PAD, que no significa nada, y entonces se mezcla información de relleno en las representaciones y el resultado para una misma frase cambia según cuánto relleno le toque en el lote.

c) Sin posición, la autoatención no distingue el orden. Si se reordenan las palabras solo se reordenan las salidas, con una diferencia de 9e-8 que es ruido numérico, mientras que con embeddings de posición cada token lleva su lugar y reordenar cambia las salidas en 0.23.

Sin posición, «el perro mordió al hombre» y «el hombre mordió al perro» serían la misma bolsa de palabras y el modelo no sabría quién muerde a quién.

## 6. El Transformer de las fechas y su costo

a) «mayo» es un token con significado propio que no depende de dónde esté, por eso el mes nunca falla, mientras que los dígitos sueltos «2 0 2 6» solo se distinguen por su orden.

Sin posición el modelo ve la bolsa {2, 0, 2, 6} y no sabe cuál es la decena y cuál la unidad, y acierta 0.72 y 0.67. Las dos primeras cifras, el 20, casi siempre son iguales y acierta 0.99.

b) La matriz de atención es T×T, así que al duplicar T la memoria se multiplica por 4, y pasa de 0.25 a 1, 4, 16 y 64 MB. Con T = 4 096 ocuparía 64 · 4 = 256 MB.

c) Cada matriz, con sesgo, tiene 64·64 + 64 = 4 160 parámetros y las cuatro suman 16 640. No cambia con T porque los parámetros no dependen de la longitud de la secuencia. Lo que crece con T es la memoria y el cálculo de la atención.

## 7. La pérdida del ajuste supervisado

a) Entran en J solo las barras de respuesta y fin, las naranjas, porque es lo que el modelo debe aprender a escribir. La plantilla, en gris, y la pregunta, en azul, son la entrada que ya se da al usar el modelo y no hay que aprender a predecirla.

Por eso el SFT optimiza 2.82, el promedio de las barras que cuentan, y no 3.36.

b) La perplejidad pasa de e^2.060 ≈ 7.8 a e^1.903 ≈ 6.7. Se puede leer como el número de opciones entre las que el modelo duda en cada paso, que baja de unas 7.8 a unas 6.7 por token.

c) Aprendió el formato de la conversación, o sea a responder con la forma de la plantilla y a detenerse con el fin de turno, de 2 a 9 de 12 preguntas. No aprendió conocimiento ni a acertar: «Ballena: aves» imita una respuesta corta sin hechos. En 250 pasos el SFT enseña estilo y comportamiento, no hechos.

d) No, porque J es el error por token y depende del tokenizador. Otro tokenizador parte el mismo texto en otra cantidad de tokens y de otra forma, así que no miden lo mismo, y habría que comparar por carácter o por byte.

## 8. Elegir cómo usar un modelo preentrenado

a) El preentrenamiento. DistilBERT ya trae el conocimiento del lenguaje aprendido de enormes cantidades de texto y LoRA solo lo adapta, con 740 mil parámetros y 0.891, mientras que la LSTM entrena 4.2 millones de parámetros desde cero con solo 2 000 reseñas y saca 0.778.

b) Porque el vector CLS de un modelo preentrenado sin adaptar no está afinado para el sentimiento y la sonda tiene solo 769 parámetros para aprovecharlo. Los modelos ajustados, con 0.886 y 0.891, modifican sus capas internas para la tarea y el dominio, algo que el congelado no puede hacer y por eso saca 0.801.

c) Elegiría LoRA, con un adaptador por tarea sobre el mismo backbone congelado, porque el modelo base se carga una sola vez en la GPU de 16 GB y cada adaptador pesa unos pocos MB.

Cambiaría tres cosas:

1. Usar un modelo preentrenado en español o multilingüe, porque el DistilBERT en inglés no sirve para notas en español.
2. Como son solo 800 notas, usar validación cruzada y separar por paciente para evitar fugas, midiendo con F1 macro e informando la incertidumbre.
3. Procesar los datos de forma local, ya que son datos clínicos.

Como línea base pondría una sonda logística sobre el modelo congelado y también TF-IDF con regresión logística, para ver cuánto ganan de verdad los adaptadores.
