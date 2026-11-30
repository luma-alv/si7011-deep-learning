# Evento 1 · Parte A: respuestas

Respuestas a examen_parte_a.pdf, sesiones S01 y S02.

## 1. Dos corridas

a) La corrida A se sobreajusta, porque la pérdida de entrenamiento baja de 0.92 a 0.02 mientras la de validación toca su mínimo en 0.45, cerca de la época 6, y después sube hasta 0.8 en la época 30.

La corrida B se queda corta. Entrenamiento y validación bajan juntas, de 2.5 y 2.1 hasta 0.7, sin separarse, pero la pérdida sigue alta y todavía estaba bajando en la época 30, así que al modelo le faltó tiempo para aprender.

b) Para A pararía el entrenamiento en el mínimo de validación, hacia la época 6, y le agregaría regularización con weight decay, dropout o augmentation. Sabría que funcionó si la pérdida de validación deja de subir y se acerca a la de entrenamiento.

Para B subiría la tasa de aprendizaje, dejaría más épocas o usaría un modelo más grande. Sabría que funcionó si las dos curvas bajan más rápido y terminan por debajo de 0.5 antes de la época 30.

## 2. Un cálculo de varianza

a) El factor por capa es n_in · Var(W) · 1/2, que con estos números da 400 · 0.0025 · 1/2 = 0.5, así que la varianza se reduce a la mitad en cada capa.

b) Tras 10 capas la varianza queda multiplicada por 0.5^10 y la desviación estándar por 0.5^5 = 1/32, que son unos 0.031, es decir, cerca del 3 % de la inicial.

c) σ = raíz de 2/400 = 0.0707, que es la inicialización He, también llamada Kaiming. El 2 está para compensar que ReLU apaga la mitad de las salidas.

## 3. Tres inicializaciones

a) I es He, porque la desviación estándar de las activaciones se mantiene cerca de 1 en las 15 capas y el gradiente está entre 4 y 8 en todas.

II es la de PyTorch por defecto: la desviación cae de 0.33 a 0.02 en las primeras 5 capas y ahí se queda, y el gradiente en las primeras capas es de apenas 1e-5.

III es Xavier: la desviación baja de forma pareja, de 0.7 en la capa 1 a 0.006 en la 15, más o menos ×0.7 por capa, porque con ReLU deja la varianza en la mitad en cada paso.

b) Entrenaría I, ya que en II las primeras capas reciben gradientes de 1e-5 y casi no se mueven, y en III reciben 1e-2, unas 400 veces menos que en I, por lo que aprenderían muy lento.

## 4. La pérdida inicial

Con 7 clases balanceadas, un modelo sin entrenar que da la misma probabilidad a todas tiene una pérdida de ln 7, más o menos 1.95.

a) 1.95 está bien, porque es justo ese valor y significa que el modelo parte sin preferencias.

b) 38.2 está mal. Es unas 20 veces ln 7, lo que indica salidas enormes, y sospecho pesos iniciales demasiado grandes o datos sin estandarizar.

c) 0.03 está mal, porque un modelo sin entrenar no puede ser tan bueno. Sospecho una fuga, ya sea la etiqueta metida entre las entradas o validación mezclada con entrenamiento, o un error al calcular la pérdida.

## 5. Tamaño del lote

a) Usa lotes de 16 la corrida Q, porque su pérdida por mini-lote es muy ruidosa, salta entre 0.1 y 1.5, ya que cada gradiente sale de solo 16 ejemplos. Además hace muchos más pasos por época, con miles de puntos en su curva frente a unas decenas en la de P, lo que explica que cada época tarde 0.82 s contra 0.14 s.

b) Subiría la tasa de aprendizaje con la regla lineal, que da ×64, o sea de 0.05 a unos 3.2, aunque en la práctica algo menos, por ejemplo ×8, si con 3.2 no es estable.

El warmup sirve para subir la tasa poco a poco al inicio y que no se descontrole cuando los gradientes son grandes y desordenados. En la figura el primer paso llega a 4.

## 6. Profundidad y weight decay

a) No estoy de acuerdo, porque la red de 40 capas no se sobreajusta. Al final el entrenamiento, con 0.53, y la validación, con 0.58, están juntas y las dos bajan, y el pico de 1.3 en validación en la época 3 se recuperó.

La que muestra un sobreajuste incipiente es la de 6 capas, donde la validación sube de 0.38 a 0.43 mientras el entrenamiento baja a 0.24. Agregar Dropout a una red que se queda corta solo la empeoraría, así que cambiaría lo que ayuda a entrenar mejor: conexiones residuales, normalización, inicialización He, una tasa menor con warmup y más épocas.

b) Con Adam y weight_decay = λ, el término λ·θ se suma al gradiente como una penalización L2 y pasa por la normalización de Adam, por lo que su efecto cambia según el parámetro.

AdamW lo aplica directo sobre los pesos, aparte del paso de Adam, de modo que la regularización es pareja y se pueden ajustar η y λ por separado. Por eso se prefiere.
