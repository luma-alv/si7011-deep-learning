# Evento 1 · Parte A: respuestas

Respuestas a examen_parte_a.pdf, sesiones S01 y S02.

## 1. Dos corridas

a) En la corrida A se nota un sobreajuste, porque la pérdida del entrenamiento baja de 0.92 a 0.02 mientras que la de validación toca su mínimo cerca de la época 6 y desde ahí sube hasta 0.8, en vez de seguir bajando como la del entrenamiento.

En la corrida B pasa lo contrario, porque el modelo se queda corto: las dos pérdidas bajan juntas desde 2.5 y 2.1 hasta 0.7 sin separarse, pero siguen altas y todavía estaban bajando en la época 30, así que al modelo le faltó tiempo para aprender.

b) Para la A conviene parar el entrenamiento en la época 6, que es donde la validación está en su mejor punto, y sumarle algo de regularización como weight decay, dropout o augmentation. Se sabría que funcionó si la pérdida de validación deja de subir y se acerca a la del entrenamiento.

Para la B conviene subir la tasa de aprendizaje o dejar más épocas, y se sabría que funcionó si las dos curvas bajan más rápido y terminan por debajo de 0.5 antes de la época 30.

## 2. Un cálculo de varianza

a) Cada capa multiplica la varianza por n_in · Var(W) · 1/2, y con los datos del examen eso es 400 · 0.0025 · 1/2 = 0.5, así que en cada capa la varianza queda a la mitad de lo que entró.

b) Si eso pasa en 10 capas seguidas, la varianza se multiplica diez veces por 0.5 y la desviación estándar por 0.5^5 = 1/32, o sea que al final queda en un 3 % de la que tenía al principio.

c) Para que la varianza no cambie hay que usar σ = raíz de 2/400 = 0.0707, que es la inicialización He, y el 2 está ahí para compensar que ReLU apaga la mitad de las salidas.

## 3. Tres inicializaciones

a) La I es la inicialización He, porque la desviación de las activaciones se mantiene cerca de 1 en las 15 capas y el gradiente se queda entre 4 y 8 en todas.

La II es la de PyTorch por defecto, porque la desviación cae de 0.33 a 0.02 en las primeras 5 capas y ya no se recupera, y el gradiente de esas primeras capas es de apenas 1e-5.

La III es Xavier, porque la desviación baja de forma pareja, casi ×0.7 en cada capa, hasta llegar a 0.006 en la última, ya que con ReLU deja la varianza a la mitad en cada paso.

b) Conviene entrenar la I, porque en la II las primeras capas casi no se mueven con un gradiente de 1e-5, y en la III reciben unas 400 veces menos gradiente que en la I, así que aprenderían muy lento.

## 4. La pérdida inicial

Con 7 clases balanceadas, un modelo sin entrenar que reparte la probabilidad por igual debería empezar con una pérdida de ln 7, que es más o menos 1.95.

a) 1.95 está bien, porque es justo lo esperado y quiere decir que el modelo arranca sin preferencias.

b) 38.2 está mal, porque es como 20 veces lo esperado y eso significa salidas enormes, así que lo más probable son pesos iniciales demasiado grandes o datos sin estandarizar.

c) 0.03 está mal, porque un modelo recién creado no puede acertar tanto, así que lo más probable es una fuga, como la etiqueta metida entre las entradas o la validación mezclada con el entrenamiento, o un error al calcular la pérdida.

## 5. Tamaño del lote

a) Los lotes de 16 los usa la corrida Q, y se nota por dos cosas. Su pérdida por mini-lote salta mucho, entre 0.1 y 1.5, porque cada gradiente sale de solo 16 ejemplos, y su curva tiene miles de puntos frente a unas decenas en la P, porque da muchos más pasos por época, lo que explica que cada época le tome 0.82 s contra 0.14 s.

b) Con la regla lineal la tasa de aprendizaje debería subir ×64, de 0.05 a unos 3.2, aunque en la práctica conviene probar algo menor, como ×8, si con 3.2 se vuelve inestable.

El warmup ayuda porque al inicio los gradientes son grandes y desordenados, así que se arranca con una tasa pequeña que sube poco a poco para que el entrenamiento no se descontrole.

## 6. Profundidad y weight decay

a) No es correcto, porque la red de 40 capas no se sobreajusta: al final su entrenamiento, con 0.53, y su validación, con 0.58, están juntas y las dos bajan, y el pico de 1.3 en la época 3 se recuperó.

Quien muestra un sobreajuste incipiente es la de 6 capas, donde la validación sube de 0.38 a 0.43 mientras que el entrenamiento baja a 0.24. Meterle Dropout a una red que se queda corta solo la empeoraría, así que lo que habría que cambiar es lo que ayuda a entrenar mejor: conexiones residuales, normalización, inicialización He, una tasa menor con warmup y más épocas.

b) Con Adam y weight_decay = λ, el término λ·θ se suma al gradiente y pasa por la normalización de Adam, y por eso su efecto cambia de un parámetro a otro.

AdamW aplica el decaimiento directo sobre los pesos y aparte del paso de Adam, así que la regularización queda pareja y se pueden ajustar η y λ por separado, y por eso se prefiere.
