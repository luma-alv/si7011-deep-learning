# Evento 1 · Parte A: respuestas

Respuestas a examen_parte_a.pdf (S01–S02).

## 1. Dos corridas

a) Corrida A: se está sobreajustando. La pérdida de entrenamiento baja de 0.92 a 0.02, pero la de validación toca su mínimo (0.45, cerca de la época 6) y después sube hasta 0.8 en la época 30. El modelo se está aprendiendo los datos de entrenamiento de memoria.

Corrida B: se queda corta (subajuste). Entrenamiento y validación bajan juntas, de 2.5 y 2.1 hasta 0.7, sin diferencia entre ellas, pero la pérdida sigue alta y todavía baja en la época 30. Le falta aprender más.

b) Para A: parar el entrenamiento en el mínimo de validación (época 6) y regularizar más, con weight decay, dropout o augmentation. Funcionó si la pérdida de validación deja de subir y se acerca a la de entrenamiento.

Para B: subir la tasa de aprendizaje, entrenar más épocas o usar un modelo más grande. Funcionó si las dos curvas bajan más rápido y llegan a menos de 0.5 antes de la época 30.

## 2. Un cálculo de varianza

a) El factor por capa es n_in · Var(W) · 1/2 = 400 · 0.05² · 1/2 = 400 · 0.0025 · 1/2 = 0.5. La varianza se reduce a la mitad en cada capa.

b) Después de 10 capas la varianza queda multiplicada por 0.5^10, así que la desviación estándar queda multiplicada por 0.5^5 = 1/32, unos 0.031. Es más o menos el 3 % de la inicial.

c) σ = raíz de (2/400) = 0.0707. Es la inicialización He (o Kaiming). El 2 compensa que ReLU apaga la mitad de las salidas.

## 3. Tres inicializaciones

a) I es He: la desviación estándar de las activaciones se mantiene cerca de 1 (entre 0.8 y 1.2) en las 15 capas, y el gradiente está entre 4 y 8 en todas.

II es la de PyTorch por defecto: la desviación cae de 0.33 a 0.02 en las primeras 5 capas y ahí se queda. El gradiente en las primeras capas es de apenas 1e-5.

III es Xavier: la desviación baja de forma pareja, de 0.7 en la capa 1 a 0.006 en la 15 (más o menos ×0.7 por capa). Con ReLU, Xavier deja la varianza en la mitad en cada capa.

b) Entrenaría I (He). En II las primeras capas reciben gradientes de 1e-5 y casi no se mueven. En III reciben 1e-2, unas 400 veces menos que en I, así que aprenden muy lento.

## 4. La pérdida inicial

Con 7 clases balanceadas, un modelo sin entrenar que da la misma probabilidad a todas tiene pérdida ln 7, que es más o menos 1.95.

a) 1.95: está bien. Es justo ln 7, el modelo parte sin preferencias.

b) 38.2: está mal. Es unas 20 veces ln 7, o sea que las salidas son enormes. Sospecho una inicialización con pesos muy grandes o datos sin estandarizar.

c) 0.03: está mal. Un modelo sin entrenar no puede ser tan bueno. Sospecho una fuga (la etiqueta metida entre las entradas, o validación mezclada con entrenamiento) o un error al calcular la pérdida.

## 5. Tamaño del lote

a) Usa lotes de 16 la corrida Q, por dos razones. Primero, su pérdida por mini-lote es muy ruidosa (salta entre 0.1 y 1.5) porque cada gradiente sale de solo 16 ejemplos, mientras que la de P es suave. Segundo, da muchos más pasos por época (su curva tiene miles de puntos y la de P unas decenas), y por eso cada época tarda más: 0.82 s contra 0.14 s.

b) Subiría la tasa de aprendizaje con la regla lineal: ×(1024/16) = ×64, o sea de 0.05 a unos 3.2. En la práctica algo menos, por ejemplo ×8 (la raíz de 64), si con 3.2 no es estable.

El warmup sube la tasa poco a poco al inicio para que no se descontrole cuando los gradientes son grandes y desordenados (en la figura el primer paso llega a 4).

## 6. Profundidad y weight decay

a) No estoy de acuerdo. La red de 40 capas no se sobreajusta: al final, entrenamiento (0.53) y validación (0.58) están juntas y las dos bajan. Tuvo un pico en la época 3 (1.3 en validación), pero se recuperó.

La que muestra un sobreajuste incipiente es la de 6 capas: la validación sube de 0.38 a 0.43 mientras el entrenamiento baja a 0.24. Agregar Dropout a una red que se queda corta la empeoraría.

Cambiaría lo que ayuda a entrenar mejor: conexiones residuales, normalización, inicialización He, una tasa de aprendizaje menor con warmup y más épocas.

b) Adam con weight_decay = λ suma λ·θ al gradiente (una penalización L2), y esa suma pasa por la normalización de Adam, así que el efecto cambia según cada parámetro.

AdamW aplica el decaimiento directo sobre los pesos (θ ← θ − η·λ·θ), aparte del paso de Adam. Así la regularización es pareja y se pueden ajustar η y λ por separado. Por eso se prefiere AdamW.
