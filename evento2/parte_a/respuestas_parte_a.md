# Evento 2 · Parte A: respuestas

Respuestas a `examen_parte_a.pdf` (S03). Cada literal va en una o dos frases, con números leídos de las figuras y tablas.

## 1. Permutar los píxeles

**a)** **Modelo X = MLP** y **modelo Y = CNN.** X casi no cambia al permutar (0.441 → 0.438, −0.003) y tiene 1 707 274 parámetros; Y cae de 0.604 a 0.405 (−0.199) y tiene solo 66 570.

**b)** La permutación rompe la **localidad espacial**: la suposición de que los píxeles vecinos están relacionados y de que los mismos patrones locales (bordes, texturas) se repiten en toda la imagen. La CNN, con kernels pequeños y pesos compartidos, depende de ella; el MLP trata cada píxel como una entrada independiente, y permutar solo reordena las columnas de su primera capa, sin quitarle nada que pudiera usar.

## 2. Formas, parámetros y campo receptivo

**a)** `Conv2d(3,32,3,pad=1)`: **32×64×64**. `Conv2d(32,64,3,pad=1,stride=2)`: ⌊(64+2−3)/2⌋+1 = 32, es decir **64×32×32**. `MaxPool2d(2)`: **64×16×16**.

**b)** La segunda convolución tiene 64·32·3·3 + 64 = **18 496** parámetros. Una capa densa de la misma entrada (32·64·64 = 131 072) a la misma salida (64·32·32 = 65 536) tendría 131 072 · 65 536 + 65 536 ≈ **8.59 × 10⁹**. La diferencia la explican la **conectividad local** (cada salida ve solo un kernel de 3×3) y los **pesos compartidos** (el mismo kernel se usa en todas las posiciones).

**c)** A la salida de la segunda convolución, una posición ve **5×5** píxeles de la entrada (3 + 2·1). A la salida del `MaxPool2d`, ve **7×7** (5 + 1·2, por el stride 2 acumulado).

## 3. BatchNorm y data augmentation

**a)** **B = sin BatchNorm:** es la que menos aprende (0.502 en entrenamiento y 0.501 en validación). **C = con BatchNorm, sin augmentation:** entrenamiento muy alto (0.800) y validación de 0.611, brecha de 0.189 (sobreajusta). **A = con BatchNorm y augmentation:** 0.688 / 0.656, brecha de solo 0.032 y la mejor validación.

**b)** Es A frente a C: A tiene **menos** accuracy de entrenamiento (0.688 contra 0.800) pero **más** de validación (0.656 contra 0.611). La augmentation regulariza: la red ya no puede memorizar las imágenes de entrenamiento, y generaliza mejor. Calcularía la **brecha** entrenamiento − validación: 0.189 en C frente a 0.032 en A.

## 4. Profundidad y atajos

**a)** **No.** La red P no sobreajusta: su accuracy de entrenamiento (0.565) y la de validación (0.529) difieren en solo 0.036, y la pérdida de entrenamiento es alta (1.189). Es un problema de optimización y subajuste, no de generalización.

**b)** **La red Q tiene atajos:** es la que mejor entrena (pérdida 0.992 frente a 1.189 y accuracy 0.639 frente a 0.565). La salida de un bloque residual es **a_{l+1} = a_l + F(a_l)** (con ReLU después). El atajo ayuda porque el gradiente pasa por el camino identidad (∂a_{l+1}/∂a_l = I + ∂F/∂a_l), así que no se desvanece a lo largo de 20 capas y el bloque solo tiene que aprender la corrección F.

**c)** Salen de los atajos donde cambian los canales o la resolución: ahí no se puede usar la identidad y se usa una convolución 1×1 con stride 2 y BatchNorm. Con anchos 16 → 32 → 64 son 16·32 + 2·32 = 576 y 32·64 + 2·64 = 2 176, que suman 2 752.

## 5. Tres estrategias de transfer learning

**a)** **II = desde cero:** es la peor, con 0.086 con 5 imágenes por raza y solo 0.305 con todas. **III = linear probe:** es la mejor con pocos datos (0.762 con 5 por raza) y se satura (0.849 con todas). **I = fine-tuning:** es la que más sube con los datos (0.588 → 0.789 → 0.872) y termina siendo la mejor.

**b)** Con 5 imágenes por raza (185 en total), el *fine-tuning* ajusta ≈11 M de parámetros con muy pocos datos: sobreajusta y deteriora las características de ImageNet, mientras que la sonda entrena solo la cabeza lineal (≈19 mil parámetros). Con todos los datos hay suficiente información para adaptar el backbone al dominio, y supera a la sonda (0.872 frente a 0.849), que queda limitada por las características congeladas.

**c)** El backbone ya tiene buenos pesos, así que un η pequeño (10⁻⁴) los ajusta sin destruir lo aprendido; la cabeza parte de pesos aleatorios y necesita un η mayor (10⁻³) para aprender rápido. Con el mismo η grande se arruinaría el backbone, y con uno pequeño la cabeza aprendería muy lento.

## 6. CNN frente a ViT

**a)** El ViT pequeño (811 146 parámetros, 11 veces más) tiene menos **sesgo inductivo** que la CNN (localidad y pesos compartidos), así que con solo 50 000 imágenes y 20 épocas desde cero tiene que aprender esa estructura de los datos y llega a 0.603 frente a 0.693. El ViT-B/16 gana (0.943) porque el **preentrenamiento** en ImageNet ya le dio el conocimiento visual que el sesgo inductivo daba a la CNN.

**b)** Pierde el **orden y la posición** de los parches: el modelo ve una bolsa de parches. Aun así queda muy por encima del azar (0.551 frente a 0.10) porque cada parche de 4×4 conserva información útil de color y textura, con la que se puede clasificar sin saber dónde estaba cada uno.

**c)** Con 32×32 y parches de 4×4: 8×8 = 64 parches + [CLS] = **65 tokens**. Con 64×64: 16×16 = 256 + 1 = **257 tokens**. La matriz de atención es T×T, así que crece por un factor (257/65)² ≈ **15.6** (≈ 16: 4× tokens, 4² veces más entradas).
