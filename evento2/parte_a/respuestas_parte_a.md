# Evento 2 · Parte A: respuestas

Respuestas a examen_parte_a.pdf, sesión S03.

## 1. Permutar los píxeles

a) X es el MLP y Y es la CNN, porque X casi no cambia al permutar los píxeles, de 0.441 a 0.438, y tiene 1 707 274 parámetros, mientras que Y cae de 0.604 a 0.405 con solo 66 570.

b) Permutar rompe la localidad, que es la idea de que los píxeles vecinos se relacionan y de que los mismos patrones, como bordes y texturas, aparecen por toda la imagen. La CNN usa filtros pequeños que se comparten, así que depende de eso.

El MLP, en cambio, trata cada píxel como una entrada aparte, y permutar solo reordena las columnas de su primera capa, sin quitarle nada que usara.

## 2. Formas, parámetros y campo receptivo

a) Conv2d(3,32,3,pad=1) da 32×64×64. Conv2d(32,64,3,pad=1,stride=2) da 32 de alto y ancho, porque 64 + 2 − 3 = 63, se divide entre 2, se redondea hacia abajo y se suma 1, así que la salida es 64×32×32. Después MaxPool2d(2) la deja en 64×16×16.

b) La segunda convolución tiene 64·32·3·3 + 64 = 18 496 parámetros, mientras que una capa densa con la misma entrada, de 131 072 valores, y la misma salida, de 65 536 valores, tendría 131 072 · 65 536 + 65 536, unos 8.59 mil millones.

La diferencia viene de que cada salida de la convolución solo mira un cuadro de 3×3 y de que el mismo filtro se reutiliza en todas las posiciones.

c) Después de la segunda convolución cada posición ve 5×5 píxeles de la entrada, y después del MaxPool2d ve 7×7, porque ahí se suma el paso 2 que ya venía acumulado.

## 3. BatchNorm y data augmentation

a) B es la que no tiene BatchNorm, y se nota porque aprende mucho menos que las otras, con 0.502 en entrenamiento y 0.501 en validación.

C tiene BatchNorm pero no augmentation, y por eso el entrenamiento llega a 0.800 mientras la validación se queda en 0.611, una diferencia de 0.189.

A tiene las dos cosas y saca 0.688 y 0.656, una diferencia de solo 0.032 y la mejor validación.

b) La comparación es A frente a C. A tiene menos accuracy de entrenamiento, 0.688 contra 0.800, pero más de validación, 0.656 contra 0.611, porque la augmentation impide que la red memorice las imágenes.

Calcularía la diferencia entre entrenamiento y validación, que es 0.189 en C y 0.032 en A.

## 4. Profundidad y atajos

a) No, porque la red P tiene una accuracy de entrenamiento de 0.565 y una de validación de 0.529, que se diferencian en solo 0.036, y su pérdida de entrenamiento sigue alta, en 1.189. Lo que le pasa es que cuesta entrenarla, no que generalice mal.

b) La red Q es la que tiene atajos, y se ve porque entrena mejor, con pérdida 0.992 contra 1.189 y accuracy 0.639 contra 0.565.

La salida de un bloque residual es a_(l+1) = a_l + F(a_l), y el atajo ayuda porque el gradiente puede pasar por el camino directo sin desvanecerse en las 20 capas, de modo que el bloque solo tiene que aprender la corrección F.

c) Salen de los atajos donde cambian los canales o el tamaño, porque ahí no se puede sumar la entrada tal cual y se usa una convolución 1×1 con paso 2 y BatchNorm. Con anchos 16, 32 y 64 son 16·32 + 2·32 = 576 y 32·64 + 2·64 = 2 176, que suman 2 752.

## 5. Tres estrategias de transfer learning

a) II es entrenar desde cero, la peor, con 0.086 con 5 imágenes por raza y 0.305 con todas.

III es el linear probe, la mejor cuando hay pocos datos, con 0.762 con 5 por raza, pero se estanca en 0.849 con todas.

I es el fine-tuning, que sube más rápido con los datos, de 0.588 a 0.789 y a 0.872, y termina siendo la mejor.

b) Con 5 imágenes por raza, 185 en total, el fine-tuning ajusta unos 11 millones de parámetros con muy pocos datos y termina dañando lo que traía de ImageNet, mientras que la sonda solo entrena la capa final, unos 19 mil parámetros.

Con todos los datos ya hay información suficiente para adaptar toda la red, y el fine-tuning supera a la sonda, 0.872 contra 0.849, que se queda limitada a las características congeladas.

c) El backbone ya trae buenos pesos, así que una tasa pequeña, 1e-4, los ajusta sin dañarlos, mientras que la cabeza parte de pesos al azar y necesita una mayor, 1e-3, para aprender rápido. Con una sola tasa grande se dañaría el backbone, y con una sola pequeña la cabeza aprendería muy lento.

## 6. CNN frente a ViT

a) El ViT pequeño tiene 811 146 parámetros, 11 veces más que la CNN, pero trae menos suposiciones sobre las imágenes, ya que la CNN asume vecindad y filtros compartidos. Con solo 50 000 imágenes y 20 épocas desde cero tiene que descubrir eso por su cuenta y llega a 0.603 contra 0.693.

El ViT-B/16 gana con 0.943 porque viene preentrenado en ImageNet, lo que le da el conocimiento visual que a la CNN le daba su diseño.

b) Pierde el orden y la posición de los parches, así que el modelo ve un montón de parches sin saber dónde estaba cada uno. Aun así queda muy por encima del azar, 0.551 contra 0.10, porque cada parche de 4×4 todavía trae color y textura útiles para clasificar.

c) Con imágenes de 32×32 y parches de 4×4 hay 8×8 = 64 parches más el token CLS, o sea 65 tokens, y con 64×64 son 16×16 = 256 más 1, o sea 257. Como la matriz de atención es de T×T, crece unas 15.6 veces, casi 16, porque hay 4 veces más tokens y 4² veces más entradas.
