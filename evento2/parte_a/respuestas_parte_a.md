# Evento 2 · Parte A: respuestas

Respuestas a examen_parte_a.pdf, sesión S03.

## 1. Permutar los píxeles

a) El modelo X es el MLP y el Y es la CNN, porque al permutar los píxeles el X casi no se mueve, de 0.441 a 0.438, mientras que el Y se cae de 0.604 a 0.405. Eso cuadra con que el X tiene 1 707 274 parámetros y el Y solo 66 570.

b) Lo que se rompe es la localidad, que es la idea de que los píxeles vecinos se relacionan y de que los mismos patrones, como bordes y texturas, aparecen por toda la imagen. La CNN depende de eso porque usa filtros pequeños que se comparten.

Al MLP no le afecta, porque ya trataba cada píxel como una entrada aparte y permutar solo reordena las columnas de su primera capa.

## 2. Formas, parámetros y campo receptivo

a) La primera convolución deja la imagen en 32×64×64. La segunda tiene paso 2, así que 64 + 2 − 3 = 63 se divide entre 2, se redondea hacia abajo y se suma 1, y da 32 de alto y ancho, o sea 64×32×32. Después el MaxPool2d lo reduce a 64×16×16.

b) La segunda convolución tiene 64·32·3·3 + 64 = 18 496 parámetros, mientras que una capa densa entre la misma entrada, de 131 072 valores, y la misma salida, de 65 536, tendría unos 8.59 mil millones.

La diferencia sale de que cada salida de la convolución solo mira un cuadro de 3×3 y de que el mismo filtro se reutiliza en todas las posiciones.

c) Después de la segunda convolución cada posición ve un cuadro de 5×5 de la entrada, y después del MaxPool2d ve uno de 7×7, porque ahí se suma el paso 2 que ya traía acumulado.

## 3. BatchNorm y data augmentation

a) La B es la que no tiene BatchNorm, y se nota porque casi no aprende, con 0.502 en entrenamiento y 0.501 en validación. La C sí tiene BatchNorm pero no augmentation, y por eso el entrenamiento llega a 0.800 mientras que la validación se queda en 0.611. La A tiene las dos cosas y saca 0.688 y 0.656, con la mejor validación de las tres.

b) La comparación que lo muestra es A contra C, porque la A tiene menos accuracy de entrenamiento, 0.688 contra 0.800, pero más de validación, 0.656 contra 0.611, ya que la augmentation le impide a la red memorizar las imágenes.

Para verlo basta calcular la diferencia entre entrenamiento y validación, que es 0.189 en la C y solo 0.032 en la A.

## 4. Profundidad y atajos

a) No, porque la red P tiene 0.565 en entrenamiento y 0.529 en validación, que son valores parecidos, y además su pérdida de entrenamiento sigue alta, en 1.189. Lo que le pasa es que cuesta entrenarla, no que generalice mal.

b) La red Q es la que tiene atajos, y se nota porque entrena mejor, con pérdida 0.992 contra 1.189. En un bloque residual la salida es a_(l+1) = a_l + F(a_l), y esa suma deja un camino directo por donde el gradiente pasa sin desvanecerse en las 20 capas, de modo que el bloque solo aprende la corrección F.

c) Esos parámetros vienen de los atajos donde cambian los canales o el tamaño, porque ahí no se puede sumar la entrada tal cual y se usa una convolución 1×1 con paso 2 y BatchNorm. Con anchos 16, 32 y 64 son 16·32 + 2·32 = 576 y 32·64 + 2·64 = 2 176, que juntos suman 2 752.

## 5. Tres estrategias de transfer learning

a) La II es entrenar desde cero, porque es la peor en todo, con 0.086 con 5 imágenes por raza y apenas 0.305 con todas.

La III es el linear probe, porque es la mejor cuando hay pocos datos, con 0.762, pero se estanca en 0.849.

La I es el fine-tuning, que parte más abajo pero sube con los datos hasta 0.872 y termina siendo la mejor.

b) Con 5 imágenes por raza, que son 185 en total, el fine-tuning ajusta unos 11 millones de parámetros con muy pocos datos y termina dañando lo que traía de ImageNet, mientras que la sonda solo entrena la capa final, de unos 19 mil.

Con todos los datos ya hay información de sobra para adaptar toda la red, y por eso el fine-tuning supera a la sonda, que se queda limitada a las características congeladas.

c) El backbone ya trae buenos pesos y una tasa pequeña, 1e-4, los ajusta sin dañarlos, mientras que la cabeza empieza al azar y necesita una tasa mayor, 1e-3, para aprender rápido. Con una sola tasa grande se dañaría el backbone y con una sola pequeña la cabeza tardaría demasiado.

## 6. CNN frente a ViT

a) El ViT pequeño tiene 811 146 parámetros, 11 veces más que la CNN, pero trae menos suposiciones sobre las imágenes, porque la CNN ya asume vecindad y filtros compartidos. Con solo 50 000 imágenes y 20 épocas tiene que descubrir eso por su cuenta, y por eso llega a 0.603 contra 0.693.

El ViT-B/16 gana con 0.943 porque viene preentrenado en ImageNet, que le da el conocimiento visual que a la CNN le daba su diseño.

b) Se pierde el orden y la posición de los parches, así que el modelo ve un montón de parches sin saber dónde estaba cada uno. Aun así queda muy por encima del azar, con 0.551 contra 0.10, porque cada parche de 4×4 todavía trae color y textura útiles para clasificar.

c) Con imágenes de 32×32 y parches de 4×4 salen 64 parches más el token CLS, o sea 65 tokens, y con 64×64 salen 256 más 1, o sea 257. Como la matriz de atención es de T×T, crece unas 15.6 veces, casi 16, porque hay 4 veces más tokens y 4² veces más entradas.
