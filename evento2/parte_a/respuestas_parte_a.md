# Evento 2 · Parte A: respuestas

Respuestas a examen_parte_a.pdf (S03).

## 1. Permutar los píxeles

a) X es el MLP y Y es la CNN. X casi no cambia al permutar los píxeles (0.441 pasa a 0.438) y tiene 1 707 274 parámetros. Y cae de 0.604 a 0.405 y tiene solo 66 570.

b) Permutar rompe la localidad: la idea de que los píxeles vecinos se relacionan y de que los mismos patrones (bordes, texturas) se repiten por toda la imagen. La CNN usa filtros pequeños que se comparten, así que depende de eso.

El MLP trata cada píxel como una entrada aparte. Permutar solo reordena las columnas de su primera capa, sin quitarle nada que usara.

## 2. Formas, parámetros y campo receptivo

a) Conv2d(3,32,3,pad=1) da 32×64×64.

Conv2d(32,64,3,pad=1,stride=2) da (64+2−3)/2 redondeado hacia abajo, más 1, que es 32. La salida es 64×32×32.

MaxPool2d(2) da 64×16×16.

b) La segunda convolución tiene 64·32·3·3 + 64 = 18 496 parámetros.

Una capa densa con la misma entrada (32·64·64 = 131 072) y la misma salida (64·32·32 = 65 536) tendría 131 072 · 65 536 + 65 536, unos 8.59 mil millones.

La diferencia se explica porque cada salida de la convolución solo mira un cuadro de 3×3, y porque el mismo filtro se usa en todas las posiciones.

c) Después de la segunda convolución, cada posición ve 5×5 píxeles de la entrada (3 + 2·1). Después del MaxPool2d ve 7×7 (5 + 1·2, por el paso 2 que ya se había acumulado).

## 3. BatchNorm y data augmentation

a) B es la que no tiene BatchNorm: es la que menos aprende (0.502 en entrenamiento y 0.501 en validación).

C tiene BatchNorm pero no augmentation: entrenamiento muy alto (0.800) y validación de 0.611, una diferencia de 0.189. Se sobreajusta.

A tiene BatchNorm y augmentation: 0.688 y 0.656, diferencia de solo 0.032 y la mejor validación.

b) Es A frente a C. A tiene menos accuracy de entrenamiento (0.688 contra 0.800) pero más de validación (0.656 contra 0.611). La augmentation evita que la red memorice las imágenes, y por eso generaliza mejor.

Calcularía la diferencia entre entrenamiento y validación: 0.189 en C contra 0.032 en A.

## 4. Profundidad y atajos

a) No. La red P no se sobreajusta: su accuracy de entrenamiento (0.565) y la de validación (0.529) se diferencian solo en 0.036, y su pérdida de entrenamiento es alta (1.189). El problema es que cuesta entrenarla, no que generalice mal.

b) La red Q es la que tiene atajos, porque entrena mejor (pérdida 0.992 contra 1.189, accuracy 0.639 contra 0.565).

La salida de un bloque residual es a_(l+1) = a_l + F(a_l). El atajo ayuda porque el gradiente puede pasar por el camino directo (la derivada es I + dF/da), así que no se desvanece en 20 capas, y el bloque solo tiene que aprender la corrección F.

c) Salen de los atajos donde cambian los canales o el tamaño. Ahí no se puede sumar la entrada tal cual, y se usa una convolución 1×1 con paso 2 y BatchNorm.

Con anchos 16, 32 y 64 son 16·32 + 2·32 = 576 y 32·64 + 2·64 = 2 176, que suman 2 752.

## 5. Tres estrategias de transfer learning

a) II es entrenar desde cero: es la peor, con 0.086 con 5 imágenes por raza y 0.305 con todas.

III es el linear probe: es la mejor con pocos datos (0.762 con 5 por raza) y se estanca (0.849 con todas).

I es el fine-tuning: es la que más sube con los datos (0.588, 0.789 y 0.872) y termina siendo la mejor.

b) Con 5 imágenes por raza (185 en total), el fine-tuning ajusta unos 11 millones de parámetros con muy pocos datos. Se sobreajusta y daña lo que traía de ImageNet. La sonda solo entrena la capa final (unos 19 mil parámetros).

Con todos los datos ya hay información para adaptar toda la red al problema, y el fine-tuning gana a la sonda (0.872 contra 0.849), que se queda limitada a las características congeladas.

c) El backbone ya trae buenos pesos, así que una tasa pequeña (1e-4) los ajusta sin dañarlos. La cabeza parte de pesos al azar y necesita una tasa mayor (1e-3) para aprender rápido.

Con la misma tasa grande para todo se dañaría el backbone, y con una pequeña la cabeza aprendería muy lento.

## 6. CNN frente a ViT

a) El ViT pequeño (811 146 parámetros, 11 veces más) trae menos suposiciones sobre las imágenes que la CNN, que ya asume vecindad y filtros compartidos. Con solo 50 000 imágenes y 20 épocas desde cero, tiene que aprender eso por su cuenta y llega a 0.603 contra 0.693 de la CNN.

El ViT-B/16 gana (0.943) porque ya viene preentrenado en ImageNet, y eso le da el conocimiento visual que a la CNN le daba su diseño.

b) Pierde el orden y la posición de los parches: el modelo ve un montón de parches sin saber dónde estaba cada uno. Aun así queda muy por encima del azar (0.551 contra 0.10), porque cada parche de 4×4 todavía trae color y textura útiles para clasificar.

c) Con imágenes de 32×32 y parches de 4×4 hay 8×8 = 64 parches más el token [CLS], o sea 65 tokens. Con 64×64 son 16×16 = 256 + 1 = 257 tokens.

La matriz de atención es de T×T, así que crece (257/65)² ≈ 15.6 veces, casi 16 (4 veces más tokens, 4² veces más entradas).
