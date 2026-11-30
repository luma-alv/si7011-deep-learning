# Evento 1 · Parte A: respuestas

Respuestas a `examen_parte_a.pdf` (S01–S02). Cada literal va en una o dos frases, con números leídos de las figuras.

## 1. Dos corridas

**a)** **Corrida A:** sobreajusta. La pérdida de entrenamiento baja de ≈0.92 a ≈0.02, pero la de validación toca su mínimo (≈0.45, hacia la época 6) y luego sube y oscila hasta ≈0.8 en la época 30. **Corrida B:** subajusta, no ha convergido. Entrenamiento y validación bajan juntas, de ≈2.5 y ≈2.1 hasta ≈0.7, sin brecha, pero la pérdida sigue siendo alta y todavía desciende lentamente en la época 30.

**b)** **A:** *early stopping* en el mínimo de validación (≈ época 6) y más regularización (weight decay, Dropout o augmentation); funcionó si la pérdida de validación deja de subir y la brecha con entrenamiento se cierra. **B:** subir η o entrenar más épocas (o un modelo con más capacidad); funcionó si ambas curvas bajan más rápido, juntas, por debajo de ≈0.5 antes de la época 30.

## 2. Un cálculo de varianza

**a)** Factor = n_in · Var(W) · ½ = 400 · 0.05² · ½ = 400 · 0.0025 · ½ = **0.5**: la varianza se reduce a la mitad en cada capa.

**b)** La varianza se multiplica por 0.5¹⁰, así que la desviación estándar por 0.5⁵ = 1/32 ≈ **0.031**: std(a₁₀) es ≈ 3 % de la inicial.

**c)** σ = √(2 / n_in) = √(2/400) = **0.0707**. Es la inicialización **He (Kaiming)**; el 2 compensa la mitad que anula ReLU.

## 3. Tres inicializaciones

**a)** **I = He:** std(aₗ) se mantiene ≈ 1 (0.8–1.2) en las 15 capas y el gradiente ≈ 4–8 en todas. **II = PyTorch por defecto:** std cae de ≈0.33 a ≈0.02 en las primeras 5 capas y queda ahí, y el gradiente en las primeras capas es ≈10⁻⁵. **III = Xavier:** std baja de forma geométrica, de ≈0.7 en la capa 1 a ≈0.006 en la 15 (≈ ×0.7 por capa), porque con ReLU Xavier deja un factor de ½ en la varianza por capa.

**b)** Entrenaría **I (He)** con SGD. En II las primeras capas reciben gradientes de ≈10⁻⁵ y casi no se mueven; en III reciben ≈10⁻², unas 400 veces menos que en I, así que aprenden muy lento.

## 4. La pérdida inicial

Para C = 7 clases balanceadas, un modelo sin entrenar que predice uniforme tiene pérdida ln 7 ≈ 1.95.

**a) 1.95:** está bien, es ln 7: el modelo parte sin preferencias ni sobreconfianza.

**b) 38.2:** está mal, es unas 20 veces ln 7: los logits son enormes, y sospecho una inicialización con escala demasiado grande o entradas sin estandarizar.

**c) 0.03:** está mal, un modelo sin entrenar no puede ser tan bueno: sospecho una fuga (la etiqueta entre las entradas o validación mezclada con entrenamiento) o un error en el cálculo de la pérdida.

## 5. Tamaño del lote

**a)** Usa lotes de 16 la **corrida Q**. (1) Su pérdida por mini-lote es muy ruidosa (oscila entre ≈0.1 y ≈1.5) porque cada gradiente sale de solo 16 ejemplos, mientras que la de P es suave. (2) Hace muchos más pasos por época (la curva tiene miles de puntos frente a unas decenas de P) y por eso tarda más por época, 0.82 s frente a 0.14 s.

**b)** Subiría η, siguiendo la regla lineal: ×(1024/16) = ×64 (de 0.05 a ≈3.2; en la práctica algo menos, por ejemplo √64 = ×8, si no es estable). El *warmup* sube η de forma gradual en los primeros pasos para no divergir al inicio, cuando los gradientes son grandes y erráticos (en la figura el primer paso llega a ≈4).

## 6. Profundidad y weight decay

**a)** **No estoy de acuerdo.** La red de 40 capas no sobreajusta: al final entrenamiento (≈0.53) y validación (≈0.58) están casi juntas, ambas bajando, y tuvo un pico inestable en la época 3 (≈1.3 en validación). La que muestra sobreajuste incipiente es la de 6 capas (validación sube de ≈0.38 a ≈0.43 mientras entrenamiento baja a ≈0.24). Agregar Dropout a una red que subajusta la empeoraría. Cambiaría lo que estabiliza la optimización: conexiones residuales y normalización, inicialización He, un η menor con *warmup* y más épocas.

**b)** **Adam con `weight_decay=λ`** suma λθ al gradiente (penalización L2), y esa suma pasa por la normalización adaptativa de Adam, así que el efecto del decaimiento queda dividido por √v y depende de cada parámetro. **AdamW** aplica el decaimiento directamente sobre los pesos (θ ← θ − η·λ·θ), por separado del paso adaptativo, así que la regularización es uniforme y η y λ se ajustan de forma independiente; por eso se prefiere AdamW (generaliza mejor).
