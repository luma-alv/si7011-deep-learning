# si7011-deep-learning

Repositorio de la pareja para SI7011 – Deep Learning (Universidad EAFIT).

## Integrantes

- Luisa María Álvarez García
- Santiago Neusa

## Estructura

Cada evento evaluativo va en su carpeta. La Parte A son las preguntas escritas y la Parte B es el notebook integrador, entregado ejecutado y con las salidas visibles.

```text
si7011-deep-learning/
├── README.md
├── evento1/                                   # S01–S02 · 20 %
│   ├── parte_a/examen_parte_a.pdf             # preguntas
│   ├── parte_a/respuestas_parte_a.md          # respuestas
│   ├── resultados/                            # resultados descargados de la ejecución
│   └── sesion_02_6_integrador_covertype.ipynb # Parte B
├── evento2/                                   # S03 · 20 %
│   ├── parte_a/examen_parte_a.pdf
│   ├── parte_a/respuestas_parte_a.md
│   ├── resultados/
│   └── sesion_03_6_integrador_eurosat.ipynb   # Parte B
└── evento3/                                   # S05–S06 · 25 %
    ├── parte_a/examen_parte_a.pdf
    ├── parte_a/respuestas_parte_a.md
    ├── resultados/
    └── sesion_06_6_integrador_estilo_llm.ipynb # Parte B
```

## Ejecución y resultados

Cada notebook de la Parte B se ejecutó completo en Jupyter, sobre Google Colab con una GPU T4, y se descargaron los resultados a la carpeta `resultados/` de su evento. El notebook ejecutado queda con las salidas visibles y las respuestas escritas al final.

Cada carpeta `resultados/` contiene:

- `mlflow.db` y `mlflow_runs.csv`: el registro de MLflow con las corridas de cada notebook.
- `predicciones.csv` y `data_card.json`, en los eventos 1 y 2: las predicciones sobre el conjunto de prueba y la ficha de los datos.
- `lora_estilo/contrato.json` y `tablas/`, en el evento 3: el contrato de despliegue y las tablas con la comparación de condiciones.

No se suben los datos, los checkpoints, el modelo ni el adaptador: solo los notebooks y los resultados.
