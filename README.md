# Credit Card Fraud Detection with Random Forest

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-F7931E?logo=scikitlearn&logoColor=white)
![Orange](https://img.shields.io/badge/Orange-Data%20Mining-F5811F)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

Detección de transacciones fraudulentas con tarjetas de crédito usando
**Random Forest**, evaluado con validación cruzada estratificada de 10 pliegues
sobre una muestra estratificada del 10 % del dataset público
[Credit Card Fraud Detection (2023)](https://doi.org/10.34740/KAGGLE/DSV/6492730).

Proyecto final de **Seminario I** — Tecnólogo en Inteligencia Artificial,
Instituto Tecnológico de las Américas (ITLA). El artículo completo está en
[`docs/articulo-seminario-i.pdf`](docs/articulo-seminario-i.pdf) y el
experimento se replica en Python con scikit-learn en
[`src/train.py`](src/train.py).

## Resultados del experimento original en Orange

Muestra evaluada: **56,863 transacciones** (28,432 legítimas y 28,431
fraudulentas). Predicciones fuera de pliegue, fraude como clase positiva:

| Métrica | Random Forest | Regresión logística (referencia) |
| --- | ---: | ---: |
| AUC-ROC | **1.000** | 0.993 |
| Exactitud | **0.997** | 0.964 |
| F1 | **0.997** | 0.964 |
| Precisión | **0.999** | 0.978 |
| Sensibilidad (recall) | **0.996** | 0.950 |
| MCC | **0.995** | 0.928 |

Matriz de confusión de Random Forest:

|  | Predicho legítimo | Predicho fraude |
| --- | ---: | ---: |
| **Real legítimo** | 28,393 | 39 |
| **Real fraude** | 104 | 28,327 |

Es decir: detectó **28,327 de 28,431 fraudes (99.6 %)** con solo **39 falsas
alarmas**, frente a 610 falsas alarmas y 1,434 fraudes no detectados de la
regresión logística bajo el mismo protocolo.

> **Alcance honesto:** los resultados describen la discriminación del modelo
> en una muestra balanceada y bajo validación interna. No son una estimación
> de desempeño en producción, donde el fraude es mucho menos frecuente y la
> misma tasa de falsos positivos produciría más falsas alarmas por fraude
> detectado. Ver la sección de limitaciones del artículo.

## Metodología

- **Datos:** `creditcard_2023.csv` (568,630 registros, 31 columnas). Se
  excluyó `id`; predictores `Amount` y `V1`–`V28` (anonimizados); objetivo
  `Class` (0 = legítima, 1 = fraude).
- **Muestra:** 10 % estratificado y replicable → 56,863 registros.
- **Preprocesamiento dentro de cada pliegue:** Orange usa la media o el
  valor más frecuente según el tipo de variable. La réplica en Python
  imputa los predictores numéricos con la media. Ambos ajustan la imputación
  y la estandarización solo con los datos de entrenamiento de cada pliegue.
- **Modelo:** Random Forest de 100 árboles, entrenamiento replicable, mínimo
  de 5 registros para intentar una división, sin balance de clases ni límite
  manual de profundidad.
- **Referencia:** regresión logística con regularización L2 (`C = 1`), mismo
  protocolo de validación.
- **Validación:** cruzada estratificada de 10 pliegues; cada registro aporta
  una predicción fuera de su ajuste.
- **Herramienta original:** Orange Data Mining. Este repositorio incluye la
  réplica en Python.

## Reproducir el experimento

```bash
git clone https://github.com/MoisesRAlvarez/credit-card-fraud-detection.git
cd credit-card-fraud-detection
pip install -r requirements.txt
```

Descarga `creditcard_2023.csv` desde
[Kaggle](https://www.kaggle.com/datasets/nelgiriyewithana/credit-card-fraud-detection-dataset-2023)
y colócalo en `data/`. El dataset no se incluye en el repositorio.

```bash
python src/train.py --data data/creditcard_2023.csv
```

El script genera en `results/`:

- `metrics.json` — métricas de ambos modelos y matrices de confusión.
- `roc_curve.png` — curva ROC con las predicciones combinadas de los pliegues.

## Estructura

```text
credit-card-fraud-detection/
├── docs/
│   └── articulo-seminario-i.pdf   # Artículo completo (Seminario I, ITLA)
├── src/
│   └── train.py                   # Réplica del experimento en scikit-learn
├── data/                          # Dataset (descargar de Kaggle, no versionado)
├── results/                       # Métricas y curva ROC generadas
├── requirements.txt
└── README.md
```

## Trabajo futuro

- Validación con prevalencia de fraude cercana a la del entorno real y curva
  precisión–sensibilidad.
- Corte temporal cuando se disponga de marcas de tiempo.
- Selección del umbral operativo según el costo de revisar alertas frente al
  impacto de omitir fraudes.
- Análisis de importancia de variables.

## Referencias

1. L. Breiman, «Random forests», *Machine Learning*, vol. 45, n.º 1,
   pp. 5–32, 2001. doi:10.1023/A:1010933404324
2. S. Bhattacharyya et al., «Data mining for credit card fraud: A comparative
   study», *Decision Support Systems*, vol. 50, n.º 3, pp. 602–613, 2011.
   doi:10.1016/j.dss.2010.08.008
3. N. Elgiriyewithana, «Credit Card Fraud Detection Dataset 2023», Kaggle,
   2023. doi:10.34740/KAGGLE/DSV/6492730
4. J. Demšar et al., «Orange: Data mining toolbox in Python», *JMLR*,
   vol. 14, pp. 2349–2353, 2013.

## Autor

**Moisés Álvarez** — estudiante del Tecnólogo en Inteligencia Artificial,
ITLA. Santo Domingo Este, República Dominicana.
[GitHub](https://github.com/MoisesRAlvarez) ·
[LinkedIn](https://www.linkedin.com/in/moises-alvarez-engineer7)

## Licencia

[MIT](LICENSE)
