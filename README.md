# Clasificación de eventos sísmicos volcánicos con una CRNN

Proyecto de tesis en el que se clasifican eventos sísmicos de origen volcánico (datos del IGEPN) en cuatro tipos, usando una red neuronal convolucional-recurrente (CRNN) entrenada de extremo a extremo sobre espectrogramas mel.

- **Autor:** Steve Jimbo
- **Tutor:** Felipe Grijalva

---

## Resumen

| | |
|---|---|
| **Problema** | Clasificación supervisada multiclase de eventos sísmicos (4 clases) |
| **Entrada** | Señal del canal BHZ a 100 Hz, convertida a espectrograma mel de 3 canales (mel, delta, delta-delta) |
| **Modelo** | CNN de dos bloques + GRU bidireccional + clasificador de 4 salidas |
| **Dificultad principal** | Desbalance extremo: LP y VT son ~95 % de los eventos; HB y VLP, ~2.5 % cada una |
| **Métrica guía** | F1 macro (la accuracy global es engañosa en este problema) |
| **Resultado final** | F1 macro de **0,706 ± 0,013** y accuracy de **0,889 ± 0,006** (5 semillas, modelo calibrado) |

## Objetivo

Clasificar automáticamente cada evento en una de estas clases:

| Etiqueta | Clase | Significado | Rasgos |
|---|---|---|---|
| 0 | HB | Híbrido (*Hybrid*) | Combina rasgos de VT y LP: inicio brusco seguido de una cola más lenta |
| 1 | VLP | Muy largo período (*Very Long Period*) | Oscilaciones muy lentas, asociadas al movimiento de fluidos |
| 2 | VT | Volcano-tectónico (*Volcano Tectonic*) | Fractura de roca: inicio brusco y frecuencias más altas |
| 3 | LP | Largo período (*Long Period*) | Asociado a fluidos: frecuencias bajas y señal más prolongada |

Hoy esta clasificación la hacen analistas con experiencia, lo que limita la velocidad de respuesta del monitoreo. En trabajos previos se probó *transfer learning* con Wav2Vec2 (preentrenado en voz humana) y se obtuvo una accuracy cercana al 60 %. Este proyecto propone una alternativa: una CRNN entrenada directamente sobre señales sísmicas.

## Datos

Eventos etiquetados manualmente por analistas del IGEPN, en archivos separados por clase. Solo se usan los eventos con detección confirmada y el canal BHZ.

| Clase | Eventos | Porcentaje |
|---|---|---|
| HB | 170 | 2,3 % |
| VLP | 181 | 2,5 % |
| VT | 2802 | 38,5 % |
| LP | 4121 | 56,7 % |
| **Total** | **7274** | |

Otras características relevantes:

- Las señales tienen longitudes muy distintas; se llevan a **20 480 muestras** (≈ 205 s), el múltiplo de 256 y 128 inmediato superior a la señal más larga (20 326). Así no se trunca ningún evento.
- La señal media dura ~4 000 muestras, por lo que ~80 % del tensor de entrada es relleno con ceros. Esto condiciona el diseño de la arquitectura.
- Partición **70 / 15 / 15** (train / validation / test), estratificada y con `random_state=42`. El conjunto de prueba tiene solo 25 eventos HB y 27 VLP.

> La carpeta `data/` **no se incluye** en el repositorio. Para ejecutar el proyecto hay que colocar los archivos originales en `data/raw/`.

## Estructura del repositorio

```
proyecto/
├── README.md
├── data/                  # No versionada
│   ├── raw/               # Archivos originales (.mat)
│   ├── interim/           # Archivos convertidos a JSON
│   └── processed/         # CSV listos para el modelo (uno por clase)
├── src/
│   └── 01_mat_to_json.m   # Script de MATLAB: .mat → .json
├── notebooks/
│   ├── 02_filter_data.ipynb        # Filtrado: .json → .csv
│   └── 03_CRNN-CLASSIFIER.ipynb    # Exploración, tres modelos, semillas y análisis
├── results/               # Matrices de confusión, logits y métricas por semilla
├── models/                # Checkpoints del modelo (no versionada)
└── logs/                  # Registros de entrenamiento (no versionada)
```

## Flujo de trabajo

```
.mat  ──►  .json  ──►  .csv  ──►  espectrogramas  ──►  CRNN  ──►  ajuste de prior  ──►  evaluación
 (1)        (1)        (2)             (3)              (3)            (3)                  (3)
```

### 1. Conversión de los datos originales — `src/01_mat_to_json.m`

Script de MATLAB que toma un archivo `.mat` de `data/raw/` y lo guarda como `.json` en `data/interim/`. Hay que indicar el nombre del archivo al inicio del script.

### 2. Filtrado y limpieza — `notebooks/02_filter_data.ipynb`

Lee el JSON evento por evento y genera un CSV por clase en `data/processed/` con las columnas `Event`, `Coda`, `Type` y `Data` (la señal). En el proceso:

- se conservan solo los eventos con detección **confirmada** (`Voting_Detection == "Confirmed"`);
- se extrae la señal del canal **BHZ**;
- se descartan los eventos sin señal o con valores no válidos (vacíos o no numéricos).

### 3. Clasificación — `notebooks/03_CRNN-CLASSIFIER.ipynb`

El notebook cuenta la evolución del trabajo en cinco partes. Cada modelo se diagnostica y el diagnóstico motiva el siguiente.

| Parte | Contenido |
|---|---|
| 1. Exploración | Carga de los CSV (los tres archivos VLP se unen en una sola clase), distribución de clases, longitudes y visualización de señales |
| 2. Modelo base | Primer pipeline completo, usado como punto de referencia |
| 3. Modelo balanceado | Corrige seis problemas detectados en el base |
| 4. Modelo calibrado | Ajuste de prior sobre los logits del balanceado |
| 5. Reproducibilidad | Repite el proceso con cinco semillas |

#### Modelo base

- **Preprocesamiento:** z-score, padding, espectrograma mel en dB con delta y delta-delta (3 canales).
- **Arquitectura:** CNN de dos bloques, GRU bidireccional y resumen temporal con el último paso.
- **Entrenamiento:** PyTorch Lightning, Focal Loss sin pesos de clase, Adam y *CosineAnnealingWarmRestarts*; checkpoint y parada anticipada por `val_loss`.

**Diagnóstico.** La accuracy parecía buena y las curvas eran estables, pero la matriz de confusión mostró que HB y VLP casi no se detectaban. Al revisar el código se encontraron seis problemas:

| # | Problema | Corrección en el modelo balanceado |
|---|---|---|
| 1 | La Focal Loss no recibía pesos de clase | Pesos de clase + `WeightedRandomSampler` |
| 2 | El último paso de la GRU casi siempre caía en relleno (silencio) | `pack_padded_sequence` y resumen con promedio + máximo |
| 3 | El z-score se calculaba después del padding | Normalizar antes de rellenar |
| 4 | `n_fft` y `hop_length` reales eran los valores por defecto de librosa, no los declarados | Parámetros explícitos (`N_FFT=512`, `HOP_LENGTH=128`) |
| 5 | El aumento de datos no aportaba variabilidad real (el escalado de amplitud no tiene efecto tras `power_to_db`) | Estiramiento temporal, ruido por SNR y SpecAugment |
| 6 | El mejor checkpoint se elegía por `val_loss`, dominada por LP y VT | Selección y parada anticipada por F1 macro de validación |

#### Modelo balanceado

Aplica las seis correcciones. Ahora las clases raras sí se detectan, pero el balanceo es excesivo: pesos de clase y muestreo ponderado juntos equivalen a entrenar con ~25 % de cada clase, mientras que HB y VLP son ~2 % en la realidad. El recall de HB y VLP sube mucho, pero la precisión se desploma y aparecen muchas falsas alarmas.

#### Modelo calibrado (ajuste de prior)

Se corrigen los logits del modelo balanceado, sin reentrenar:

```
puntaje ajustado = logit + τ · log(prior real)
```

- `τ = 0` deja el modelo balanceado intacto; `τ = 1` es la corrección completa de Bayes.
- `τ` se elige maximizando el F1 macro **en validación** (el conjunto de prueba no interviene). Con las cinco semillas resultó τ ≈ 0,52 ± 0,03.
- Antes de calibrar se mide el *average precision* (AP) por clase, que indica si el problema es de umbral o de separabilidad.

#### Reproducibilidad con cinco semillas

Se repite el proceso con las semillas 10, 4, 9, 3 y 5, manteniendo la misma partición. Cada semilla calibra su propio `τ` con su validación. Los resultados se guardan en `results/semillas/`, por lo que el bucle se puede interrumpir y retomar.

## Resultados

### Los tres modelos sobre el conjunto de prueba (1092 eventos)

Una sola corrida de cada modelo, mismos eventos de prueba.

| Modelo | Accuracy | F1 macro | Recall HB | Recall VLP | Recall VT | Recall LP |
|---|---|---|---|---|---|---|
| Base | 0,899 | 0,682 | 0,16 | 0,56 | 0,87 | 0,96 |
| Balanceado | 0,694 | 0,529 | 0,84 | 0,85 | 0,76 | 0,63 |
| Calibrado | 0,886 | 0,717 | 0,40 | 0,70 | 0,86 | 0,93 |

Las matrices de confusión están guardadas en `results/cm_modelo_*.npy`.

### Modelo calibrado, media ± desviación estándar en cinco semillas

| Clase | Recall | Precisión | Average precision |
|---|---|---|---|
| HB | 0,320 ± 0,075 | 0,299 ± 0,039 | 0,313 ± 0,014 |
| VLP | 0,748 ± 0,017 | 0,678 ± 0,062 | 0,824 ± 0,023 |
| VT | 0,891 ± 0,025 | 0,895 ± 0,012 | 0,944 ± 0,004 |
| LP | 0,917 ± 0,016 | 0,923 ± 0,018 | 0,952 ± 0,009 |

| Métrica global | Valor |
|---|---|
| F1 macro (con ajuste de prior) | 0,706 ± 0,013 |
| F1 macro (sin ajuste, modelo balanceado) | 0,518 ± 0,018 |
| Accuracy (con ajuste) | 0,889 ± 0,006 |
| AP medio | 0,758 ± 0,008 |

### Interpretación

- **La accuracy global no sirve como métrica única.** El modelo base tiene la accuracy más alta (0,899) y a la vez deja sin detectar la mayoría de los eventos HB y VLP.
- **El balanceo por sí solo no basta.** Resuelve la detección pero genera demasiadas falsas alarmas; el ajuste de prior encuentra un punto intermedio elegido con datos de validación.
- **La mejora tiene un costo.** El modelo calibrado detecta más HB y VLP que el base, a cambio de perder algunos LP y VT. En monitoreo volcánico es preferible: dejar pasar un evento raro suele ser más costoso que revisar una alarma de más.
- **El resultado es estable entre semillas** (desviación estándar de 0,013 en F1 macro).
- **HB sigue siendo la clase más difícil** (AP ≈ 0,31, muy por encima del azar de ~0,02 pero muy por debajo del resto). Como el AP no depende del umbral, el límite parece ser de separabilidad, no de calibración. Es plausible que se deba a que un híbrido comparte rasgos con VT y LP por definición y a que solo hay 119 ejemplos de HB en entrenamiento; es una hipótesis que requeriría revisar los casos con analistas.

### Limitaciones

- El conjunto de prueba tiene 25 eventos HB y 27 VLP: un solo evento mueve el recall de esas clases unos 4 puntos porcentuales.
- Todo proviene de una única partición de los datos. Las semillas miden la variabilidad del entrenamiento, no la de la partición.
- El modelo base y el balanceado de la primera tabla son una sola corrida; el calibrado se promedia en cinco.
- Las seis correcciones se aplicaron en bloque, así que no se midió el aporte de cada una.
- No se compararon otras representaciones de la señal ni otros saltos temporales más allá de 256 y 128.

## Cómo ejecutarlo

1. Colocar los archivos originales (`.mat`) en `data/raw/`.
2. Ejecutar `src/01_mat_to_json.m` en MATLAB, cambiando `[NOMBRE_ARCHIVO]` por el de cada archivo.
3. Ejecutar `notebooks/02_filter_data.ipynb`, cambiando también `[NOMBRE_ARCHIVO]`.
4. Ejecutar `notebooks/03_CRNN-CLASSIFIER.ipynb` de principio a fin. Se recomienda una GPU, aunque también funciona en CPU, más lento. El bucle de cinco semillas es la parte más larga.

Los notebooks usan rutas relativas (`../data/...`), por lo que deben ejecutarse desde la carpeta `notebooks/`.

### Dependencias

- **MATLAB** (solo para el paso 1)
- **Python** 3.x con: `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, `librosa`, `ijson`, `torch`, `pytorch-lightning`, `torchmetrics` y `torchinfo`

## Próximos pasos

1. **Validación cruzada estratificada.** Es la mejora más importante: cada evento HB se evaluaría una vez (~170 evaluaciones en lugar de 25).
2. **Diagnóstico de HB.** Comparar espectrogramas promedio de HB, VT y LP y revisar con analistas los casos mal clasificados.
3. **Más datos o rasgos específicos para HB**, por ejemplo que capturen la estructura de dos fases (inicio tipo VT, cola tipo LP).
4. **Mayor resolución temporal.** Probar un salto de 64 muestras, ya que pasar de 256 a 128 ayudó.
5. **Otras representaciones**, como transformadas wavelet.
6. **Estudio de ablación** de las seis correcciones.

## Referencias

1. A. Arroyo, "Deep convolutional recurrent neural networks for seismic spectrogram classification," 2020.
2. M. Titos et al., "Automatic classification of seismic signals at Deception Island using recurrent neural networks," *Scientific Reports*, 2018.
