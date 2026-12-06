# CMVA: fusión tardía de SSM y dependencia multiescala

Código de apoyo al informe *Block-Factorized Multivariate Audio Analysis (CMVA)*
(diciembre 2026). Contiene:

- `cmva_extractor_late_fusion_multiscale.py`: módulo multiescala (ventanas,
  estadísticas por ventana, dependencia lineal y no lineal: Pearson, Spearman, RV,
  distance correlation, nHSIC y KSG).
- `cmva_extractor_late_fusion.py`: **reconstrucción mínima, NO es el original**. El módulo
  base del autor no se entregó. Esta reconstrucción usa solo numpy y scipy y sirve para
  ejecutar las pruebas y el pipeline; no debe usarse para reportar resultados del autor.
- `run_late_fusion_novelty.py`: ejecuta la fusión tardía, la curva de novedad y el análisis
  multiescala sobre un archivo de audio.
- `make_figures.py`: genera las figuras del póster y `resultados_clave.json` a partir del
  mismo código.
- `tests/`: 19 pruebas de las funciones numéricas y del pipeline.

## Estado

| Componente | Estado |
|---|---|
| Multiescala (HSIC, nHSIC, KSG con desempate, RV bajo petición, guardas) | Probado |
| Módulo base | Reconstrucción; falta el original del autor |
| Audio real `FxMechanRhythm2.wav` | No entregado; la validación usa una señal sintética |
| Repositorio en GitHub | Pendiente: la cuenta no está confirmada |

## Instalación

```bash
python3 -m pip install -r requirements.txt
```

## Pruebas

```bash
python3 -m pytest -q tests
```

Resultado en la versión entregada: `19 passed`.

## Uso

```bash
python3 run_late_fusion_novelty.py ../datos_sinteticos/sintetico_fx_30s.wav --sr 22050 --hop 512
```

El audio se pasa como argumento; ya no hay rutas fijas. La ejecución imprime las ventanas y
dimensiones por escala y bloque, y la longitud de la curva de novedad.

Para regenerar las figuras y las cifras del informe:

```bash
python3 make_figures.py ../datos_sinteticos/sintetico_fx_30s.wav \
  --out ../correccion/poster_figs --json ../correccion/resultados_clave.json
```

## Advertencias

- Las medidas de inferencia deben usar ventanas no solapadas (`stride_ratio = 1.0`). Las
  ventanas solapadas (`stride_ratio = 0.25`) sirven solo para describir.
- HSIC crudo no es comparable entre pares; usar nHSIC.
- KSG necesita desempate (`jitter`) y semilla fija; de lo contrario puede devolver `+inf`
  cuando hay empates.
- Una escala con menos de cuatro ventanas devuelve NaN por diseño.
- La fusión tardía implementada es suma ponderada. La opción llamada "SNF" en el informe
  original no es SNF; no está incluida en esta reconstrucción.

## Autor

Edmar Olivares Soria (SECIHITI, IIMAS-UNAM).
