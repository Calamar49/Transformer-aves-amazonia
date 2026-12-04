# Plan detallado del Sprint 2: E0, E1, E2, E4 (uno por integrante)

Este documento existe por una razón concreta: **E0, E1, E2 y E4 se van a entrenar en 4 computadoras distintas, por 4 personas distintas, y al final hay que poder compararlos entre sí.** Si cada quien ajusta algo "a su manera" (otra semilla, otro tamaño de lote, otra forma de medir la métrica), la comparación deja de ser válida. Por eso este plan fija **todo lo que debe ser idéntico** entre los 4, y dice **solo lo que cambia** en cada uno.

## Regla de oro: no tocar nada de la sección "Lo que es igual para todos" sin avisar al equipo

Si alguien necesita cambiar algo de ahí (por ejemplo, porque su computadora no tiene suficiente VRAM), **no lo cambie en silencio**: avísenlo en el grupo y se documenta en `DECISIONS.md`, porque afecta la validez de la comparación de los 4.

---

## 1. Lo que es igual para todos (no se toca)

### 1.1 Mismo código fuente, mismo commit

Antes de entrenar, cada persona debe:
```bash
git pull origin main
git log -1 --oneline   # confirmar que los 4 están en el MISMO commit antes de entrenar
```
Si alguien entrena con una versión distinta del código (`src/data.py`, `scripts/make_windows.py`, etc.), sus resultados no son comparables con los demás. Anoten el commit exacto en su resultado.

### 1.2 Mismo dataset y mismas ventanas

Cada persona descarga el dataset y genera sus propias ventanas con:
```bash
python scripts/download_data.py
python scripts/analyze_annotations.py --propose-splits
python scripts/make_windows.py
```
Esto es seguro de repetir en cada máquina (no es azaroso: mismas anotaciones + mismo código = mismo resultado exacto). **Para confirmarlo**, cada persona corre esto y comparte el resultado en el grupo antes de entrenar:
```bash
python -c "import hashlib; print(hashlib.sha256(open('outputs/windows/windows.parquet','rb').read()).hexdigest())"
```
Si el hash de los 4 no coincide exactamente, algo está mal (dataset distinto, código distinto, o la partición de `configs/default.yaml` fue editada): **no entrenen hasta resolverlo**.

**Aviso importante (probado el 03/12/2026):** el hash del archivo `.parquet` puede diferir entre máquinas con distintas versiones de `pandas`/`pyarrow` (son detalles internos del formato, no de los datos). Si el hash no coincide, antes de alarmarse comparen el **contenido** con este script, que sí es una verificación confiable:
```python
import pandas as pd
df = pd.read_parquet('outputs/windows/windows.parquet').sort_values(['filename','start_s']).reset_index(drop=True)
label_mask_cols = [c for c in df.columns if c.startswith('label_') or c.startswith('mask_')]
print(df[label_mask_cols].sum().to_string())
```
Si estas sumas coinciden entre los 4, los datos son idénticos aunque el hash del archivo no lo sea.

### 1.3 Misma partición (ya fijada, no se cambia)

De `configs/default.yaml`:
```yaml
splits:
  train_sites: [S01, S04, S05, S10]
  val_sites: [S02]
  test_sites: [S06, S08]
```

### 1.4 Mismos hiperparámetros de entrenamiento (salvo lo que cada experimento cambia a propósito, ver sección 2)

| Parámetro | Valor fijo |
|---|---|
| Semilla principal | 42 (y 123, 2024 si el cómputo alcanza para las 3) |
| Tamaño de lote (batch) | 16 |
| Épocas máximas | 15 |
| Optimizador | AdamW |
| Weight decay | 0.01 |
| Precisión mixta | Sí (`fp16`/`bf16` según la GPU) |
| Parada temprana | Sobre `val_cmap`, paciencia 3 épocas |
| Aumento de datos | SpecAugment (máscara de tiempo 60, máscara de frecuencia 24) |
| Pérdida | `BCEWithLogitsLoss` con máscara (ver sección 3) |

**Si tu GPU no soporta lote 16:** no entrenes con un lote más chico en silencio. Usa acumulación de gradiente (por ejemplo, lote real de 8 acumulando 2 pasos, o lote de 4 acumulando 4 pasos) para que el lote **efectivo** siga siendo 16. Avisa en el grupo qué tuviste que hacer.

**Si no tienes GPU o es insuficiente:** usa Google Colab o Kaggle con esta misma configuración (ver riesgo ya anotado en `PLAN.md`).

### 1.5 Mismas métricas, calculadas con el mismo código

Todos evalúan con el mismo script (`src/evaluate.py`, se entrega en los próximos días) para que el cálculo de cmAP, AUROC, F1 macro y top-1 sea idéntico. **Nadie calcula sus propias métricas a mano o con su propio código**: eso es justamente lo que rompe la comparación.

| Métrica | Partición donde se calcula | Nota |
|---|---|---|
| cmAP (media de AP por clase) | Validación (para elegir el mejor punto de control) y prueba (resultado final) | Métrica principal |
| AUROC macro | Validación y prueba | |
| F1 macro | Validación y prueba | El umbral se elige **solo con validación**, nunca con prueba |
| Top-1 | Validación y prueba | |
| AP por especie y por sitio | Prueba | Para el análisis de errores del Sprint 3 |
| VRAM pico, tiempo por época, latencia por ventana | Durante el propio entrenamiento | Cada quien mide el de su máquina |

### 1.6 Mismo formato de resultado

Cada persona entrega su resultado como una fila (o varias, si corre más de una semilla) en `outputs/results.csv`, con las mismas columnas para los 4 experimentos (arquitectura, hiperparámetros, métricas de validación y prueba, costo computacional, commit usado, semilla). El formato exacto de columnas se fija cuando se entregue `src/train.py` (próximo paso), para que lo use todo el mundo igual.

---

## 2. Lo que cambia en cada experimento (y solo esto)

| | E0 (Joseph) | E1 (Frank) | E2 (tú) | E4 (Brayan) |
|---|---|---|---|---|
| **Arquitectura base** | AST (`MIT/ast-finetuned-audioset-10-10-0.4593`) | AST (igual) | AST (igual) | EfficientNet-B0 (`torchvision`, pesos `IMAGENET1K_V1`) |
| **Qué parte se entrena** | Solo la cabeza nueva (clasificador a 29 clases) | Cabeza + últimos N bloques del backbone (probar N=2 y N=4) | Cabeza + **todo** el backbone | Toda la red (no hay nada preentrenado congelado) |
| **Parámetros entrenables aprox.** | ~22,300 (solo la cabeza: 768×29 + sesgo) | ~14.2M (N=2) o ~28.4M (N=4), de los 85M del backbone, más la cabeza | 86.2M (modelo completo) | Todos los de EfficientNet-B0 (~4M) |
| **Tasa de aprendizaje backbone** | No aplica (congelado) | 2.0e-5 (igual que E2, en los bloques que sí se entrenan) | 2.0e-5 | 2.0e-5 (incluye toda la red, ya que no hay backbone separado congelado) |
| **Tasa de aprendizaje cabeza** | 1.0e-3 | 1.0e-3 | 1.0e-3 | 1.0e-3 |
| **Entrada al modelo** | Espectrograma log-mel (1024×128), tal como lo entrega `src/data.py` | Igual | Igual | El mismo espectrograma, **duplicado a 3 canales** (ver `DECISIONS.md`, 27/11/2026) |
| **Checkpoint de partida** | `MIT/ast-finetuned-audioset-10-10-0.4593` | Igual | Igual | `efficientnet_b0(weights=IMAGENET1K_V1)` de `torchvision` |
| **Qué demuestra** | El piso: AST sin ajustar no sirve para estas 29 especies | Punto intermedio: ¿ajustar solo una parte ya alcanza? | El modelo que la hipótesis predice como ganador | Si el Transformer (E2) realmente le gana a una CNN clásica |

Todo lo demás (datos, partición, lote, épocas, pérdida, métricas) es exactamente igual que en la sección 1.

---

## 3. Un riesgo compartido que hay que resolver ANTES de que las 4 personas entrenen

`ASTForAudioClassification` (la clase de Hugging Face que usan E0/E1/E2) calcula su propia pérdida internamente, pero **no está confirmado todavía si maneja multietiqueta de la forma que necesitamos** (con máscara por especie). Antes de que cualquiera de las 4 personas empiece a entrenar en serio, hay que:

1. Verificar con una prueba pequeña (pocas ventanas, pocas épocas) que la pérdida se comporta como `BCEWithLogitsLoss` con máscara, no como entropía cruzada de una sola clase.
2. Si no es así, implementar la pérdida propia (ya anticipado como plan B en `PLAN.md`).
3. Una vez resuelto, esa misma solución (la clase/función de pérdida) la usan los 4, para que sea idéntica.

Este paso lo estoy haciendo ahora mismo (quedó a medias cuando me preguntaste por la lista de experimentos); en cuanto esté resuelto, lo documento en `DECISIONS.md` y se las paso para que empiecen.

---

## 4. Orden sugerido para las 4 personas

1. **Joseph (E0) entrena primero.** Es el más barato y el que valida que todo el pipeline (datos, pérdida, métricas) funciona de punta a punta. Si algo está mal en la configuración compartida, mejor descubrirlo aquí, antes de que las otras 3 personas pierdan tiempo de GPU.
2. En cuanto E0 corra sin errores y el formato de `outputs/results.csv` quede confirmado, **Frank (E1), tú (E2) y Brayan (E4) entrenan en paralelo**, ya que no dependen entre sí.

## 5. Asignación final

| Experimento | Integrante |
|---|---|
| E0 | Joseph |
| E1 | Frank |
| E2 | Tú (Cuchuyrrumi) |
| E4 | Brayan |

## 6. Checklist antes de empezar a entrenar (cada persona)

- [ ] `git pull`, confirmar mismo commit que el resto del equipo.
- [ ] Generar `windows.parquet` y comparar el hash SHA-256 con los demás.
- [ ] Confirmar que `configs/default.yaml` no fue editado sin avisar.
- [ ] Medir y anotar GPU/VRAM disponible (`nvidia-smi`) antes de entrenar.
- [ ] Usar exactamente la configuración de la sección 2 para su experimento.
- [ ] Guardar su fila de resultado en `outputs/results.csv` con el commit, la semilla y el costo computacional medido.
