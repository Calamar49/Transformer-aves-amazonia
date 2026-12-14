# Demo 100% navegador (sin servidor)

**Desplegada en: https://amazonia-aves.netlify.app/**

Version estatica de la demo: todo el preprocesamiento de audio y la inferencia corren en el
navegador del usuario con `onnxruntime-web`, no se sube ningun audio a ningun servidor. Pensada
para alojarse gratis en un host de sitios estaticos (Netlify, GitHub Pages, Vercel estatico).

## Por que existe esta version (y no solo app.py)

`app.py` (Gradio) necesita un servidor Python corriendo; los planes gratis de Render/Hugging
Face Spaces o no alcanzan de RAM (el modelo + transformers + torch pasan los 512 MB del plan
gratis) o piden una suscripcion de pago para correr codigo Python. Esta version evita el
problema por completo: nunca corre nada en un servidor.

## Archivos

- `index.html` / `app.js`: interfaz (pestañas Identificar / Catalogo / Acerca).
- `fbank.js`: reimplementacion en JavaScript del espectrograma log-mel estilo Kaldi que usa
  `ASTFeatureExtractor` de Hugging Face (ver `scripts/export_onnx.py` y el modulo
  `src/data.py` para la version en Python). **Validada contra la version real en Python**:
  diferencia maxima de 4.8e-7 en el espectrograma, y las mismas conclusiones en los casos de
  prueba conocidos (ver `DECISIONS.md`, 13/12/2026).
- `species.json`: las 29 especies (codigo, nombre comun, nombre cientifico), generado desde
  `outputs/eda/selected_species.csv`.
- `model/`: **no esta en git** (el archivo `.onnx` pesa 90 MB). Generarlo con:
  ```bash
  python scripts/export_onnx.py --experimento e2 --usuario cuchuyrrumi
  python scripts/quantize_onnx.py --entrada outputs/onnx/e2_ast.onnx --salida outputs/onnx/e2_ast_matmul_int8.onnx
  ```
  y copiar el resultado a `web_demo/model/e2_ast_matmul_int8.onnx` antes de desplegar.

## Cuantizacion: por que solo las capas MatMul (14/12/2026)

El modelo exportado sin cuantizar pesaba 345 MB, lo que hacia que la primera carga en el
navegador tardara varios minutos en conexiones lentas. Se probaron tres formas de reducirlo:

1. **Cuantizacion dinamica completa (formato QOperator, todas las capas)**: baja a 90 MB, pero
   genera el operador `ConvInteger` para la unica capa Conv (la de patch embedding), que el
   runtime WASM de `onnxruntime-web` no implementa (error real visto en la consola del
   navegador, no teorico).
2. **Cuantizacion estatica (formato QDQ, pesos y activaciones) con calibracion real**: no genera
   `ConvInteger` y corre en el navegador, pero degrada demasiado la precision: diferencia de
   probabilidad de hasta 0.97 frente al modelo original en una muestra de ventanas reales de
   prueba (un transformer con LayerNorm/Softmax/Erf es sensible a cuantizar activaciones con
   pocas muestras de calibracion).
3. **Cuantizacion dinamica solo de las capas MatMul** (`scripts/quantize_onnx.py`, dejando Conv
   y Gemm en fp32): tambien baja a 90 MB (la mayoria de los parametros del transformer estan en
   las 96 capas MatMul), no genera `ConvInteger` (solo `MatMulInteger`, que si soporta
   `onnxruntime-web`), y mantiene la precision: diferencia de probabilidad maxima 0.12, media
   0.04, top-1 igual en 14/15 ventanas de prueba reales frente al modelo fp32. **Esta es la
   opcion usada.** Probado en el navegador (Chromium, backend wasm) con el caso conocido
   `meapar_S06_3095.wav`: 99.9%, identico al resultado con fp32.

En el navegador no hay un limite de RAM tipo "512 MB de un plan gratis" (es la memoria del
dispositivo de quien lo usa), pero un modelo mas chico siempre reduce el tiempo de descarga
inicial, que es lo que mas se nota al abrir la demo por primera vez.

## Como desplegar en Netlify

1. Genera el modelo (ver arriba) y confirma que `web_demo/model/e2_ast_matmul_int8.onnx` existe.
2. Ve a [app.netlify.com/drop](https://app.netlify.com/drop).
3. Arrastra la carpeta `web_demo/` completa (con `model/` adentro) a esa pagina.
4. Netlify da una URL fija de inmediato (tipo `nombre-al-azar.netlify.app`), gratis, sin
   necesitar cuenta para el primer despliegue de prueba (para que la URL no cambie si
   actualizas el sitio despues, si conviene crear una cuenta gratis).

## Como probarlo localmente antes de subirlo

Necesita servirse por HTTP (no sirve abrir `index.html` directo con doble clic, `fetch()` no
funciona con `file://`):

```powershell
cd web_demo
python -m http.server 8765
```

Y abrir `http://localhost:8765` en el navegador.
