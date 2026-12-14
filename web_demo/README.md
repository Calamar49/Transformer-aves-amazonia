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
- `model/`: **no esta en git** (el archivo `.onnx` pesa 345 MB, mas que el limite de 100 MB de
  GitHub). Generarlo con `python scripts/export_onnx.py --experimento e2 --usuario cuchuyrrumi`
  y copiarlo a `web_demo/model/e2_ast_fp32.onnx` antes de desplegar.

## Por que el modelo NO esta cuantizado aqui

Se probo primero con el checkpoint cuantizado a int8 (90 MB, el mismo que se uso para medir si
entraba en un servidor con 512 MB de RAM), pero el runtime WASM de `onnxruntime-web` no soporta
el operador `ConvInteger` que usa la cuantizacion dinamica (error real, no teorico, visto en la
consola del navegador). En el navegador no hay un limite de RAM tipo "512 MB de un plan gratis":
es la memoria del dispositivo de quien lo usa, asi que se uso el modelo sin cuantizar (fp32,
345 MB de descarga la primera vez, despues queda cacheado por el navegador).

## Como desplegar en Netlify

1. Genera el modelo (ver arriba) y confirma que `web_demo/model/e2_ast_fp32.onnx` existe.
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
