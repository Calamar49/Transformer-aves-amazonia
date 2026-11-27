# DECISIONS.md

Registro de decisiones del proyecto: qué se decidió, por qué, qué alternativas se consideraron y cuándo. Una entrada nueva por decisión, no se borran las anteriores.

## 2026-11-27: E0 se mueve al Sprint 2

**Qué:** el baseline E0 (AST con backbone congelado, linear probing) se entrena como primer paso del Sprint 2, no del Sprint 1.
**Por qué:** mantener el Sprint 1 limpio como "comprensión del negocio y de los datos + preparación de los datos" (CRISP-ML(Q)), sin ningún modelo entrenado todavía, igual que el proyecto anterior del equipo (tumores cerebrales).
**Alternativas consideradas:** dejar E0 en el Sprint 1 como estaba en el plan original (es barato de entrenar, backbone congelado). Se descartó por consistencia metodológica entre proyectos del equipo.
**Quién:** definido con el usuario en sesión de planificación.

## 2026-11-27: Arquitectura para E4 (arquitectura alternativa)

**Qué:** EfficientNet-B0 preentrenado en ImageNet (`torchvision.models.efficientnet_b0`, pesos `IMAGENET1K_V1`), sobre el espectrograma log-mel duplicado a 3 canales (para reusar los pesos preentrenados sin modificar la primera capa).
**Por qué:** (1) conexión directa con la literatura ya citada (BirdSet compara EfficientNet, ConvNext y AST sobre este mismo dataset como prueba "PER"); (2) implementación simple con `torchvision`, sin dependencias nuevas; (3) mantiene "transfer learning" como punto en común con E0/E1/E2, aislando la arquitectura (Transformer vs. CNN) como la única variable que cambia frente a E2.
**Alternativas consideradas:** PANNs CNN14 (preentrenado en AudioSet, no en ImageNet) sería metodológicamente más limpio (mismo dominio de preentrenamiento), pero requiere un paquete externo (`panns-inference`) fuera de Hugging Face, más riesgo de tiempo en 3.5 semanas. Se deja como posible trabajo futuro o extra si sobra tiempo en el Sprint 2.
**Quién:** definido con el usuario en sesión de planificación.

## 2026-11-27: Entorno de cómputo

**Qué:** entorno virtual local (`.venv`) con PyTorch + CUDA (cu128), igual que el proyecto anterior del equipo.
**Por qué:** hay GPU disponible (NVIDIA RTX 4050 Laptop, 6 GB VRAM), ver `REPORT_NOTES.md` para el detalle de hardware medido.
**Alternativas consideradas:** Colab/Kaggle si la VRAM de 6 GB no alcanza para AST con lotes de 16-32 y precisión mixta; se decidirá al medir el pico real de VRAM en el Sprint 2 (E0).
**Quién:** definido con el usuario en sesión de planificación.
