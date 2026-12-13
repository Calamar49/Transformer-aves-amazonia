let especies = [];
let sesionOrt = null;
let audioFile = null;

document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("activo"));
    document.querySelectorAll(".panel").forEach(p => p.classList.remove("activo"));
    btn.classList.add("activo");
    document.getElementById("panel-" + btn.dataset.tab).classList.add("activo");
  });
});

document.getElementById("umbral").addEventListener("input", (e) => {
  document.getElementById("umbralValor").textContent = e.target.value;
});

async function iniciar() {
  const estado = document.getElementById("estado");
  estado.textContent = "Cargando lista de especies...";
  const resp = await fetch("species.json");
  especies = await resp.json();

  const tbody = document.querySelector("#tablaCatalogo tbody");
  for (const sp of especies) {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${sp.code}</td><td>${sp.common_name}</td><td><i>${sp.scientific_name}</i></td>`;
    tbody.appendChild(tr);
  }

  estado.textContent = "Cargando modelo (345 MB, puede tardar la primera vez)...";
  sesionOrt = await ort.InferenceSession.create("model/e2_ast_fp32.onnx", { executionProviders: ["wasm"] });
  estado.textContent = "Listo. Sube un clip de audio de al menos 5 segundos.";
  document.getElementById("botonAnalizar").disabled = false;
}

document.getElementById("audioInput").addEventListener("change", (e) => {
  audioFile = e.target.files[0] || null;
});

async function decodificarYRemuestrear(file, sampleRateObjetivo) {
  const arrayBuffer = await file.arrayBuffer();
  const ctxTemporal = new (window.AudioContext || window.webkitAudioContext)();
  const audioBuffer = await ctxTemporal.decodeAudioData(arrayBuffer);
  const duracion = audioBuffer.duration;
  const offlineCtx = new OfflineAudioContext(1, Math.ceil(duracion * sampleRateObjetivo), sampleRateObjetivo);
  const fuente = offlineCtx.createBufferSource();
  fuente.buffer = audioBuffer;
  fuente.connect(offlineCtx.destination);
  fuente.start(0);
  const renderizado = await offlineCtx.startRendering();
  return { datos: renderizado.getChannelData(0), duracion };
}

function dibujarEspectrograma(espectro1024x128) {
  const canvas = document.getElementById("espectrograma");
  const ctx = canvas.getContext("2d");
  const ancho = 500, alto = 128;
  canvas.width = ancho; canvas.height = alto;
  const img = ctx.createImageData(ancho, alto);
  let minV = Infinity, maxV = -Infinity;
  for (let i = 0; i < espectro1024x128.length; i++) {
    if (espectro1024x128[i] < minV) minV = espectro1024x128[i];
    if (espectro1024x128[i] > maxV) maxV = espectro1024x128[i];
  }
  for (let x = 0; x < ancho; x++) {
    const t = Math.floor(x / ancho * 1024);
    for (let y = 0; y < alto; y++) {
      const m = alto - 1 - y;
      const v = espectro1024x128[t * 128 + m];
      const norm = (v - minV) / (maxV - minV + 1e-9);
      const idx = (y * ancho + x) * 4;
      img.data[idx] = Math.floor(norm * 255);
      img.data[idx + 1] = Math.floor(norm * 100);
      img.data[idx + 2] = Math.floor(norm * 150);
      img.data[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}

document.getElementById("botonAnalizar").addEventListener("click", async () => {
  const estado = document.getElementById("estado");
  const boton = document.getElementById("botonAnalizar");
  if (!audioFile) { estado.textContent = "Sube un archivo de audio primero."; return; }

  boton.disabled = true;
  estado.textContent = "Decodificando audio...";
  try {
    const { datos, duracion } = await decodificarYRemuestrear(audioFile, 16000);
    const windowS = 5.0;
    if (duracion < windowS) {
      estado.textContent = `El clip dura ${duracion.toFixed(1)} s; se necesitan al menos ${windowS} s.`;
      boton.disabled = false;
      return;
    }
    const nFramesVentana = Math.round(windowS * 16000);
    const nVentanas = Math.floor(datos.length / nFramesVentana);

    const probsMaximas = new Float32Array(especies.length);
    let primerEspectro = null;

    for (let i = 0; i < nVentanas; i++) {
      estado.textContent = `Analizando ventana ${i + 1}/${nVentanas}...`;
      const trozo = datos.subarray(i * nFramesVentana, (i + 1) * nFramesVentana);
      const entrada = window.calcularEspectrogramaAST(trozo);
      if (!primerEspectro) primerEspectro = entrada;

      const tensor = new ort.Tensor("float32", entrada, [1, 1024, 128]);
      const salida = await sesionOrt.run({ input_values: tensor });
      const logits = salida.logits.data;
      for (let j = 0; j < especies.length; j++) {
        const prob = 1 / (1 + Math.exp(-logits[j]));
        if (prob > probsMaximas[j]) probsMaximas[j] = prob;
      }
    }

    dibujarEspectrograma(primerEspectro);

    const umbral = parseFloat(document.getElementById("umbral").value);
    const resultados = [];
    for (let j = 0; j < especies.length; j++) {
      if (probsMaximas[j] >= umbral) resultados.push({ ...especies[j], prob: probsMaximas[j] });
    }
    resultados.sort((a, b) => b.prob - a.prob);

    const tbody = document.querySelector("#tablaResultados tbody");
    tbody.innerHTML = "";
    for (const r of resultados) {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td>${r.code}</td><td>${r.common_name}</td><td><i>${r.scientific_name}</i></td><td>${(r.prob * 100).toFixed(1)}%</td>`;
      tbody.appendChild(tr);
    }
    estado.textContent = `${nVentanas} ventana(s) de ${windowS} s analizadas (clip de ${duracion.toFixed(1)} s).`;
  } catch (err) {
    estado.textContent = "Error: " + err.message;
    console.error(err);
  }
  boton.disabled = false;
});

iniciar();
