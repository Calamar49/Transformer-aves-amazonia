let especies = [];
let sesionOrt = null;
let audioFile = null;
let historial = JSON.parse(localStorage.getItem("historialRegistros") || "[]");

document.querySelectorAll(".nav-item").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav-item").forEach(b => b.classList.remove("activo"));
    document.querySelectorAll(".panel").forEach(p => p.classList.remove("activo"));
    btn.classList.add("activo");
    document.getElementById("panel-" + btn.dataset.tab).classList.add("activo");
    if (btn.dataset.tab === "historial") dibujarHistorial();
  });
});

document.getElementById("umbral").addEventListener("input", (e) => {
  document.getElementById("umbralValor").textContent = e.target.value;
});

function fichaEspecieHTML(sp, prob) {
  const probHTML = prob !== undefined ? `<div class="prob">${(prob * 100).toFixed(1)}%</div>` : "";
  return `<div class="ficha-especie-card">
    <span class="codigo">${sp.code}</span>
    <div class="comun">${sp.common_name}</div>
    <div class="cientifico">${sp.scientific_name}</div>
    ${probHTML}
  </div>`;
}

async function iniciar() {
  const estado = document.getElementById("estado");
  estado.textContent = "Cargando lista de especies...";
  const resp = await fetch("species.json");
  especies = await resp.json();

  const contCatalogo = document.getElementById("fichasCatalogo");
  contCatalogo.innerHTML = especies.map(sp => fichaEspecieHTML(sp)).join("");

  estado.textContent = "Cargando modelo (90 MB, puede tardar la primera vez)...";
  sesionOrt = await ort.InferenceSession.create("model/e2_ast_matmul_int8.onnx", { executionProviders: ["wasm"] });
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

function dibujarEspectrograma(espectro) {
  const { datos, framesReales, numMelBins } = espectro;
  const canvas = document.getElementById("espectrograma");
  const ctx = canvas.getContext("2d");
  const ancho = Math.max(1, Math.round(500 * framesReales / 1024)), alto = numMelBins;
  canvas.width = ancho; canvas.height = alto;
  const img = ctx.createImageData(ancho, alto);
  let minV = Infinity, maxV = -Infinity;
  for (let t = 0; t < framesReales; t++) {
    for (let m = 0; m < numMelBins; m++) {
      const v = datos[t * numMelBins + m];
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
  }
  for (let x = 0; x < ancho; x++) {
    const t = Math.min(framesReales - 1, Math.floor(x / ancho * framesReales));
    for (let y = 0; y < alto; y++) {
      const m = alto - 1 - y;
      const v = datos[t * numMelBins + m];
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

function guardarEnHistorial(nombreArchivo, duracion, nVentanas, resultados) {
  historial.unshift({
    fecha: new Date().toLocaleString("es-PE"),
    archivo: nombreArchivo,
    duracion: duracion.toFixed(1),
    nVentanas,
    especies: resultados.map(r => ({ code: r.code, common_name: r.common_name, scientific_name: r.scientific_name, prob: r.prob })),
  });
  historial = historial.slice(0, 50);
  localStorage.setItem("historialRegistros", JSON.stringify(historial));
}

function dibujarHistorial() {
  const cont = document.getElementById("listaHistorial");
  if (historial.length === 0) {
    cont.innerHTML = '<p class="vacio">Todavía no hay registros. Ve a "Nuevo registro" para analizar un clip.</p>';
    return;
  }
  cont.innerHTML = historial.map((r, i) => {
    const especiesHTML = r.especies.length
      ? `<div class="grid-fichas">${r.especies.map(sp => fichaEspecieHTML(sp, sp.prob)).join("")}</div>`
      : '<p class="vacio">Ninguna especie superó el umbral en este registro.</p>';
    return `<div class="ficha-registro">
      <div class="encabezado-ficha">
        <span class="num-registro">Registro #${historial.length - i}: ${r.archivo}</span>
        <span class="fecha">${r.fecha} · ${r.nVentanas} ventana(s), ${r.duracion} s</span>
      </div>
      <div style="margin-top:10px;">${especiesHTML}</div>
    </div>`;
  }).join("");
}

document.getElementById("botonLimpiarHistorial").addEventListener("click", () => {
  historial = [];
  localStorage.removeItem("historialRegistros");
  dibujarHistorial();
});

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

      const tensor = new ort.Tensor("float32", entrada.datos, [1, 1024, 128]);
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

    const contResultado = document.getElementById("fichasResultado");
    contResultado.innerHTML = resultados.length
      ? resultados.map(r => fichaEspecieHTML(r, r.prob)).join("")
      : '<p class="vacio">Ninguna especie superó el umbral elegido.</p>';

    guardarEnHistorial(audioFile.name, duracion, nVentanas, resultados);

    estado.textContent = `${nVentanas} ventana(s) de ${windowS} s analizadas (clip de ${duracion.toFixed(1)} s). Guardado en el historial.`;
  } catch (err) {
    estado.textContent = "Error: " + err.message;
    console.error(err);
  }
  boton.disabled = false;
});

iniciar();
