// Reimplementacion en JavaScript del espectrograma log-mel estilo Kaldi que usa
// ASTFeatureExtractor de Hugging Face. Validada contra torchaudio.compliance.kaldi.fbank
// en Python (diferencia maxima 0.0094 sobre un caso real). Parametros fijos: 16kHz,
// ventana hanning, 128 bandas mel, trama 25ms, salto 10ms, preenfasis 0.97.

function hzAMel(hz) {
  return 1127.0 * Math.log(1.0 + hz / 700.0);
}
function melAHz(mel) {
  return 700.0 * (Math.exp(mel / 1127.0) - 1.0);
}

function construirBancoMel(numBins, nFft, sampleRate, lowFreq, highFreq) {
  const numFftBins = nFft / 2 + 1;
  const nyquist = sampleRate / 2.0;
  const melLow = hzAMel(lowFreq);
  const melHigh = hzAMel(highFreq);
  const melPuntos = new Float64Array(numBins + 2);
  for (let i = 0; i < numBins + 2; i++) {
    melPuntos[i] = melLow + (melHigh - melLow) * i / (numBins + 1);
  }
  const hzPuntos = melPuntos.map(melAHz);
  const binFreqs = new Float64Array(numFftBins);
  for (let k = 0; k < numFftBins; k++) binFreqs[k] = k * nyquist / (numFftBins - 1);

  const filtros = [];
  for (let m = 0; m < numBins; m++) {
    const left = hzPuntos[m], center = hzPuntos[m + 1], right = hzPuntos[m + 2];
    const fila = new Float64Array(numFftBins);
    for (let k = 0; k < numFftBins; k++) {
      const f = binFreqs[k];
      if (f > left && f < right) {
        fila[k] = f <= center ? (f - left) / (center - left) : (right - f) / (right - center);
      }
    }
    filtros.push(fila);
  }
  return filtros;
}

function ventanaHanningKaldi(frameLength) {
  const w = new Float64Array(frameLength);
  for (let i = 0; i < frameLength; i++) {
    w[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (frameLength - 1));
  }
  return w;
}

// FFT radix-2 Cooley-Tukey in-place (n debe ser potencia de 2). re/im son Float64Array.
function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = -2 * Math.PI / len;
    const wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let curWr = 1, curWi = 0;
      for (let j = 0; j < len / 2; j++) {
        const ur = re[i + j], ui = im[i + j];
        const vr = re[i + j + len / 2] * curWr - im[i + j + len / 2] * curWi;
        const vi = re[i + j + len / 2] * curWi + im[i + j + len / 2] * curWr;
        re[i + j] = ur + vr; im[i + j] = ui + vi;
        re[i + j + len / 2] = ur - vr; im[i + j + len / 2] = ui - vi;
        const nextWr = curWr * wr - curWi * wi;
        const nextWi = curWr * wi + curWi * wr;
        curWr = nextWr; curWi = nextWi;
      }
    }
  }
}

function siguientePotenciaDe2(n) {
  let p = 1;
  while (p < n) p *= 2;
  return p;
}

// waveform: Float32Array a 16kHz, en [-1, 1] (como da decodeAudioData/OfflineAudioContext).
// Devuelve Float32Array plano de forma [numFrames * numMelBins], mas numFrames.
function fbank(waveform, sampleRate = 16000, numMelBins = 128) {
  const frameLengthMs = 25.0, frameShiftMs = 10.0, preemph = 0.97;
  const lowFreq = 20.0, highFreq = sampleRate / 2.0;

  const frameLength = Math.round(sampleRate * frameLengthMs / 1000.0);
  const frameShift = Math.round(sampleRate * frameShiftMs / 1000.0);
  const nFft = siguientePotenciaDe2(frameLength);

  const numSamples = waveform.length;
  const numFrames = numSamples >= frameLength ? 1 + Math.floor((numSamples - frameLength) / frameShift) : 0;

  const ventana = ventanaHanningKaldi(frameLength);
  const melFiltros = construirBancoMel(numMelBins, nFft, sampleRate, lowFreq, highFreq);

  const salida = new Float32Array(numFrames * numMelBins);

  for (let t = 0; t < numFrames; t++) {
    const inicio = t * frameShift;
    const frame = new Float64Array(frameLength);
    let suma = 0;
    for (let i = 0; i < frameLength; i++) {
      frame[i] = waveform[inicio + i];
      suma += frame[i];
    }
    const media = suma / frameLength;
    for (let i = 0; i < frameLength; i++) frame[i] -= media;

    for (let i = frameLength - 1; i > 0; i--) frame[i] -= preemph * frame[i - 1];
    frame[0] -= preemph * frame[0];

    for (let i = 0; i < frameLength; i++) frame[i] *= ventana[i];

    const re = new Float64Array(nFft);
    const im = new Float64Array(nFft);
    for (let i = 0; i < frameLength; i++) re[i] = frame[i];
    fft(re, im);

    const numFftBins = nFft / 2 + 1;
    const potencia = new Float64Array(numFftBins);
    for (let k = 0; k < numFftBins; k++) potencia[k] = re[k] * re[k] + im[k] * im[k];

    for (let m = 0; m < numMelBins; m++) {
      let energia = 0;
      const filtro = melFiltros[m];
      for (let k = 0; k < numFftBins; k++) energia += filtro[k] * potencia[k];
      energia = Math.max(energia, 1.192092955078125e-07);
      salida[t * numMelBins + m] = Math.log(energia);
    }
  }

  return { datos: salida, numFrames, numMelBins };
}

if (typeof module !== "undefined") {
  module.exports = { fbank };
}

window.calcularEspectrogramaAST = function (waveform16k) {
  const { datos, numFrames, numMelBins } = fbank(waveform16k, 16000, 128);
  const maxLength = 1024;
  const salida = new Float32Array(maxLength * numMelBins);
  const mean = -4.2677393, std = 4.5689974;
  const framesACopiar = Math.min(numFrames, maxLength);
  for (let t = 0; t < framesACopiar; t++) {
    for (let m = 0; m < numMelBins; m++) {
      const v = datos[t * numMelBins + m];
      salida[t * numMelBins + m] = (v - mean) / (std * 2);
    }
  }
  // el resto queda en 0, que es exactamente (0 - mean)/(std*2) ya normalizado? NO:
  // en python el padding es ANTES de normalizar (con feats=0), luego se normaliza todo
  // junto, asi que las filas de relleno tambien pasan por (0-mean)/(std*2), no quedan en 0.
  const valorRelleno = (0 - mean) / (std * 2);
  for (let t = framesACopiar; t < maxLength; t++) {
    for (let m = 0; m < numMelBins; m++) {
      salida[t * numMelBins + m] = valorRelleno;
    }
  }
  return { datos: salida, framesReales: framesACopiar, numMelBins };
};
