/**
 * Real-time microphone pitch & energy detector (McLeod NSDF) + MediaRecorder capture.
 */

export interface LivePitchSample {
  f0Hz: number;
  midi: number;
  rms: number;
  clarity: number;
  voiced: boolean;
}

export function detectPitchNSDF(buffer: Float32Array, sampleRate: number): LivePitchSample {
  const n = buffer.length;
  let sumSq = 0;
  let mean = 0;
  for (let i = 0; i < n; i++) {
    mean += buffer[i];
    sumSq += buffer[i] * buffer[i];
  }
  mean /= n;
  const rms = Math.sqrt(sumSq / n);
  if (rms < 0.008) {
    return { f0Hz: 0, midi: 0, rms, clarity: 0, voiced: false };
  }

  const minLag = Math.max(16, Math.floor(sampleRate / 900));
  const maxLag = Math.min(Math.floor(n * 0.6), Math.floor(sampleRate / 75));
  if (maxLag <= minLag) {
    return { f0Hz: 0, midi: 0, rms, clarity: 0, voiced: false };
  }

  const nsdf = new Float32Array(maxLag + 1);
  for (let tau = minLag; tau <= maxLag; tau++) {
    let acf = 0;
    let m = 0;
    const limit = n - tau;
    for (let i = 0; i < limit; i++) {
      const a = buffer[i] - mean;
      const b = buffer[i + tau] - mean;
      acf += a * b;
      m += a * a + b * b;
    }
    nsdf[tau] = m > 1e-10 ? (2 * acf) / m : 0;
  }

  let start = minLag;
  while (start < maxLag && nsdf[start] > 0) start++;
  while (start < maxLag && nsdf[start] <= 0) start++;
  if (start >= maxLag - 2) {
    return { f0Hz: 0, midi: 0, rms, clarity: 0, voiced: false };
  }

  let globalMax = -1;
  for (let i = start; i <= maxLag; i++) {
    if (nsdf[i] > globalMax) globalMax = nsdf[i];
  }
  if (globalMax < 0.45) {
    return { f0Hz: 0, midi: 0, rms, clarity: globalMax, voiced: false };
  }

  const thresh = 0.82 * globalMax;
  let chosen = -1;
  for (let i = start + 1; i < maxLag; i++) {
    if (nsdf[i] >= thresh && nsdf[i] >= nsdf[i - 1] && nsdf[i] >= nsdf[i + 1]) {
      chosen = i;
      break;
    }
  }
  if (chosen < 0) {
    return { f0Hz: 0, midi: 0, rms, clarity: globalMax, voiced: false };
  }

  const alpha = nsdf[chosen - 1];
  const beta = nsdf[chosen];
  const gamma = nsdf[chosen + 1];
  const denom = alpha - 2 * beta + gamma;
  const shift = Math.abs(denom) > 1e-9 ? Math.max(-0.5, Math.min(0.5, (0.5 * (alpha - gamma)) / denom)) : 0;
  const lag = chosen + shift;
  const f0Hz = sampleRate / lag;
  if (f0Hz < 70 || f0Hz > 950) {
    return { f0Hz: 0, midi: 0, rms, clarity: globalMax, voiced: false };
  }
  const midi = 69 + 12 * Math.log2(f0Hz / 440);
  return { f0Hz, midi, rms, clarity: globalMax, voiced: true };
}

export function midiToNoteName(midi: number): string {
  if (!midi || midi <= 0) return "--";
  const names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
  const rounded = Math.round(midi);
  const name = names[((rounded % 12) + 12) % 12];
  const octave = Math.floor(rounded / 12) - 1;
  return `${name}${octave}`;
}

export function octaveFoldedCentsDiff(userMidi: number, refMidi: number): number {
  const rawCents = (userMidi - refMidi) * 100;
  return ((((rawCents + 600) % 1200) + 1200) % 1200) - 600;
}
