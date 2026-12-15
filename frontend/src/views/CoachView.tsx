import React, { useEffect, useRef, useState } from "react";
import { Brain, LineChart, Mic, RefreshCw, Sparkles, Volume2 } from "lucide-react";
import { api } from "../api";
import { detectPitchNSDF, midiToNoteName, octaveFoldedCentsDiff } from "../audio/livePitch";
import type { CoachSummary } from "../types";

const DRILL_NOTES = [
  { name: "Dó4 (C4)", freq: 261.63, midi: 60 },
  { name: "Ré4 (D4)", freq: 293.66, midi: 62 },
  { name: "Mi4 (E4)", freq: 329.63, midi: 64 },
  { name: "Sol4 (G4)", freq: 392.0, midi: 67 },
  { name: "Lá4 (A4)", freq: 440.0, midi: 69 },
];

const PILLAR_LABEL: Record<string, string> = {
  pitch: "Afinada",
  rhythm: "Ritmada",
  energy: "Empolgação",
  lyrics: "Letra / Dicção",
};

export function CoachView({ refreshKey }: { refreshKey: number }) {
  const [summary, setSummary] = useState<CoachSummary | null>(null);
  const [retraining, setRetraining] = useState(false);

  // Interactive Pitch Trainer state
  const [noteIdx, setNoteIdx] = useState(0);
  const [trainingMic, setTrainingMic] = useState(false);
  const [sungNote, setSungNote] = useState("--");
  const [centsOff, setCentsOff] = useState<number | null>(null);
  const [holdPct, setHoldPct] = useState(0);

  const ctxRef = useRef<AudioContext | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number>(0);

  async function loadSummary() {
    try {
      const data = await api.getCoachSummary();
      setSummary(data);
    } catch {
      // ignore if not logged in
    }
  }

  useEffect(() => {
    loadSummary();
    return () => stopTrainer();
  }, [refreshKey]);

  function playTargetTone(freq: number) {
    const ctx = new AudioContext();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "triangle";
    osc.frequency.value = freq;
    gain.gain.setValueAtTime(0.001, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.18, ctx.currentTime + 0.05);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 1.2);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + 1.25);
  }

  async function toggleTrainerMic() {
    if (trainingMic) {
      stopTrainer();
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;
      const ctx = new AudioContext();
      ctxRef.current = ctx;
      const src = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 2048;
      src.connect(analyser);
      setTrainingMic(true);
      const buf = new Float32Array(2048);

      const loop = () => {
        analyser.getFloatTimeDomainData(buf);
        const s = detectPitchNSDF(buf, ctx.sampleRate);
        if (s.voiced) {
          setSungNote(midiToNoteName(s.midi));
          const target = DRILL_NOTES[noteIdx].midi;
          const diff = octaveFoldedCentsDiff(s.midi, target);
          setCentsOff(Math.round(diff));
          if (Math.abs(diff) <= 45) {
            setHoldPct((p) => Math.min(100, p + 2.5));
          }
        } else {
          setSungNote("--");
          setCentsOff(null);
        }
        rafRef.current = requestAnimationFrame(loop);
      };
      rafRef.current = requestAnimationFrame(loop);
    } catch {
      alert("Permita o acesso ao microfone para usar o Treinador de Afinação.");
    }
  }

  function stopTrainer() {
    cancelAnimationFrame(rafRef.current);
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (ctxRef.current && ctxRef.current.state !== "closed") {
      ctxRef.current.close().catch(() => {});
    }
    ctxRef.current = null;
    setTrainingMic(false);
  }

  async function handleRetrain() {
    setRetraining(true);
    try {
      await api.retrainML();
      await loadSummary();
    } finally {
      setRetraining(false);
    }
  }

  const ml = summary?.ml_model;
  const hist = summary?.history || [];

  return (
    <div className="space-y-6">
      <div className="glass-card rounded-3xl p-6 border border-white/10">
        <h1 className="text-2xl font-extrabold text-white flex items-center gap-2.5">
          <Brain className="w-7 h-7 text-violet-400" />
          Aprendizado de IA & Evolução Vocal
        </h1>
        <p className="text-sm text-slate-400 mt-1">
          Acompanhe sua evolução nas 4 dimensões, pratique afinação em tempo real e veja o modelo Scikit-Learn aprender com novas avaliações.
        </p>
      </div>

      {/* Personal Progression & Averages */}
      {summary && (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          <div className="glass-card rounded-2xl p-5 space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="font-bold text-white flex items-center gap-2">
                <LineChart className="w-5 h-5 text-pink-400" /> Suas Médias
              </h2>
              <span className="text-xs px-2.5 py-1 rounded-full bg-pink-500/15 text-pink-300 font-semibold">
                Foco: {PILLAR_LABEL[summary.weakest_pillar]}
              </span>
            </div>

            <div className="grid grid-cols-2 gap-2.5 text-sm">
              {[
                { k: "Geral", v: summary.averages.overall, c: "text-white" },
                { k: "Afinada", v: summary.averages.pitch, c: "text-pink-400" },
                { k: "Ritmada", v: summary.averages.rhythm, c: "text-cyan-400" },
                { k: "Empolgação", v: summary.averages.energy, c: "text-amber-400" },
                { k: "Letra", v: summary.averages.lyrics, c: "text-emerald-400" },
              ].map((item) => (
                <div key={item.k} className="p-3 rounded-xl bg-white/5 border border-white/10">
                  <div className="text-xs text-slate-400">{item.k}</div>
                  <div className={`text-xl font-black ${item.c}`}>{item.v.toFixed(1)}</div>
                </div>
              ))}
            </div>
          </div>

          {/* Progression Bars */}
          <div className="lg:col-span-2 glass-card rounded-2xl p-5">
            <div className="flex items-center justify-between mb-4">
              <h2 className="font-bold text-white">Histórico de Notas (Possibilidade de Melhora)</h2>
              <span className="text-xs text-emerald-300 font-semibold">
                Evolução: {summary.improvement_delta >= 0 ? "+" : ""}
                {summary.improvement_delta.toFixed(1)} pts
              </span>
            </div>
            {hist.length === 0 ? (
              <div className="text-sm text-slate-400 py-10 text-center">
                Cante sua primeira música no Palco para começar seu gráfico de evolução!
              </div>
            ) : (
              <div className="flex items-end gap-2.5 h-44 pt-4 overflow-x-auto pb-2">
                {hist.map((h) => (
                  <div key={h.id} className="flex flex-col items-center gap-1 min-w-[54px] flex-1">
                    <span className="text-xs font-bold text-white">{h.overall_score.toFixed(1)}</span>
                    <div className="w-full max-w-[36px] h-28 bg-white/5 rounded-xl flex items-end overflow-hidden p-1">
                      <div
                        className="w-full neon-gradient rounded-lg transition-all duration-500"
                        style={{ height: `${Math.max(8, h.overall_score * 10)}%` }}
                      />
                    </div>
                    <span className="text-[10px] text-slate-400 truncate max-w-[68px]" title={h.song_title}>
                      {h.song_title}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}

      {/* Interactive Live Vocal Pitch Trainer */}
      <div className="glass-card rounded-2xl p-5 border border-cyan-500/20 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="font-bold text-white flex items-center gap-2">
              <Sparkles className="w-5 h-5 text-cyan-400" /> Treinador Interativo de Afinação
            </h2>
            <p className="text-xs text-slate-400">
              Ouça a nota alvo, cante no microfone e mantenha a voz dentro de ±45 cents para preencher a barra.
            </p>
          </div>
          <div className="flex gap-2">
            <button
              onClick={() => playTargetTone(DRILL_NOTES[noteIdx].freq)}
              className="px-3.5 py-2 rounded-xl bg-white/10 hover:bg-white/15 text-xs font-semibold text-white flex items-center gap-1.5"
            >
              <Volume2 className="w-4 h-4 text-cyan-400" /> Ouvir Nota
            </button>
            <button
              onClick={toggleTrainerMic}
              className={`px-4 py-2 rounded-xl text-xs font-bold flex items-center gap-1.5 ${
                trainingMic ? "bg-rose-600 text-white" : "neon-gradient text-white"
              }`}
            >
              <Mic className="w-4 h-4" /> {trainingMic ? "Parar Treino" : "Ativar Microfone"}
            </button>
          </div>
        </div>

        <div className="flex flex-wrap gap-2">
          {DRILL_NOTES.map((n, i) => (
            <button
              key={n.name}
              onClick={() => {
                setNoteIdx(i);
                setHoldPct(0);
                playTargetTone(n.freq);
              }}
              className={`px-3 py-1.5 rounded-xl text-xs font-semibold border transition ${
                noteIdx === i
                  ? "bg-cyan-500/20 border-cyan-400 text-cyan-200"
                  : "bg-white/5 border-white/10 text-slate-300"
              }`}
            >
              {n.name}
            </button>
          ))}
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-3 items-center bg-black/40 p-4 rounded-2xl">
          <div className="text-center">
            <div className="text-[11px] text-slate-400">Nota Detectada</div>
            <div className="text-2xl font-black text-pink-400">{sungNote}</div>
          </div>
          <div className="text-center">
            <div className="text-[11px] text-slate-400">Desvio (cents)</div>
            <div
              className={`text-xl font-bold ${
                centsOff !== null && Math.abs(centsOff) <= 45 ? "text-emerald-400" : "text-amber-300"
              }`}
            >
              {centsOff === null ? "--" : `${centsOff > 0 ? "+" : ""}${centsOff} cents`}
            </div>
          </div>
          <div>
            <div className="flex justify-between text-xs text-slate-300 mb-1">
              <span>Domínio da Nota</span>
              <span>{Math.round(holdPct)}%</span>
            </div>
            <div className="w-full h-3 bg-white/10 rounded-full overflow-hidden">
              <div
                className="h-full bg-emerald-500 transition-all duration-150"
                style={{ width: `${holdPct}%` }}
              />
            </div>
          </div>
        </div>
      </div>

      {/* Adaptive Machine Learning Engine Status */}
      {ml && (
        <div className="glass-card rounded-2xl p-5 border border-violet-500/25 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="font-bold text-white">Motor de Aprendizado de Máquina (Scikit-Learn)</h2>
              <p className="text-xs text-slate-400">{ml.algorithm}</p>
            </div>
            <button
              onClick={handleRetrain}
              disabled={retraining}
              className="px-3.5 py-2 rounded-xl bg-violet-600 hover:bg-violet-500 text-white text-xs font-bold flex items-center gap-1.5"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${retraining ? "animate-spin" : ""}`} />
              {retraining ? "Retreinando..." : "Retreinar Modelo"}
            </button>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 text-xs">
            <div className="p-3 rounded-xl bg-white/5">
              <div className="text-slate-400">Versão do Modelo</div>
              <div className="text-lg font-extrabold text-white">v{ml.version}</div>
            </div>
            <div className="p-3 rounded-xl bg-white/5">
              <div className="text-slate-400">Amostras Totais</div>
              <div className="text-lg font-extrabold text-cyan-300">{ml.total_samples}</div>
            </div>
            <div className="p-3 rounded-xl bg-white/5">
              <div className="text-slate-400">Calibrações Reais</div>
              <div className="text-lg font-extrabold text-pink-400">{ml.feedback_samples}</div>
            </div>
            <div className="p-3 rounded-xl bg-white/5">
              <div className="text-slate-400">Erro Médio (MAE)</div>
              <div className="text-lg font-extrabold text-emerald-300">{ml.cv_mae}</div>
            </div>
            <div className="p-3 rounded-xl bg-white/5">
              <div className="text-slate-400">Precisão R²</div>
              <div className="text-lg font-extrabold text-violet-300">{ml.cv_r2}</div>
            </div>
          </div>

          <div className="space-y-2">
            <div className="text-xs font-semibold text-slate-300">Principais Sinais Acústicos Aprendidos pela IA:</div>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
              {ml.top_features.map((f) => (
                <div key={f.name} className="flex items-center gap-2 text-xs">
                  <span className="text-slate-300 truncate flex-1">{f.label}</span>
                  <div className="w-24 h-2 bg-white/10 rounded-full overflow-hidden">
                    <div className="h-full bg-violet-500" style={{ width: `${Math.min(100, f.importance * 3)}%` }} />
                  </div>
                  <span className="text-slate-400 w-10 text-right">{f.importance}%</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
