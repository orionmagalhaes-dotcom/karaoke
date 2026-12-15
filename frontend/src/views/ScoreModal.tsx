import React, { useState } from "react";
import { Award, Brain, CheckCircle2, Globe, Lock, MessageSquare, Sparkles, Volume2, X } from "lucide-react";
import { api } from "../api";
import { RadialGauge } from "../components/ScoreBadges";
import type { Performance } from "../types";

export function ScoreModal({
  performance,
  onClose,
  onShareToDM,
  onModelUpdated,
}: {
  performance: Performance;
  onClose: () => void;
  onShareToDM: (perf: Performance) => void;
  onModelUpdated: () => void;
}) {
  const [perf, setPerf] = useState<Performance>(performance);
  const [showCalibrate, setShowCalibrate] = useState(false);
  const [tp, setTp] = useState(perf.pitch_score);
  const [tr, setTr] = useState(perf.rhythm_score);
  const [te, setTe] = useState(perf.energy_score);
  const [tl, setTl] = useState(perf.lyrics_score);
  const [notes, setNotes] = useState("");
  const [calibrating, setCalibrating] = useState(false);
  const [calibMsg, setCalibMsg] = useState("");

  async function togglePublic() {
    try {
      const next = !perf.is_public;
      await api.setPerformanceVisibility(perf.id, next);
      setPerf({ ...perf, is_public: next });
    } catch {
      // ignore
    }
  }

  async function handleCalibrate(e: React.FormEvent) {
    e.preventDefault();
    setCalibrating(true);
    setCalibMsg("");
    try {
      const res = await api.submitMLFeedback({
        performance_id: perf.id,
        target_pitch: tp,
        target_rhythm: tr,
        target_energy: te,
        target_lyrics: tl,
        notes,
      });
      setCalibMsg(
        `IA retreinada com sucesso! Modelo v${res.model.version} (${res.model.feedback_samples} calibrações reais, R²=${res.model.cv_r2}).`
      );
      onModelUpdated();
    } catch (err) {
      setCalibMsg(err instanceof Error ? err.message : "Erro ao calibrar.");
    } finally {
      setCalibrating(false);
    }
  }

  const wordDiff = perf.raw_metrics?.word_diff || [];

  return (
    <div className="fixed inset-0 z-50 bg-black/80 backdrop-blur-md flex items-center justify-center p-3 md:p-6 overflow-y-auto">
      <div className="glass-card w-full max-w-3xl rounded-3xl p-5 md:p-7 border border-white/15 my-auto max-h-[92vh] overflow-y-auto">
        <div className="flex items-start justify-between gap-4 mb-5">
          <div>
            <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-pink-500/15 border border-pink-500/30 text-pink-300 text-xs font-semibold mb-2">
              <Award className="w-3.5 h-3.5" /> Avaliação Completa da IA · Modelo v{perf.model_version}
            </div>
            <h2 className="text-xl md:text-2xl font-extrabold text-white">
              {perf.song_title} <span className="text-slate-400 font-normal text-base">— {perf.song_artist}</span>
            </h2>
          </div>
          <button onClick={onClose} className="text-slate-400 hover:text-white p-1.5 rounded-xl bg-white/5">
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Hero Overall Score + 4 Separate Criteria */}
        <div className="grid grid-cols-1 md:grid-cols-5 gap-3 mb-5">
          <div className="md:col-span-1 rounded-2xl neon-gradient p-4 flex flex-col items-center justify-center text-center shadow-xl">
            <span className="text-[11px] uppercase tracking-wider font-bold text-white/85">Nota Geral</span>
            <span className="text-4xl font-black text-white my-1">{perf.overall_score.toFixed(1)}</span>
            <span className="text-[11px] text-white/90 font-semibold">+{perf.xp_gained ?? 35} XP</span>
          </div>
          <div className="md:col-span-4 grid grid-cols-2 sm:grid-cols-4 gap-3">
            <RadialGauge
              label="Afinada"
              sublabel={`${perf.raw_metrics?.in_tune_pct ?? 0}% no tom`}
              score={perf.pitch_score}
              strokeColor="#ec4899"
            />
            <RadialGauge
              label="Ritmada"
              sublabel={`Sincronia ${perf.raw_metrics?.lag_ms ?? 0}ms`}
              score={perf.rhythm_score}
              strokeColor="#06b6d4"
            />
            <RadialGauge
              label="Empolgação"
              sublabel="Projeção e dinâmica"
              score={perf.energy_score}
              strokeColor="#f59e0b"
            />
            <RadialGauge
              label="Letra / Dicção"
              sublabel={`${perf.raw_metrics?.word_recall_pct ?? 0}% das palavras`}
              score={perf.lyrics_score}
              strokeColor="#10b981"
            />
          </div>
        </div>

        {/* Audio Mix Replay */}
        {perf.mix_url && (
          <div className="p-3.5 rounded-2xl bg-black/40 border border-white/10 mb-5 flex flex-col sm:flex-row sm:items-center gap-3">
            <div className="flex items-center gap-2 text-xs font-semibold text-cyan-300 shrink-0">
              <Volume2 className="w-4 h-4" /> Sua gravação mixada:
            </div>
            <audio controls src={perf.mix_url} className="w-full h-9" />
          </div>
        )}

        {/* Lyric / Spoken Recognition Comparison ("Se está falando o que está escrito") */}
        <div className="p-4 rounded-2xl bg-white/5 border border-white/10 mb-5 space-y-2.5">
          <div className="text-xs font-bold text-emerald-300 uppercase tracking-wider">
            Verificação de Letra (Whisper IA — o que você cantou vs. escrito)
          </div>
          {wordDiff.length > 0 ? (
            <div className="flex flex-wrap gap-1.5">
              {wordDiff.map((w, i) => (
                <span
                  key={i}
                  className={`px-2 py-0.5 rounded-md text-xs font-medium ${
                    w.matched
                      ? "bg-emerald-500/20 text-emerald-200 border border-emerald-500/30"
                      : "bg-amber-500/15 text-amber-200/80 border border-amber-500/25"
                  }`}
                >
                  {w.word}
                </span>
              ))}
            </div>
          ) : null}
          <div className="text-xs text-slate-400">
            <span className="text-slate-300 font-semibold">IA ouviu:</span>{" "}
            {perf.transcript_text ? `"${perf.transcript_text}"` : "(nenhuma fala clara detectada neste trecho)"}
          </div>
        </div>

        {/* Coaching Tips */}
        {perf.coaching_tips?.length > 0 && (
          <div className="p-4 rounded-2xl bg-violet-500/10 border border-violet-500/25 mb-5">
            <div className="text-xs font-bold text-violet-300 flex items-center gap-1.5 mb-2">
              <Sparkles className="w-4 h-4" /> Dicas da IA para Melhorar sua Nota
            </div>
            <ul className="space-y-1.5 text-xs text-slate-200">
              {perf.coaching_tips.map((tip, i) => (
                <li key={i} className="flex items-start gap-2">
                  <CheckCircle2 className="w-3.5 h-3.5 text-violet-400 shrink-0 mt-0.5" />
                  <span>{tip}</span>
                </li>
              ))}
            </ul>
          </div>
        )}

        {/* Adaptive ML Feedback Calibration */}
        <div className="mb-5">
          <button
            type="button"
            onClick={() => setShowCalibrate(!showCalibrate)}
            className="text-xs font-semibold text-pink-300 hover:text-pink-200 flex items-center gap-1.5"
          >
            <Brain className="w-4 h-4" />
            {showCalibrate ? "Ocultar calibração da IA" : "Ensinar / Calibrar esta avaliação na Inteligência Artificial"}
          </button>

          {showCalibrate && (
            <form onSubmit={handleCalibrate} className="mt-3 p-4 rounded-2xl bg-black/40 border border-pink-500/30 space-y-3">
              <p className="text-xs text-slate-300">
                Ajuste as notas ideais para esta performance. O modelo Scikit-Learn será retreinado imediatamente com maior peso para suas avaliações reais!
              </p>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
                {[
                  { label: "Afinada", val: tp, set: setTp },
                  { label: "Ritmada", val: tr, set: setTr },
                  { label: "Empolgação", val: te, set: setTe },
                  { label: "Letra", val: tl, set: setTl },
                ].map((f) => (
                  <label key={f.label} className="block">
                    <span className="text-slate-400 flex justify-between">
                      <span>{f.label}</span>
                      <strong className="text-white">{f.val.toFixed(1)}</strong>
                    </span>
                    <input
                      type="range"
                      min="0"
                      max="10"
                      step="0.1"
                      value={f.val}
                      onChange={(e) => f.set(parseFloat(e.target.value))}
                      className="w-full accent-pink-500 mt-1"
                    />
                  </label>
                ))}
              </div>
              <input
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
                placeholder="Observação opcional (ex: estava mais afinado no refrão)..."
                className="w-full px-3 py-2 rounded-xl bg-white/5 border border-white/10 text-xs text-white outline-none"
              />
              <button
                type="submit"
                disabled={calibrating}
                className="px-4 py-2 rounded-xl bg-pink-600 hover:bg-pink-500 text-white text-xs font-bold"
              >
                {calibrating ? "Retreinando IA..." : "Salvar Feedback e Retreinar Modelo"}
              </button>
              {calibMsg && <div className="text-xs text-emerald-300">{calibMsg}</div>}
            </form>
          )}
        </div>

        {/* Footer Actions */}
        <div className="flex flex-wrap items-center justify-between gap-3 pt-3 border-t border-white/10">
          <button
            onClick={togglePublic}
            className={`px-3.5 py-2 rounded-xl text-xs font-semibold flex items-center gap-2 border ${
              perf.is_public
                ? "bg-emerald-500/15 border-emerald-500/30 text-emerald-300"
                : "bg-white/5 border-white/15 text-slate-300"
            }`}
          >
            {perf.is_public ? <Globe className="w-4 h-4" /> : <Lock className="w-4 h-4" />}
            {perf.is_public ? "Publicado no Perfil & Feed" : "Privado (só você vê)"}
          </button>

          <div className="flex gap-2">
            <button
              onClick={() => onShareToDM(perf)}
              className="px-4 py-2 rounded-xl bg-white/10 hover:bg-white/15 text-white text-xs font-semibold flex items-center gap-1.5"
            >
              <MessageSquare className="w-4 h-4 text-cyan-400" /> Enviar por Mensagem
            </button>
            <button
              onClick={onClose}
              className="px-5 py-2 rounded-xl neon-gradient text-white text-xs font-bold"
            >
              Concluir
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
