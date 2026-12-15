import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  ArrowLeft,
  Flame,
  Loader2,
  Mic,
  MicOff,
  Pause,
  Play,
  RotateCcw,
  Sparkles,
  Upload,
  Volume2,
} from "lucide-react";
import { api } from "../api";
import { detectPitchNSDF, midiToNoteName, octaveFoldedCentsDiff } from "../audio/livePitch";
import type { Performance, Song, SongFeatures } from "../types";
import { formatTime, getActiveLyricIndex, parseLrc } from "../utils/lrc";

export function StageView({
  song,
  onBack,
  onScored,
  requireAuth,
}: {
  song: Song;
  onBack: () => void;
  onScored: (perf: Performance) => void;
  requireAuth: () => boolean;
}) {
  const [features, setFeatures] = useState<SongFeatures | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(song.duration_sec || 60);
  const [guideVol, setGuideVol] = useState(0.0); // 0% = 100% pure instrumental by default!
  const [instVol, setInstVol] = useState(0.85);
  const [micActive, setMicActive] = useState(false);
  const [micMonitor, setMicMonitor] = useState(false);
  const [micError, setMicError] = useState("");
  const [evaluating, setEvaluating] = useState(false);
  const [liveNote, setLiveNote] = useState("--");
  const [liveHint, setLiveHint] = useState("Pronto para cantar");
  const [liveEnergy, setLiveEnergy] = useState(0);
  const [streak, setStreak] = useState(0);

  const instAudioRef = useRef<HTMLAudioElement | null>(null);
  const vocAudioRef = useRef<HTMLAudioElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const activeLyricRef = useRef<HTMLDivElement | null>(null);

  const audioCtxRef = useRef<AudioContext | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const monitorGainRef = useRef<GainNode | null>(null);
  const micTrailRef = useRef<{ t: number; midi: number; inTune: boolean }[]>([]);
  const startSecRef = useRef<number>(0);

  const lyrics = useMemo(
    () => parseLrc(song.synced_lyrics, song.plain_lyrics, duration),
    [song.synced_lyrics, song.plain_lyrics, duration]
  );
  const activeIdx = getActiveLyricIndex(lyrics, currentTime);

  useEffect(() => {
    if (song.id) {
      api
        .getSongFeatures(song.id)
        .then((f) => {
          setFeatures(f);
          if (f.duration_sec > 0) setDuration(f.duration_sec);
        })
        .catch(() => {});
    }
    return () => {
      stopMicCapture();
    };
  }, [song.id]);

  useEffect(() => {
    if (instAudioRef.current) instAudioRef.current.volume = instVol;
  }, [instVol]);

  useEffect(() => {
    if (vocAudioRef.current) vocAudioRef.current.volume = guideVol;
  }, [guideVol]);

  useEffect(() => {
    if (monitorGainRef.current) {
      monitorGainRef.current.gain.value = micMonitor ? 0.35 : 0.0;
    }
  }, [micMonitor]);

  useEffect(() => {
    activeLyricRef.current?.scrollIntoView({ behavior: "smooth", block: "center" });
  }, [activeIdx]);

  async function startMicCapture(): Promise<boolean> {
    setMicError("");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: false,
        },
      });
      streamRef.current = stream;
      const ctx = new AudioContext();
      audioCtxRef.current = ctx;
      const src = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 2048;
      src.connect(analyser);
      analyserRef.current = analyser;

      const monitorGain = ctx.createGain();
      monitorGain.gain.value = micMonitor ? 0.35 : 0.0;
      src.connect(monitorGain);
      monitorGain.connect(ctx.destination);
      monitorGainRef.current = monitorGain;

      chunksRef.current = [];
      const mimeType = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
        ? "audio/webm;codecs=opus"
        : "audio/webm";
      const rec = new MediaRecorder(stream, { mimeType });
      rec.ondataavailable = (e) => {
        if (e.data.size > 0) chunksRef.current.push(e.data);
      };
      rec.start(250);
      recorderRef.current = rec;
      setMicActive(true);
      return true;
    } catch {
      setMicError(
        "Microfone não autorizado ou indisponível. Você ainda pode ensaiar ou usar 'Enviar Arquivo de Voz' abaixo."
      );
      setMicActive(false);
      return false;
    }
  }

  function stopMicCapture() {
    try {
      if (recorderRef.current && recorderRef.current.state !== "inactive") {
        recorderRef.current.stop();
      }
    } catch {
      // ignore
    }
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (audioCtxRef.current && audioCtxRef.current.state !== "closed") {
      audioCtxRef.current.close().catch(() => {});
    }
    audioCtxRef.current = null;
    analyserRef.current = null;
    setMicActive(false);
  }

  async function togglePlay() {
    const inst = instAudioRef.current;
    const voc = vocAudioRef.current;
    if (!inst) return;

    if (isPlaying) {
      inst.pause();
      voc?.pause();
      setIsPlaying(false);
      return;
    }

    if (!micActive) {
      startSecRef.current = inst.currentTime;
      micTrailRef.current = [];
      await startMicCapture();
    }
    if (voc) {
      voc.currentTime = inst.currentTime;
      voc.volume = guideVol;
      voc.play().catch(() => {});
    }
    inst.volume = instVol;
    await inst.play();
    setIsPlaying(true);
  }

  function handleRestart() {
    stopMicCapture();
    if (instAudioRef.current) {
      instAudioRef.current.pause();
      instAudioRef.current.currentTime = 0;
    }
    if (vocAudioRef.current) {
      vocAudioRef.current.pause();
      vocAudioRef.current.currentTime = 0;
    }
    micTrailRef.current = [];
    startSecRef.current = 0;
    setCurrentTime(0);
    setStreak(0);
    setIsPlaying(false);
  }

  // Animation loop: Pitch Highway Canvas + Live Mic Analysis
  useEffect(() => {
    let rafId = 0;
    const buf = new Float32Array(2048);

    const render = () => {
      const t = instAudioRef.current?.currentTime || 0;
      setCurrentTime(t);

      // Sync vocal guide if drifted
      if (vocAudioRef.current && isPlaying && Math.abs(vocAudioRef.current.currentTime - t) > 0.12) {
        vocAudioRef.current.currentTime = t;
      }

      // Live mic pitch sampling
      let currentSampleMidi = 0;
      let currentInTune = false;
      if (analyserRef.current && audioCtxRef.current && isPlaying) {
        analyserRef.current.getFloatTimeDomainData(buf);
        const sample = detectPitchNSDF(buf, audioCtxRef.current.sampleRate);
        setLiveEnergy(Math.min(100, Math.round(sample.rms * 500)));
        if (sample.voiced) {
          setLiveNote(midiToNoteName(sample.midi));
          currentSampleMidi = sample.midi;
          // Find closest reference frame around t
          const frames = features?.ui_frames || [];
          let refMidi = 0;
          for (let i = 0; i < frames.length; i++) {
            if (Math.abs(frames[i][0] - t) < 0.08 && frames[i][2] > 0) {
              refMidi = frames[i][2];
              break;
            }
          }
          if (refMidi > 0) {
            const cents = octaveFoldedCentsDiff(sample.midi, refMidi);
            if (Math.abs(cents) <= 65) {
              currentInTune = true;
              setLiveHint("Afinado ✨");
              setStreak((s) => s + 1);
            } else if (cents > 65) {
              setLiveHint("Desça um pouco ↓");
            } else {
              setLiveHint("Suba um pouco ↑");
            }
          } else {
            setLiveHint("Cantando...");
            currentInTune = true;
          }
          micTrailRef.current.push({ t, midi: sample.midi, inTune: currentInTune });
          if (micTrailRef.current.length > 180) micTrailRef.current.shift();
        } else {
          setLiveNote("--");
        }
      }

      // Draw Pitch Highway Canvas
      const canvas = canvasRef.current;
      if (canvas) {
        const ctx = canvas.getContext("2d");
        if (ctx) {
          const w = canvas.width;
          const h = canvas.height;
          ctx.clearRect(0, 0, w, h);

          // Grid lines
          ctx.strokeStyle = "rgba(255,255,255,0.06)";
          ctx.lineWidth = 1;
          for (let row = 1; row < 5; row++) {
            const y = (h / 5) * row;
            ctx.beginPath();
            ctx.moveTo(0, y);
            ctx.lineTo(w, y);
            ctx.stroke();
          }

          const windowBefore = 1.6;
          const windowAfter = 3.2;
          const totalWin = windowBefore + windowAfter;
          const playheadX = (windowBefore / totalWin) * w;

          // Center MIDI around reference notes in window
          const frames = features?.ui_frames || [];
          const winFrames = frames.filter((f) => f[0] >= t - windowBefore && f[0] <= t + windowAfter && f[2] > 0);
          const midis = winFrames.map((f) => f[2]);
          const centerMidi = midis.length ? midis.reduce((a, b) => a + b, 0) / midis.length : 60;
          const midiToY = (m: number) => {
            // Fold to within +-10 semitones of centerMidi for visual clarity across octaves
            let diff = m - centerMidi;
            while (diff > 6) diff -= 12;
            while (diff < -6) diff += 12;
            return h * 0.5 - diff * (h / 16);
          };

          // Reference melody bars
          for (const f of winFrames) {
            const x = ((f[0] - (t - windowBefore)) / totalWin) * w;
            const y = midiToY(f[2]);
            ctx.fillStyle = f[0] <= t ? "rgba(6, 182, 212, 0.9)" : "rgba(139, 92, 246, 0.55)";
            ctx.beginPath();
            ctx.roundRect(x - 3, y - 5, 8, 10, 4);
            ctx.fill();
          }

          // User singing trail
          const trail = micTrailRef.current.filter((p) => p.t >= t - windowBefore);
          for (const p of trail) {
            const x = ((p.t - (t - windowBefore)) / totalWin) * w;
            const y = midiToY(p.midi);
            ctx.fillStyle = p.inTune ? "#10b981" : "#ec4899";
            ctx.beginPath();
            ctx.arc(x, y, 4.5, 0, Math.PI * 2);
            ctx.fill();
          }

          // Playhead vertical glow
          ctx.strokeStyle = "#ec4899";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(playheadX, 0);
          ctx.lineTo(playheadX, h);
          ctx.stroke();

          if (currentSampleMidi > 0) {
            const cy = midiToY(currentSampleMidi);
            ctx.fillStyle = "#ffffff";
            ctx.beginPath();
            ctx.arc(playheadX, cy, 6.5, 0, Math.PI * 2);
            ctx.fill();
          }
        }
      }

      rafId = requestAnimationFrame(render);
    };

    rafId = requestAnimationFrame(render);
    return () => cancelAnimationFrame(rafId);
  }, [features, isPlaying]);

  async function submitRecordedBlob(blob: Blob, filename: string, sSec: number, eSec: number) {
    if (!song.id) return;
    if (!requireAuth()) return;
    setEvaluating(true);
    try {
      const form = new FormData();
      form.append("song_id", String(song.id));
      form.append("start_sec", String(sSec));
      form.append("end_sec", String(eSec));
      form.append("is_public", "true");
      form.append("audio", blob, filename);
      const perf = await api.evaluatePerformance(form);
      onScored(perf);
    } catch (err) {
      alert(err instanceof Error ? err.message : "Erro ao avaliar canto.");
    } finally {
      setEvaluating(false);
    }
  }

  async function handleFinishAndScore() {
    const endSec = instAudioRef.current?.currentTime || duration;
    const startSec = startSecRef.current;

    if (instAudioRef.current) {
      instAudioRef.current.pause();
      vocAudioRef.current?.pause();
      setIsPlaying(false);
    }

    const rec = recorderRef.current;
    if (rec && rec.state !== "inactive") {
      await new Promise<void>((resolve) => {
        rec.onstop = () => resolve();
        rec.stop();
      });
    }
    streamRef.current?.getTracks().forEach((t) => t.stop());
    setMicActive(false);

    const blob = new Blob(chunksRef.current, { type: rec?.mimeType || "audio/webm" });
    if (blob.size < 1200) {
      alert("Nenhuma gravação capturada do microfone. Cante por alguns segundos ou envie um arquivo de voz para testar.");
      return;
    }
    await submitRecordedBlob(blob, "karaoke_mic.webm", startSec, endSec);
  }

  async function handleTestAudioUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    await submitRecordedBlob(file, file.name, 0, duration);
  }

  return (
    <div className="space-y-4">
      {/* Hidden audio elements */}
      {song.instrumental_url && (
        <audio
          ref={instAudioRef}
          src={song.instrumental_url}
          onLoadedMetadata={(e) => setDuration(e.currentTarget.duration || duration)}
          onEnded={() => setIsPlaying(false)}
        />
      )}
      {song.vocals_url && <audio ref={vocAudioRef} src={song.vocals_url} />}

      {/* Stage Header */}
      <div className="glass-card rounded-2xl p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <button onClick={onBack} className="p-2 rounded-xl bg-white/5 hover:bg-white/10 text-slate-300">
            <ArrowLeft className="w-5 h-5" />
          </button>
          <div>
            <h2 className="text-lg font-extrabold text-white">{song.title}</h2>
            <p className="text-xs text-slate-400">
              {song.artist} · {song.prep_mode === "karaoke_yt" ? "Karaokê Estúdio" : "Instrumental sem voz (MDX-Net IA)"}
            </p>
          </div>
        </div>

        <div className="flex items-center gap-3">
          <div className="px-3 py-1.5 rounded-xl bg-white/5 border border-white/10 flex items-center gap-2 text-xs">
            <Flame className="w-4 h-4 text-amber-400" />
            <span className="text-slate-300">Nota:</span>
            <strong className="text-pink-400 font-mono w-7">{liveNote}</strong>
            <span className="text-emerald-300 hidden sm:inline">{liveHint}</span>
          </div>
          {streak > 5 && (
            <div className="px-2.5 py-1 rounded-full bg-emerald-500/20 border border-emerald-500/30 text-emerald-300 text-xs font-bold">
              Combo {streak}x
            </div>
          )}
        </div>
      </div>

      {/* Pitch Highway */}
      <div className="glass-card rounded-2xl p-3 border border-white/10">
        <div className="flex items-center justify-between text-[11px] text-slate-400 mb-1.5 px-1">
          <span>Melodia Guia (ciano/roxo) vs Sua Voz (verde/rosa)</span>
          <span className="flex items-center gap-1.5">
            <Activity className="w-3.5 h-3.5 text-pink-400" /> Energia Mic: {liveEnergy}%
          </span>
        </div>
        <canvas ref={canvasRef} width={900} height={140} className="w-full h-32 rounded-xl bg-black/50" />
      </div>

      {/* Synchronized Karaoke Lyrics Stage */}
      <div className="glass-card rounded-3xl p-6 md:p-8 min-h-[260px] max-h-[340px] overflow-y-auto text-center space-y-4 border border-pink-500/20 relative">
        {lyrics.length === 0 ? (
          <div className="py-16 text-slate-400 text-sm">
            Esta música não possui letra cadastrada — cante livremente acompanhando a melodia no gráfico acima!
          </div>
        ) : (
          lyrics.map((ln, idx) => {
            const isCurrent = idx === activeIdx;
            const isPast = idx < activeIdx;
            return (
              <div
                key={`${ln.time}-${idx}`}
                ref={isCurrent ? activeLyricRef : undefined}
                onClick={() => {
                  if (instAudioRef.current) instAudioRef.current.currentTime = ln.time;
                  if (vocAudioRef.current) vocAudioRef.current.currentTime = ln.time;
                }}
                className={`cursor-pointer transition-all duration-300 px-3 py-1 rounded-xl ${
                  isCurrent
                    ? "text-2xl md:text-3xl font-black text-white scale-[1.03] drop-shadow-[0_0_18px_rgba(236,72,153,0.65)] bg-pink-500/10"
                    : isPast
                    ? "text-base text-slate-500"
                    : "text-lg text-slate-300/80 hover:text-white"
                }`}
              >
                {ln.text}
              </div>
            );
          })
        )}
      </div>

      {/* Timeline & Controls */}
      <div className="glass-card rounded-2xl p-4 space-y-4">
        <div className="flex items-center gap-3 text-xs text-slate-400">
          <span className="font-mono w-10">{formatTime(currentTime)}</span>
          <input
            type="range"
            min={0}
            max={Math.max(1, duration)}
            step={0.1}
            value={currentTime}
            onChange={(e) => {
              const v = parseFloat(e.target.value);
              if (instAudioRef.current) instAudioRef.current.currentTime = v;
              if (vocAudioRef.current) vocAudioRef.current.currentTime = v;
              setCurrentTime(v);
            }}
            className="flex-1 accent-pink-500"
          />
          <span className="font-mono w-10 text-right">{formatTime(duration)}</span>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-2.5">
            <button
              onClick={togglePlay}
              className="px-5 py-3 rounded-2xl neon-gradient text-white font-bold text-sm flex items-center gap-2 shadow-lg shadow-pink-600/25"
            >
              {isPlaying ? <Pause className="w-5 h-5" /> : <Play className="w-5 h-5" />}
              {isPlaying ? "Pausar" : "Iniciar & Cantar"}
            </button>
            <button
              onClick={handleRestart}
              className="p-3 rounded-2xl bg-white/10 hover:bg-white/15 text-white"
              title="Reiniciar"
            >
              <RotateCcw className="w-5 h-5" />
            </button>
            <div
              className={`px-3 py-2 rounded-xl border text-xs font-semibold flex items-center gap-1.5 ${
                micActive
                  ? "bg-emerald-500/15 border-emerald-500/30 text-emerald-300"
                  : "bg-white/5 border-white/10 text-slate-400"
              }`}
            >
              {micActive ? <Mic className="w-4 h-4 animate-pulse" /> : <MicOff className="w-4 h-4" />}
              {micActive ? "Gravando Voz" : "Mic Parado"}
            </div>
          </div>

          {/* Mix Sliders */}
          <div className="flex flex-wrap items-center gap-4 text-xs">
            <label className="flex items-center gap-2 text-slate-300">
              <Volume2 className="w-4 h-4 text-cyan-400" />
              <span>Instrumental {Math.round(instVol * 100)}%</span>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={instVol}
                onChange={(e) => setInstVol(parseFloat(e.target.value))}
                className="w-20 accent-cyan-400"
              />
            </label>

            <label className="flex items-center gap-2 text-slate-300">
              <span>Guia Vocal {Math.round(guideVol * 100)}%</span>
              <input
                type="range"
                min={0}
                max={0.5}
                step={0.05}
                value={guideVol}
                onChange={(e) => setGuideVol(parseFloat(e.target.value))}
                className="w-20 accent-violet-400"
              />
            </label>

            <label className="flex items-center gap-1.5 text-slate-300 cursor-pointer">
              <input
                type="checkbox"
                checked={micMonitor}
                onChange={(e) => setMicMonitor(e.target.checked)}
                className="accent-pink-500"
              />
              Retorno fone
            </label>
          </div>

          <div className="flex items-center gap-2">
            <label className="px-3.5 py-2.5 rounded-xl bg-white/10 hover:bg-white/15 text-xs font-semibold text-slate-200 flex items-center gap-1.5 cursor-pointer">
              <Upload className="w-4 h-4 text-cyan-400" />
              Enviar Áudio de Voz
              <input type="file" accept="audio/*" className="hidden" onChange={handleTestAudioUpload} />
            </label>

            <button
              onClick={handleFinishAndScore}
              disabled={evaluating}
              className="px-5 py-2.5 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white font-bold text-sm flex items-center gap-2 disabled:opacity-50 shadow-lg shadow-emerald-600/20"
            >
              {evaluating ? <Loader2 className="w-4 h-4 animate-spin" /> : <Sparkles className="w-4 h-4" />}
              {evaluating ? "IA Analisando..." : "Finalizar & Nota da IA"}
            </button>
          </div>
        </div>

        {micError && <div className="text-xs text-amber-300 bg-amber-500/10 border border-amber-500/30 p-2.5 rounded-xl">{micError}</div>}
      </div>
    </div>
  );
}
