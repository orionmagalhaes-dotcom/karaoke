import React, { useEffect, useRef, useState } from "react";
import {
  Brain,
  ChevronDown,
  Disc3,
  Loader2,
  Mic,
  Music2,
  Pause,
  Play,
  Search,
  Sparkles,
  Upload,
  Youtube,
  Zap,
} from "lucide-react";
import { api } from "../api";
import type { FactoryStatus, GenreStat, Song } from "../types";
import { formatTime } from "../utils/lrc";

export function CatalogView({
  songs,
  onSongsChange,
  onSelectSongToSing,
  factoryStatus,
  onFactoryChange,
}: {
  songs: Song[];
  onSongsChange: (next: Song[]) => void;
  onSelectSongToSing: (songId: number) => void;
  factoryStatus: FactoryStatus | null;
  onFactoryChange: (status: FactoryStatus) => void;
}) {
  const [query, setQuery] = useState("");
  const [searching, setSearching] = useState(false);
  const [filter, setFilter] = useState<"all" | "ready" | "synced" | "processing">("all");
  const [selectedGenre, setSelectedGenre] = useState<string>("all");
  const [genres, setGenres] = useState<GenreStat[]>([]);
  const [totalMatching, setTotalMatching] = useState(0);
  const [grandTotal, setGrandTotal] = useState(0);
  const [readyTotal, setReadyTotal] = useState(0);
  const [loadingMore, setLoadingMore] = useState(false);

  const [pendingSingId, setPendingSingId] = useState<number | null>(null);
  const pendingSingRef = useRef<number | null>(null);
  pendingSingRef.current = pendingSingId;

  const [showImport, setShowImport] = useState(false);
  const [importTab, setImportTab] = useState<"youtube" | "upload">("youtube");

  // Import form states
  const [impTitle, setImpTitle] = useState("");
  const [impArtist, setImpArtist] = useState("");
  const [impYoutube, setImpYoutube] = useState("");
  const [impLyrics, setImpLyrics] = useState("");
  const [impFile, setImpFile] = useState<File | null>(null);
  const [impBusy, setImpBusy] = useState(false);
  const [impError, setImpError] = useState("");

  async function loadGenresAndFactory() {
    try {
      const [gList, fStat] = await Promise.all([api.getGenres(), api.getFactoryStatus()]);
      setGenres(gList);
      onFactoryChange(fStat);
      setGrandTotal(fStat.total_count);
      setReadyTotal(fStat.ready_count);
    } catch {
      // ignore
    }
  }

  useEffect(() => {
    loadGenresAndFactory();
    const id = setInterval(loadGenresAndFactory, 10000);
    return () => clearInterval(id);
  }, []);

  // Load paginated browse results whenever filter, genre, or empty query changes
  useEffect(() => {
    let cancelled = false;
    const timer = setTimeout(async () => {
      const trimmed = query.trim();
      setSearching(true);
      try {
        if (!trimmed) {
          const res = await api.browseCatalog({
            status: filter,
            genre: selectedGenre,
            offset: 0,
            limit: 60,
          });
          if (!cancelled) {
            onSongsChange(res.items);
            setTotalMatching(res.total);
            setReadyTotal(res.ready_total);
            setGrandTotal(res.grand_total);
          }
        } else {
          const res = await api.searchCatalog(trimmed);
          if (!cancelled) {
            onSongsChange(res);
            setTotalMatching(res.length);
          }
        }
      } catch {
        // ignore
      } finally {
        if (!cancelled) setSearching(false);
      }
    }, query.trim() ? 360 : 80);

    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [query, filter, selectedGenre]);

  // Auto-open Stage as soon as a user-clicked song finishes preparing
  useEffect(() => {
    if (!pendingSingId) return;
    const match = songs.find((s) => s.id === pendingSingId);
    if (match && match.status === "ready" && match.id) {
      setPendingSingId(null);
      onSelectSongToSing(match.id);
    } else if (match && match.status === "error") {
      setPendingSingId(null);
    }
  }, [songs, pendingSingId]);

  // Poll specific pending song if WS missed an event
  useEffect(() => {
    if (!pendingSingId) return;
    const poll = setInterval(async () => {
      try {
        const s = await api.getSong(pendingSingId);
        onSongsChange(songs.map((x) => (x.id === s.id ? s : x)));
        if (s.status === "ready" && s.id) {
          setPendingSingId(null);
          onSelectSongToSing(s.id);
        } else if (s.status === "error") {
          setPendingSingId(null);
        }
      } catch {
        // ignore
      }
    }, 1800);
    return () => clearInterval(poll);
  }, [pendingSingId, songs]);

  async function handleLoadMore() {
    if (loadingMore || query.trim()) return;
    setLoadingMore(true);
    try {
      const res = await api.browseCatalog({
        status: filter,
        genre: selectedGenre,
        offset: songs.length,
        limit: 60,
      });
      const existingIds = new Set(songs.map((s) => s.id));
      const fresh = res.items.filter((s) => !existingIds.has(s.id));
      onSongsChange([...songs, ...fresh]);
      setTotalMatching(res.total);
    } finally {
      setLoadingMore(false);
    }
  }

  async function handleSingOrPrepare(song: Song, mode: "auto" | "mdx" = "auto") {
    if (mode === "auto" && song.status === "ready" && song.id) {
      onSelectSongToSing(song.id);
      return;
    }
    try {
      const prepared = await api.prepareSong(song, mode);
      const updatedList = songs.map((s) =>
        (s.id && s.id === prepared.id) || (s.title === prepared.title && s.artist === prepared.artist)
          ? prepared
          : s
      );
      onSongsChange(updatedList);
      if (prepared.status === "ready" && prepared.id) {
        onSelectSongToSing(prepared.id);
      } else if (prepared.id && mode === "auto") {
        setPendingSingId(prepared.id);
      }
    } catch (err) {
      alert(err instanceof Error ? err.message : "Erro ao preparar música.");
    }
  }

  async function handleToggleFactory() {
    if (!factoryStatus) return;
    try {
      const next = await api.toggleFactory(!factoryStatus.enabled);
      onFactoryChange(next);
    } catch {
      // ignore
    }
  }

  async function handleCustomImport(e: React.FormEvent) {
    e.preventDefault();
    setImpError("");
    setImpBusy(true);
    try {
      let created: Song;
      if (importTab === "youtube") {
        created = await api.prepareSong(
          {
            title: impTitle,
            artist: impArtist || "Artista",
            youtube_url: impYoutube,
            synced_lyrics: impLyrics.includes("[") ? impLyrics : "",
            plain_lyrics: impLyrics.includes("[") ? "" : impLyrics,
          },
          "mdx"
        );
      } else {
        if (!impFile) throw new Error("Selecione um arquivo MP3/WAV.");
        const form = new FormData();
        form.append("title", impTitle);
        form.append("artist", impArtist || "Independente");
        if (impLyrics.includes("[")) form.append("synced_lyrics", impLyrics);
        else form.append("plain_lyrics", impLyrics);
        form.append("file", impFile);
        created = await api.uploadSong(form);
      }
      onSongsChange([created, ...songs.filter((s) => s.id !== created.id)]);
      setShowImport(false);
      setImpTitle("");
      setImpArtist("");
      setImpYoutube("");
      setImpLyrics("");
      setImpFile(null);
    } catch (err) {
      setImpError(err instanceof Error ? err.message : "Falha na importação.");
    } finally {
      setImpBusy(false);
    }
  }

  const displayed = query.trim()
    ? songs.filter((s) => {
        if (filter === "ready") return s.status === "ready";
        if (filter === "synced") return s.has_synced_lyrics;
        if (filter === "processing") return s.status === "processing";
        return true;
      })
    : songs;

  return (
    <div className="space-y-5">
      {/* Live Auto Karaoke Factory Banner */}
      {factoryStatus && (
        <div className="glass-card rounded-2xl px-4 py-3 border border-cyan-500/25 flex flex-wrap items-center justify-between gap-3 bg-gradient-to-r from-cyan-500/10 via-violet-500/10 to-pink-500/10">
          <div className="flex items-center gap-3 text-xs">
            <div className="w-8 h-8 rounded-xl bg-cyan-500/20 border border-cyan-400/30 flex items-center justify-center shrink-0">
              <Zap className={`w-4 h-4 text-cyan-300 ${factoryStatus.enabled ? "animate-pulse" : ""}`} />
            </div>
            <div>
              <div className="font-bold text-white flex flex-wrap items-center gap-2">
                <span>Fábrica Automática de Karaokê</span>
                <span className="px-2 py-0.5 rounded-full bg-emerald-500/20 text-emerald-300 text-[10px]">
                  {factoryStatus.ready_count.toLocaleString("pt-BR")} prontas no disco
                </span>
                <span className="px-2 py-0.5 rounded-full bg-white/10 text-slate-300 text-[10px]">
                  {factoryStatus.total_count.toLocaleString("pt-BR")} no catálogo
                </span>
                <span className="px-2 py-0.5 rounded-full bg-violet-500/20 text-violet-200 text-[10px]">
                  ~{factoryStatus.songs_per_hour} músicas/hora
                </span>
              </div>
              <div className="text-[11px] text-slate-400 mt-0.5">
                {factoryStatus.current
                  ? `Configurando em segundo plano: ${factoryStatus.current.title} — ${factoryStatus.current.artist}`
                  : factoryStatus.enabled
                  ? "Fila automática ativa · Todas as músicas ficam disponíveis em ~8s ao clicar em Cantar."
                  : "Pré-download em segundo plano pausado (clique em Cantar Agora para preparar qualquer música na hora)."}
              </div>
            </div>
          </div>

          <button
            onClick={handleToggleFactory}
            className={`px-3 py-1.5 rounded-xl text-xs font-semibold flex items-center gap-1.5 border transition ${
              factoryStatus.enabled
                ? "bg-white/10 hover:bg-white/15 border-white/15 text-slate-200"
                : "bg-cyan-600 hover:bg-cyan-500 border-cyan-400/30 text-white"
            }`}
          >
            {factoryStatus.enabled ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
            {factoryStatus.enabled ? "Pausar Auto-Preparo" : "Retomar Auto-Preparo"}
          </button>
        </div>
      )}

      {/* Hero Search & Filters */}
      <div className="glass-card rounded-3xl p-5 md:p-6 border border-white/10 space-y-4">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div>
            <h1 className="text-2xl md:text-3xl font-extrabold text-white tracking-tight flex items-center gap-2.5">
              <Music2 className="w-7 h-7 text-pink-500" />
              Catálogo Completo de Karaokê
            </h1>
            <p className="text-sm text-slate-400 mt-1">
              {(grandTotal || songs.length).toLocaleString("pt-BR")} sucessos nacionais e internacionais com letras sincronizadas — clique em <strong className="text-pink-400">Cantar Agora</strong> em qualquer música!
            </p>
          </div>
          <button
            onClick={() => setShowImport(true)}
            className="px-4 py-2.5 rounded-xl bg-white/10 hover:bg-white/15 border border-white/15 text-sm font-semibold text-white flex items-center gap-2 shrink-0 transition"
          >
            <Upload className="w-4 h-4 text-cyan-400" />
            Importar MP3 / Link
          </button>
        </div>

        <div className="relative">
          <Search className="w-5 h-5 text-slate-400 absolute left-4 top-1/2 -translate-y-1/2" />
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Busque entre milhares de músicas ou qualquer faixa do Deezer/YouTube/LRCLIB..."
            className="w-full pl-12 pr-12 py-3.5 rounded-2xl bg-black/50 border border-white/15 text-white placeholder-slate-500 focus:border-pink-500 outline-none text-sm md:text-base"
          />
          {searching && (
            <Loader2 className="w-5 h-5 text-pink-400 animate-spin absolute right-4 top-1/2 -translate-y-1/2" />
          )}
        </div>

        {/* Status Tabs */}
        <div className="flex flex-wrap items-center gap-2">
          {[
            { id: "all", label: `Todas (${grandTotal ? grandTotal.toLocaleString("pt-BR") : displayed.length})` },
            { id: "ready", label: `Prontas no Disco (${readyTotal.toLocaleString("pt-BR")})` },
            { id: "synced", label: "Com Letra Sincronizada" },
            { id: "processing", label: "Preparando Agora" },
          ].map((tab) => (
            <button
              key={tab.id}
              onClick={() => setFilter(tab.id as typeof filter)}
              className={`px-3.5 py-1.5 rounded-full text-xs font-semibold transition ${
                filter === tab.id
                  ? "bg-pink-600 text-white shadow-lg shadow-pink-600/25"
                  : "bg-white/5 text-slate-300 hover:bg-white/10"
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        {/* Horizontal Genre Chips */}
        {!query.trim() && genres.length > 0 && (
          <div className="flex items-center gap-2 overflow-x-auto pb-1">
            <button
              onClick={() => setSelectedGenre("all")}
              className={`px-3 py-1.5 rounded-xl text-xs font-semibold whitespace-nowrap border transition ${
                selectedGenre === "all"
                  ? "bg-violet-600/30 border-violet-400 text-white"
                  : "bg-white/5 border-white/10 text-slate-300 hover:bg-white/10"
              }`}
            >
              Todos os Gêneros
            </button>
            {genres.map((g) => (
              <button
                key={g.genre}
                onClick={() => setSelectedGenre(g.genre)}
                className={`px-3 py-1.5 rounded-xl text-xs font-semibold whitespace-nowrap border transition ${
                  selectedGenre === g.genre
                    ? "bg-violet-600/30 border-violet-400 text-white"
                    : "bg-white/5 border-white/10 text-slate-300 hover:bg-white/10"
                }`}
              >
                {g.genre} <span className="opacity-60">({g.total})</span>
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Song Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
        {displayed.map((song, idx) => {
          const isReady = song.status === "ready";
          const isProc = song.status === "processing";
          const isErr = song.status === "error";
          const isWaitingMe = song.id !== null && pendingSingId === song.id;

          return (
            <div
              key={song.id ?? `${song.title}-${song.artist}-${idx}`}
              className="glass-card rounded-2xl p-4 flex flex-col justify-between gap-3 hover:border-pink-500/40 transition group"
            >
              <div className="flex gap-3.5">
                {song.cover_url ? (
                  <img
                    src={song.cover_url}
                    alt={song.title}
                    loading="lazy"
                    className="w-16 h-16 rounded-xl object-cover shrink-0 border border-white/10"
                  />
                ) : (
                  <div className="w-16 h-16 rounded-xl neon-gradient flex items-center justify-center shrink-0">
                    <Disc3 className="w-8 h-8 text-white/90" />
                  </div>
                )}

                <div className="min-w-0 flex-1">
                  <div className="font-bold text-white truncate text-base">{song.title}</div>
                  <div className="text-xs text-slate-400 truncate">{song.artist}</div>
                  <div className="flex flex-wrap items-center gap-1.5 mt-2">
                    {isReady && (
                      <span className="px-2 py-0.5 rounded-full text-[10px] font-bold bg-emerald-500/20 text-emerald-300 border border-emerald-500/30">
                        {song.prep_mode === "mdx_ai" ? "IA MDX-Net" : "Karaokê Pronto"}
                      </span>
                    )}
                    {song.genre_tag && (
                      <span className="px-2 py-0.5 rounded-full text-[10px] font-medium bg-violet-500/15 text-violet-300 border border-violet-500/25">
                        {song.genre_tag}
                      </span>
                    )}
                    {song.has_synced_lyrics && (
                      <span className="px-2 py-0.5 rounded-full text-[10px] font-medium bg-cyan-500/15 text-cyan-300 border border-cyan-500/30">
                        Letra Sync
                      </span>
                    )}
                    {song.duration_sec > 0 && (
                      <span className="text-[11px] text-slate-500">{formatTime(song.duration_sec)}</span>
                    )}
                  </div>
                </div>
              </div>

              {isProc && (
                <div className="space-y-1.5 bg-black/40 p-2.5 rounded-xl border border-violet-500/30">
                  <div className="flex justify-between text-[11px] text-violet-300 font-medium">
                    <span className="truncate pr-2">
                      {isWaitingMe ? "Abrindo palco assim que terminar..." : song.status_msg || "Configurando karaokê..."}
                    </span>
                    <span>{song.progress_pct}%</span>
                  </div>
                  <div className="w-full h-2 bg-white/10 rounded-full overflow-hidden">
                    <div
                      className="h-full neon-gradient transition-all duration-300"
                      style={{ width: `${Math.max(8, song.progress_pct)}%` }}
                    />
                  </div>
                </div>
              )}

              {isErr && (
                <div className="text-[11px] text-rose-400 bg-rose-500/10 border border-rose-500/25 rounded-xl p-2">
                  {song.status_msg || "Falha ao preparar áudio. Clique novamente."}
                </div>
              )}

              <div className="pt-1 flex gap-2">
                {isProc ? (
                  <button
                    disabled
                    className="flex-1 py-2.5 rounded-xl bg-white/5 text-slate-300 font-semibold text-sm flex items-center justify-center gap-2 cursor-wait"
                  >
                    <Loader2 className="w-4 h-4 animate-spin text-pink-400" />
                    {isWaitingMe ? "Configurando e abrindo..." : "Configurando..."}
                  </button>
                ) : (
                  <>
                    <button
                      onClick={() => handleSingOrPrepare(song, "auto")}
                      className={`flex-1 py-2.5 rounded-xl font-bold text-sm flex items-center justify-center gap-2 transition ${
                        isReady
                          ? "neon-gradient text-white shadow-lg shadow-pink-600/20 hover:opacity-95"
                          : "bg-pink-600/85 hover:bg-pink-500 text-white"
                      }`}
                    >
                      <Mic className="w-4 h-4" /> Cantar Agora
                    </button>
                    {(!isReady || song.prep_mode !== "mdx_ai") && song.source_type !== "synth" && (
                      <button
                        onClick={() => handleSingOrPrepare(song, "mdx")}
                        title="Separar voz da música original com IA Neural MDX-Net"
                        className="px-3 py-2.5 rounded-xl bg-white/10 hover:bg-violet-600/40 border border-white/10 text-xs font-semibold text-violet-200 flex items-center gap-1 transition"
                      >
                        <Brain className="w-4 h-4" />
                        <span className="hidden sm:inline">IA</span>
                      </button>
                    )}
                  </>
                )}
              </div>
            </div>
          );
        })}
      </div>

      {/* Pagination Load More */}
      {!query.trim() && songs.length < totalMatching && (
        <div className="flex justify-center pt-2">
          <button
            onClick={handleLoadMore}
            disabled={loadingMore}
            className="px-6 py-3 rounded-2xl bg-white/10 hover:bg-white/15 border border-white/15 text-sm font-bold text-white flex items-center gap-2 transition"
          >
            {loadingMore ? <Loader2 className="w-4 h-4 animate-spin" /> : <ChevronDown className="w-4 h-4" />}
            Carregar mais músicas ({songs.length.toLocaleString("pt-BR")} de {totalMatching.toLocaleString("pt-BR")})
          </button>
        </div>
      )}

      {/* Custom Import Modal */}
      {showImport && (
        <div className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="glass-card w-full max-w-lg rounded-3xl p-6 border border-white/15">
            <div className="flex items-center justify-between mb-4">
              <h3 className="text-lg font-bold text-white flex items-center gap-2">
                <Sparkles className="w-5 h-5 text-cyan-400" /> Importar Música Personalizada
              </h3>
              <button onClick={() => setShowImport(false)} className="text-slate-400 hover:text-white text-sm">
                Fechar
              </button>
            </div>

            <div className="flex gap-2 mb-4 bg-white/5 p-1 rounded-xl">
              <button
                type="button"
                onClick={() => setImportTab("youtube")}
                className={`flex-1 py-2 text-xs font-semibold rounded-lg flex items-center justify-center gap-1.5 ${
                  importTab === "youtube" ? "bg-pink-600 text-white" : "text-slate-400"
                }`}
              >
                <Youtube className="w-4 h-4" /> Link ou Busca YouTube
              </button>
              <button
                type="button"
                onClick={() => setImportTab("upload")}
                className={`flex-1 py-2 text-xs font-semibold rounded-lg flex items-center justify-center gap-1.5 ${
                  importTab === "upload" ? "bg-pink-600 text-white" : "text-slate-400"
                }`}
              >
                <Upload className="w-4 h-4" /> Enviar MP3 / WAV
              </button>
            </div>

            <form onSubmit={handleCustomImport} className="space-y-3">
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="text-xs text-slate-400 block mb-1">Título *</label>
                  <input
                    required
                    value={impTitle}
                    onChange={(e) => setImpTitle(e.target.value)}
                    placeholder="Nome da música"
                    className="w-full px-3 py-2 rounded-xl bg-black/40 border border-white/10 text-sm text-white outline-none focus:border-pink-500"
                  />
                </div>
                <div>
                  <label className="text-xs text-slate-400 block mb-1">Artista</label>
                  <input
                    value={impArtist}
                    onChange={(e) => setImpArtist(e.target.value)}
                    placeholder="Cantor / Banda"
                    className="w-full px-3 py-2 rounded-xl bg-black/40 border border-white/10 text-sm text-white outline-none focus:border-pink-500"
                  />
                </div>
              </div>

              {importTab === "youtube" ? (
                <div>
                  <label className="text-xs text-slate-400 block mb-1">URL do YouTube (opcional — se vazio, buscamos automaticamente)</label>
                  <input
                    value={impYoutube}
                    onChange={(e) => setImpYoutube(e.target.value)}
                    placeholder="https://www.youtube.com/watch?v=..."
                    className="w-full px-3 py-2 rounded-xl bg-black/40 border border-white/10 text-sm text-white outline-none focus:border-pink-500"
                  />
                </div>
              ) : (
                <div>
                  <label className="text-xs text-slate-400 block mb-1">Arquivo de Áudio (MP3, WAV, M4A, OGG) *</label>
                  <input
                    type="file"
                    accept="audio/*"
                    onChange={(e) => setImpFile(e.target.files?.[0] || null)}
                    className="w-full text-xs text-slate-300 file:mr-3 file:py-2 file:px-3 file:rounded-lg file:border-0 file:bg-pink-600 file:text-white file:font-semibold"
                  />
                </div>
              )}

              <div>
                <label className="text-xs text-slate-400 block mb-1">
                  Letra LRC ou texto (opcional — se vazio, o Whisper IA cria e sincroniza automaticamente!)
                </label>
                <textarea
                  rows={4}
                  value={impLyrics}
                  onChange={(e) => setImpLyrics(e.target.value)}
                  placeholder="[00:12.00] Cole a letra aqui ou deixe em branco para transcrição automática..."
                  className="w-full px-3 py-2 rounded-xl bg-black/40 border border-white/10 text-xs text-white outline-none focus:border-pink-500"
                />
              </div>

              {impError && <div className="text-xs text-rose-400">{impError}</div>}

              <button
                type="submit"
                disabled={impBusy}
                className="w-full py-3 rounded-xl neon-gradient text-white font-bold text-sm disabled:opacity-50"
              >
                {impBusy ? "Enviando para IA..." : "Extrair Instrumental e Adicionar ao Catálogo"}
              </button>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}
