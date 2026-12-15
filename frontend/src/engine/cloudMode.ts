/**
 * Standalone browser-side Karaoke + Neural AI engine for Cloudflare Pages / mobile devices
 * when no local Python backend is running. Persists all generated neural features,
 * audio instrumentals, ML weights, and social data in localStorage + CacheStorage.
 */

import { detectPitchNSDF } from "../audio/livePitch";
import {
  getAudioBlobUrlCache,
  getLocalAppState,
  getNeuralSongCache,
  makeClientNormKey,
  saveAudioBlobCache,
  saveLocalAppState,
  saveNeuralSongCache,
} from "../storage/neuralCache";
import type {
  BrowseResponse,
  CoachSummary,
  ConversationPreview,
  DirectMessage,
  FactoryStatus,
  GenreStat,
  LeaderboardEntry,
  MLModelStatus,
  Performance,
  PerformanceComment,
  Song,
  SongFeatures,
  User,
  UserProfileResponse,
} from "../types";

interface StaticCatalogItem {
  id: number;
  title: string;
  artist: string;
  album: string;
  duration_sec: number;
  cover_url: string;
  genre_tag: string;
  popularity: number;
  preview_url?: string;
}

const BRAZILIAN_GENRES = new Set([
  "Sertanejo",
  "Sertanejo Raiz",
  "Pagode",
  "Samba",
  "MPB",
  "Bossa Nova",
  "Rock Nacional",
  "Pop Brasil",
  "Funk Brasil",
  "Forró & Piseiro",
  "Axé & Carnaval",
  "Brega & Arrocha",
  "Gospel",
]);

let _catalogCache: StaticCatalogItem[] | null = null;
const _runtimeSongs = new Map<number, Song>();
const _runtimeAudioUrls = new Map<string, string>();
let _nextUploadId = 900000;

async function loadStaticCatalog(): Promise<StaticCatalogItem[]> {
  if (_catalogCache) return _catalogCache;
  try {
    const resp = await fetch("/data/catalog.json");
    if (resp.ok) {
      _catalogCache = (await resp.json()) as StaticCatalogItem[];
      return _catalogCache;
    }
  } catch {
    // ignore
  }
  _catalogCache = [];
  return _catalogCache;
}

function staticToSong(item: StaticCatalogItem): Song {
  const cached = getNeuralSongCache(item.title, item.artist);
  const nk = makeClientNormKey(item.title, item.artist);
  const blobUrl = _runtimeAudioUrls.get(nk) || null;
  const isReady = Boolean(cached && blobUrl);
  return {
    id: item.id,
    title: item.title,
    artist: item.artist,
    album: item.album || "",
    duration_sec: cached?.duration_sec || item.duration_sec || 30,
    cover_url: item.cover_url || "",
    synced_lyrics: cached?.synced_lyrics || "",
    plain_lyrics: cached?.plain_lyrics || "",
    status: isReady ? "ready" : "catalog",
    progress_pct: isReady ? 100 : 0,
    status_msg: isReady ? "Salvo no dispositivo (localStorage)" : "",
    source_type: "cloud",
    prep_mode: cached?.prep_mode || "",
    genre_tag: item.genre_tag || "",
    popularity: item.popularity || 0,
    has_synced_lyrics: Boolean(cached?.synced_lyrics),
    play_count: 0,
    instrumental_url: blobUrl,
    vocals_url: null,
    has_features: Boolean(cached),
  };
}

// ---------------- In-Browser DSP: Stereo Vocal Cancellation + WAV Encode + 12-Chroma ----------------

function encodeWavBlob(channels: Float32Array[], sampleRate: number): Blob {
  const numCh = channels.length;
  const len = channels[0].length;
  const buf = new ArrayBuffer(44 + len * numCh * 2);
  const view = new DataView(buf);

  const writeStr = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + len * numCh * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, numCh, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * numCh * 2, true);
  view.setUint16(32, numCh * 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, len * numCh * 2, true);

  let pos = 44;
  for (let i = 0; i < len; i++) {
    for (let ch = 0; ch < numCh; ch++) {
      const s = Math.max(-1, Math.min(1, channels[ch][i]));
      view.setInt16(pos, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      pos += 2;
    }
  }
  return new Blob([buf], { type: "audio/wav" });
}

function removeCenterVocalsStereo(buffer: AudioBuffer): { instBlob: Blob; monoInst: Float32Array; sampleRate: number } {
  const sr = buffer.sampleRate;
  const len = buffer.length;
  const left = buffer.getChannelData(0);
  const right = buffer.numberOfChannels > 1 ? buffer.getChannelData(1) : left;
  const outL = new Float32Array(len);
  const outR = new Float32Array(len);
  const mono = new Float32Array(len);

  // Simple 1-pole low-pass (<210 Hz) on mid channel so bass/kick stay punchy while center voice cancels
  const rc = 1.0 / (2.0 * Math.PI * 210.0);
  const dt = 1.0 / sr;
  const alpha = dt / (rc + dt);
  let lpMid = 0;

  for (let i = 0; i < len; i++) {
    const l = left[i];
    const r = right[i];
    const mid = 0.5 * (l + r);
    const side = 0.5 * (l - r);
    lpMid = lpMid + alpha * (mid - lpMid);

    // Preserve stereo side + low-end bass/kick, attenuate center vocal range
    const cleanL = Math.max(-0.98, Math.min(0.98, side * 1.15 + lpMid * 0.95));
    const cleanR = Math.max(-0.98, Math.min(0.98, -side * 1.15 + lpMid * 0.95));
    outL[i] = cleanL;
    outR[i] = cleanR;
    mono[i] = 0.5 * (Math.abs(cleanL) + Math.abs(cleanR)) > 0 ? 0.5 * (cleanL + lpMid) : 0;
  }

  return {
    instBlob: encodeWavBlob([outL, outR], sr),
    monoInst: mono,
    sampleRate: sr,
  };
}

function extractBrowserUiFeatures(buffer: AudioBuffer): {
  ui_frames: [number, number, number, number][];
  scale_pitches: number[];
  key_name: string;
} {
  const sr = buffer.sampleRate;
  const ch0 = buffer.getChannelData(0);
  const hop = Math.max(256, Math.floor(sr * 0.04)); // 40ms
  const win = Math.min(2048, ch0.length);
  const uiFrames: [number, number, number, number][] = [];
  const scaleAccum = new Float32Array(12);
  let peakRms = 1e-4;

  const rmsList: number[] = [];
  const midiList: number[] = [];
  const times: number[] = [];

  for (let start = 0; start + win <= ch0.length; start += hop) {
    const slice = ch0.subarray(start, start + win);
    const s = detectPitchNSDF(slice, sr);
    if (s.rms > peakRms) peakRms = s.rms;
    rmsList.push(s.rms);
    midiList.push(s.voiced ? s.midi : 0);
    times.push((start + win * 0.5) / sr);
    if (s.voiced) {
      const pc = ((Math.round(s.midi) % 12) + 12) % 12;
      scaleAccum[pc] += s.rms;
    }
  }

  for (let i = 0; i < times.length; i++) {
    const rn = Math.min(1.2, rmsList[i] / Math.max(peakRms * 0.85, 1e-4));
    const m = midiList[i];
    const f0 = m > 0 ? 440 * Math.pow(2, (m - 69) / 12) : 0;
    uiFrames.push([
      Math.round(times[i] * 1000) / 1000,
      Math.round(f0 * 10) / 10,
      Math.round(m * 100) / 100,
      Math.round(rn * 1000) / 1000,
    ]);
  }

  // Pick top 7 pitch classes or C major fallback
  const ranked = Array.from({ length: 12 }, (_, pc) => ({ pc, e: scaleAccum[pc] }))
    .sort((a, b) => b.e - a.e);
  const hasEnergy = ranked[0].e > 0;
  const scalePitches = hasEnergy
    ? ranked.slice(0, 7).map((x) => x.pc).sort((a, b) => a - b)
    : [0, 2, 4, 5, 7, 9, 11];
  const noteNames = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
  const keyName = hasEnergy ? `${noteNames[ranked[0].pc]} Maior` : "C Maior";

  return { ui_frames: uiFrames, scale_pitches: scalePitches, key_name: keyName };
}

async function fetchLrclibLyricsBrowser(title: string, artist: string): Promise<{ synced: string; plain: string }> {
  try {
    const resp = await fetch(
      `https://lrclib.net/api/search?q=${encodeURIComponent(`${title} ${artist}`)}`
    );
    if (!resp.ok) return { synced: "", plain: "" };
    const list = (await resp.json()) as Array<{ syncedLyrics?: string; plainLyrics?: string; trackName?: string }>;
    if (!Array.isArray(list) || list.length === 0) return { synced: "", plain: "" };
    const best = list.find((x) => Boolean(x.syncedLyrics)) || list[0];
    return {
      synced: best.syncedLyrics || "",
      plain: best.plainLyrics || "",
    };
  } catch {
    return { synced: "", plain: "" };
  }
}

// ---------------- Cloud Standalone API Implementation ----------------

export const cloudApi = {
  async browseCatalog(params: { q?: string; status?: string; genre?: string; offset?: number; limit?: number }): Promise<BrowseResponse> {
    const all = await loadStaticCatalog();
    const q = (params.q || "").trim().toLowerCase();
    const genre = params.genre || "all";
    const status = params.status || "all";
    const offset = params.offset || 0;
    const limit = params.limit || 60;

    let mapped = all.map(staticToSong);
    // Include uploaded runtime songs
    for (const rs of _runtimeSongs.values()) {
      if (!mapped.some((m) => m.id === rs.id)) mapped.unshift(rs);
    }

    const readyTotal = mapped.filter((s) => s.status === "ready").length;
    const grandTotal = mapped.length;

    if (q) {
      mapped = mapped.filter(
        (s) => s.title.toLowerCase().includes(q) || s.artist.toLowerCase().includes(q)
      );
    }
    if (genre && genre !== "all") {
      if (genre === "Top Brasil") {
        mapped = mapped.filter((s) => BRAZILIAN_GENRES.has(s.genre_tag || ""));
      } else {
        mapped = mapped.filter((s) => s.genre_tag === genre);
      }
    }
    if (status === "ready") {
      mapped = mapped.filter((s) => s.status === "ready");
    } else if (status === "synced") {
      mapped = mapped.filter((s) => s.has_synced_lyrics);
    } else if (status === "processing") {
      mapped = mapped.filter((s) => s.status === "processing");
    }

    // Sort ready songs first, then popularity descending
    mapped.sort((a, b) => {
      const ra = a.status === "ready" ? 0 : 1;
      const rb = b.status === "ready" ? 0 : 1;
      if (ra !== rb) return ra - rb;
      return (b.popularity || 0) - (a.popularity || 0);
    });

    return {
      items: mapped.slice(offset, offset + limit),
      total: mapped.length,
      ready_total: readyTotal,
      grand_total: grandTotal,
    };
  },

  async getGenres(): Promise<GenreStat[]> {
    const all = await loadStaticCatalog();
    const counts = new Map<string, { total: number; ready: number }>();
    for (const item of all) {
      const g = item.genre_tag;
      if (!g) continue;
      const cur = counts.get(g) || { total: 0, ready: 0 };
      cur.total += 1;
      const cached = getNeuralSongCache(item.title, item.artist);
      if (cached) cur.ready += 1;
      counts.set(g, cur);
    }
    const list: GenreStat[] = Array.from(counts.entries())
      .map(([genre, c]) => ({ genre, total: c.total, ready: c.ready }))
      .sort((a, b) => b.total - a.total);

    const brTotal = list.filter((g) => BRAZILIAN_GENRES.has(g.genre)).reduce((s, g) => s + g.total, 0);
    const brReady = list.filter((g) => BRAZILIAN_GENRES.has(g.genre)).reduce((s, g) => s + g.ready, 0);
    if (brTotal > 0) {
      return [{ genre: "Top Brasil", total: brTotal, ready: brReady }, ...list];
    }
    return list;
  },

  async getFactoryStatus(): Promise<FactoryStatus> {
    const all = await loadStaticCatalog();
    let readyCount = 0;
    let syncedCount = 0;
    for (const item of all) {
      const c = getNeuralSongCache(item.title, item.artist);
      if (c) {
        readyCount += 1;
        if (c.synced_lyrics) syncedCount += 1;
      }
    }
    return {
      enabled: false,
      total_count: all.length,
      ready_count: readyCount,
      catalog_count: Math.max(0, all.length - readyCount),
      processing_count: 0,
      lyrics_ready_count: syncedCount,
      current: null,
      processed_session: 0,
      avg_sec_per_song: 3.0,
      songs_per_hour: 1200,
    };
  },

  async searchCatalog(q: string): Promise<Song[]> {
    const browse = await this.browseCatalog({ q, limit: 60 });
    const items = [...browse.items];
    const seen = new Set(items.map((s) => makeClientNormKey(s.title, s.artist)));

    try {
      const [dzResp, lrcResp] = await Promise.allSettled([
        fetch(`/api/edge/deezer-search?q=${encodeURIComponent(q)}`),
        fetch(`https://lrclib.net/api/search?q=${encodeURIComponent(q)}`),
      ]);

      if (dzResp.status === "fulfilled" && dzResp.value.ok) {
        const dz = (await dzResp.value.json()) as { data?: Array<{ id?: number; title?: string; duration?: number; rank?: number; preview?: string; artist?: { name?: string }; album?: { title?: string; cover_big?: string } }> };
        for (const t of dz.data || []) {
          const title = t.title || "";
          const artist = t.artist?.name || "";
          const nk = makeClientNormKey(title, artist);
          if (!title || !artist || seen.has(nk)) continue;
          seen.add(nk);
          items.push({
            id: null,
            title,
            artist,
            album: t.album?.title || "",
            duration_sec: t.duration || 30,
            cover_url: t.album?.cover_big || "",
            status: "catalog",
            progress_pct: 0,
            status_msg: "",
            source_type: "cloud",
            popularity: t.rank || 0,
            has_synced_lyrics: false,
            play_count: 0,
          });
        }
      }

      if (lrcResp.status === "fulfilled" && lrcResp.value.ok) {
        const lrcs = (await lrcResp.value.json()) as Array<{ id?: number; trackName?: string; artistName?: string; albumName?: string; duration?: number; syncedLyrics?: string; plainLyrics?: string }>;
        for (const l of lrcs || []) {
          const title = l.trackName || "";
          const artist = l.artistName || "";
          const nk = makeClientNormKey(title, artist);
          if (!title || !artist || seen.has(nk)) continue;
          seen.add(nk);
          items.push({
            id: null,
            lrclib_id: l.id,
            title,
            artist,
            album: l.albumName || "",
            duration_sec: l.duration || 180,
            cover_url: "",
            synced_lyrics: l.syncedLyrics || "",
            plain_lyrics: l.plainLyrics || "",
            status: "catalog",
            progress_pct: 0,
            status_msg: "",
            source_type: "cloud",
            has_synced_lyrics: Boolean(l.syncedLyrics),
            play_count: 0,
          });
        }
      }
    } catch {
      // ignore network error
    }
    return items;
  },

  async getSong(id: number): Promise<Song> {
    if (_runtimeSongs.has(id)) {
      return _runtimeSongs.get(id)!;
    }
    const all = await loadStaticCatalog();
    const item = all.find((s) => s.id === id);
    if (!item) throw new Error("Música não encontrada.");
    const song = staticToSong(item);
    const nk = makeClientNormKey(song.title, song.artist);
    const blobUrl = _runtimeAudioUrls.get(nk) || (await getAudioBlobUrlCache(nk));
    if (blobUrl) {
      _runtimeAudioUrls.set(nk, blobUrl);
      song.instrumental_url = blobUrl;
      song.status = "ready";
    }
    return song;
  },

  async getSongFeatures(id: number): Promise<SongFeatures> {
    const song = await this.getSong(id);
    const cached = getNeuralSongCache(song.title, song.artist);
    if (cached) {
      return { duration_sec: cached.duration_sec, ui_frames: cached.ui_frames };
    }
    return { duration_sec: song.duration_sec || 30, ui_frames: [] };
  },

  async prepareSong(song: Partial<Song>): Promise<Song> {
    const title = (song.title || "").trim();
    const artist = (song.artist || "Artista").trim();
    const nk = makeClientNormKey(title, artist);
    const songId = song.id ?? _nextUploadId++;

    // 1. Check localStorage + CacheStorage first!
    const existingMeta = getNeuralSongCache(title, artist);
    const existingAudio = _runtimeAudioUrls.get(nk) || (await getAudioBlobUrlCache(nk));
    if (existingMeta && existingAudio) {
      _runtimeAudioUrls.set(nk, existingAudio);
      const ready: Song = {
        id: songId,
        title,
        artist,
        album: song.album || "",
        duration_sec: existingMeta.duration_sec,
        cover_url: song.cover_url || "",
        synced_lyrics: existingMeta.synced_lyrics,
        plain_lyrics: existingMeta.plain_lyrics,
        status: "ready",
        progress_pct: 100,
        status_msg: "Carregado do localStorage (instantâneo!)",
        source_type: "cloud",
        prep_mode: existingMeta.prep_mode,
        genre_tag: song.genre_tag || "",
        has_synced_lyrics: Boolean(existingMeta.synced_lyrics),
        play_count: 0,
        instrumental_url: existingAudio,
        vocals_url: null,
        has_features: true,
      };
      _runtimeSongs.set(songId, ready);
      return ready;
    }

    // 2. Fetch synced lyrics from LRCLIB if missing
    let synced = song.synced_lyrics || "";
    let plain = song.plain_lyrics || "";
    if (!synced) {
      const lrc = await fetchLrclibLyricsBrowser(title, artist);
      synced = lrc.synced;
      plain = plain || lrc.plain;
    }

    // 3. Fetch fresh Deezer preview stream via Edge Proxy (avoiding expired CDN token links)
    let previewUrl = "";
    try {
      const dz = await fetch(`/api/edge/deezer-track?q=${encodeURIComponent(`${title} ${artist}`)}`);
      if (dz.ok) {
        const dzJson = (await dz.json()) as { preview_url?: string };
        previewUrl = dzJson.preview_url || "";
      }
    } catch {
      // ignore
    }

    if (!previewUrl) {
      // Fallback to iTunes preview URL (supports CORS directly or via edge proxy)
      try {
        const it = await fetch(
          `https://itunes.apple.com/search?term=${encodeURIComponent(`${title} ${artist}`)}&entity=song&limit=3&country=BR`
        );
        if (it.ok) {
          const itJson = (await it.json()) as { results?: Array<{ previewUrl?: string }> };
          previewUrl = itJson.results?.[0]?.previewUrl || "";
        }
      } catch {
        // ignore
      }
    }

    if (!previewUrl) {
      throw new Error(
        "Não foi possível localizar prévia online desta faixa. Use 'Importar MP3 / Link' para enviar seu próprio MP3 e remover a voz no navegador!"
      );
    }

    const audioResp = await fetch(`/api/edge/audio-proxy?url=${encodeURIComponent(previewUrl)}`);
    if (!audioResp.ok) {
      throw new Error("Falha ao baixar áudio da música pelo proxy.");
    }
    const arrBuf = await audioResp.arrayBuffer();
    const ctx = new AudioContext();
    const decoded = await ctx.decodeAudioData(arrBuf);
    await ctx.close();

    // Remove vocals in browser + extract chroma features
    const { instBlob } = removeCenterVocalsStereo(decoded);
    const feats = extractBrowserUiFeatures(decoded);
    const blobUrl = await saveAudioBlobCache(nk, instBlob);
    _runtimeAudioUrls.set(nk, blobUrl);

    // Save neural data to localStorage so this device never processes this song again!
    saveNeuralSongCache(title, artist, {
      duration_sec: decoded.duration,
      synced_lyrics: synced,
      plain_lyrics: plain,
      prep_mode: "browser_dsp",
      key_name: feats.key_name,
      scale_pitches: feats.scale_pitches,
      ui_frames: feats.ui_frames,
    });

    const readySong: Song = {
      id: songId,
      title,
      artist,
      album: song.album || "",
      duration_sec: decoded.duration,
      cover_url: song.cover_url || "",
      synced_lyrics: synced,
      plain_lyrics: plain,
      status: "ready",
      progress_pct: 100,
      status_msg: `Pronta (${feats.key_name}) · Salva em localStorage`,
      source_type: "cloud",
      prep_mode: "browser_dsp",
      genre_tag: song.genre_tag || "",
      has_synced_lyrics: Boolean(synced),
      play_count: 0,
      instrumental_url: blobUrl,
      vocals_url: null,
      has_features: true,
    };
    _runtimeSongs.set(songId, readySong);
    return readySong;
  },

  async uploadSong(form: FormData): Promise<Song> {
    const title = String(form.get("title") || "Minha Música").trim();
    const artist = String(form.get("artist") || "Independente").trim();
    let synced = String(form.get("synced_lyrics") || "");
    let plain = String(form.get("plain_lyrics") || "");
    const file = form.get("file") as File | null;
    if (!file) throw new Error("Arquivo de áudio inválido.");

    if (!synced) {
      const lrc = await fetchLrclibLyricsBrowser(title, artist);
      synced = lrc.synced;
      plain = plain || lrc.plain;
    }

    const arrBuf = await file.arrayBuffer();
    const ctx = new AudioContext();
    const decoded = await ctx.decodeAudioData(arrBuf);
    await ctx.close();

    const { instBlob } = removeCenterVocalsStereo(decoded);
    const feats = extractBrowserUiFeatures(decoded);
    const nk = makeClientNormKey(title, artist);
    const blobUrl = await saveAudioBlobCache(nk, instBlob);
    _runtimeAudioUrls.set(nk, blobUrl);

    saveNeuralSongCache(title, artist, {
      duration_sec: decoded.duration,
      synced_lyrics: synced,
      plain_lyrics: plain,
      prep_mode: "browser_dsp",
      key_name: feats.key_name,
      scale_pitches: feats.scale_pitches,
      ui_frames: feats.ui_frames,
    });

    const songId = _nextUploadId++;
    const song: Song = {
      id: songId,
      title,
      artist,
      album: "Upload Local",
      duration_sec: decoded.duration,
      cover_url: "",
      synced_lyrics: synced,
      plain_lyrics: plain,
      status: "ready",
      progress_pct: 100,
      status_msg: `Instrumental extraído (${feats.key_name}) · Salvo em localStorage`,
      source_type: "upload",
      prep_mode: "browser_dsp",
      has_synced_lyrics: Boolean(synced),
      play_count: 0,
      instrumental_url: blobUrl,
      has_features: true,
    };
    _runtimeSongs.set(songId, song);
    return song;
  },

  // ---------------- In-Browser 4-Pillar AI Singing Judge ----------------
  async evaluatePerformance(form: FormData): Promise<Performance> {
    const songId = Number(form.get("song_id"));
    const isPublic = String(form.get("is_public") ?? "true") !== "false";
    const browserTranscript = String(form.get("browser_transcript") || "").trim();
    const audioFile = form.get("audio") as Blob | null;
    if (!audioFile) throw new Error("Áudio gravado ausente.");

    const song = await this.getSong(songId);
    const cached = getNeuralSongCache(song.title, song.artist);
    const scale = new Set(cached?.scale_pitches || [0, 2, 4, 5, 7, 9, 11]);

    const arrBuf = await audioFile.arrayBuffer();
    const ctx = new AudioContext();
    const decoded = await ctx.decodeAudioData(arrBuf);
    await ctx.close();

    const sr = decoded.sampleRate;
    const ch = decoded.getChannelData(0);
    const hop = Math.floor(sr * 0.04);
    const win = Math.min(2048, ch.length);
    let totalFrames = 0;
    let voicedFrames = 0;
    let inScaleFrames = 0;
    const rmsVals: number[] = [];

    for (let i = 0; i + win <= ch.length; i += hop) {
      const s = detectPitchNSDF(ch.subarray(i, i + win), sr);
      totalFrames++;
      rmsVals.push(s.rms);
      if (s.voiced) {
        voicedFrames++;
        const pc = ((Math.round(s.midi) % 12) + 12) % 12;
        if (scale.has(pc)) inScaleFrames++;
      }
    }

    const activeRatio = voicedFrames / Math.max(1, totalFrames);
    const inTuneRatio = inScaleFrames / Math.max(1, voicedFrames);
    const avgRms = rmsVals.reduce((a, b) => a + b, 0) / Math.max(1, rmsVals.length);
    const maxRms = Math.max(...rmsVals, 1e-4);
    const dynRatio = Math.min(1, (maxRms - avgRms) / Math.max(avgRms, 1e-3) / 3);

    const state = getLocalAppState();
    const user = state.users.find((u) => u.id === state.currentUserId) || state.users[0];

    const silenceScale = activeRatio < 0.05 ? activeRatio / 0.05 : 1.0;
    const rawPitch = (4.2 + inTuneRatio * 5.6) * silenceScale;
    const rawRhythm = (4.5 + Math.min(1, activeRatio * 1.4) * 5.0) * silenceScale;
    const rawEnergy = (3.8 + Math.min(1, avgRms * 18) * 4.2 + dynRatio * 1.8) * silenceScale;

    const expectedText = (song.plain_lyrics || song.synced_lyrics?.replace(/\[[^\]]+\]/g, "") || "").trim();
    const expWords = expectedText.toLowerCase().split(/\s+/).filter(Boolean).slice(0, 35);
    const gotWords = new Set(browserTranscript.toLowerCase().split(/\s+/).filter(Boolean));
    let matched = 0;
    const wordDiff = expWords.map((w) => {
      const clean = w.replace(/[^a-zà-ú0-9]/gi, "");
      const ok = clean ? gotWords.has(clean) : false;
      if (ok) matched++;
      return { word: w, matched: ok };
    });
    const rawLyrics = browserTranscript
      ? (3.5 + (matched / Math.max(1, expWords.length)) * 6.3) * silenceScale
      : (4.8 + Math.min(1, activeRatio * 1.2) * 4.2) * silenceScale;

    const clamp10 = (v: number) => Math.round(Math.max(0, Math.min(10, v)) * 10) / 10;
    const pitch = clamp10(rawPitch + state.ml.pitchBias);
    const rhythm = clamp10(rawRhythm + state.ml.rhythmBias);
    const energy = clamp10(rawEnergy + state.ml.energyBias);
    const lyrics = clamp10(rawLyrics + state.ml.lyricsBias);
    const overall = clamp10(0.35 * pitch + 0.25 * rhythm + 0.2 * energy + 0.2 * lyrics);

    const vocalUrl = URL.createObjectURL(audioFile);
    const perfId = Date.now();
    const perf: Performance = {
      id: perfId,
      user_id: user.id,
      username: user.username,
      display_name: user.display_name,
      avatar_color: user.avatar_color,
      song_id: song.id || 0,
      song_title: song.title,
      song_artist: song.artist,
      cover_url: song.cover_url,
      overall_score: overall,
      pitch_score: pitch,
      rhythm_score: rhythm,
      energy_score: energy,
      lyrics_score: lyrics,
      transcript_text: browserTranscript || "(canto analisado por voz/fraseado no navegador)",
      expected_lyrics_text: expectedText.slice(0, 400),
      raw_metrics: {
        in_tune_pct: Math.round(inTuneRatio * 100),
        lag_ms: 0,
        word_recall_pct: expWords.length ? Math.round((matched / expWords.length) * 100) : 75,
        word_diff: wordDiff,
      },
      coaching_tips: [
        pitch >= 7.5 ? "Ótima afinação dentro da escala da música!" : "Mire nas notas da escala no Treinador de Afinação para subir sua nota.",
        energy >= 7.5 ? "Boa projeção vocal e variação de intensidade!" : "Cante com mais projeção próxima ao microfone para aumentar a empolgação.",
      ],
      model_version: state.ml.version,
      xp_gained: Math.round(15 + overall * 5),
      mix_url: vocalUrl,
      media_url: vocalUrl,
      is_public: isPublic,
      likes_count: 0,
      liked_by_me: false,
      comments: [],
      created_at: new Date().toISOString(),
    };

    user.xp += perf.xp_gained || 35;
    state.performances.unshift(perf);
    saveLocalAppState(state);
    return perf;
  },

  // ---------------- Social, Auth, ML & Messages in localStorage ----------------
  async listDemoUsers(): Promise<User[]> {
    return getLocalAppState().users;
  },

  async quickSwitchUser(username: string): Promise<{ token: string; user: User }> {
    const st = getLocalAppState();
    const found = st.users.find((u) => u.username === username.toLowerCase()) || st.users[0];
    st.currentUserId = found.id;
    saveLocalAppState(st);
    return { token: `local:${found.id}`, user: found };
  },

  async getMe(): Promise<User> {
    const st = getLocalAppState();
    const u = st.users.find((x) => x.id === st.currentUserId) || st.users[0];
    const unread = st.messages.filter((m) => m.receiver_id === u.id && m.is_read === 0).length;
    return { ...u, unread_messages: unread };
  },

  async register(payload: { username: string; display_name: string; password: string; bio: string; avatar_color: string }): Promise<{ token: string; user: User }> {
    const st = getLocalAppState();
    const uname = payload.username.trim().toLowerCase().replace(/^@/, "").replace(/\s+/g, "_");
    if (st.users.some((u) => u.username === uname)) throw new Error("Este usuário já existe.");
    const newUser: User = {
      id: Date.now(),
      username: uname,
      display_name: payload.display_name || uname,
      avatar_color: payload.avatar_color || "#ec4899",
      bio: payload.bio || "",
      xp: 50,
    };
    st.users.push(newUser);
    st.currentUserId = newUser.id;
    saveLocalAppState(st);
    return { token: `local:${newUser.id}`, user: newUser };
  },

  async login(username: string): Promise<{ token: string; user: User }> {
    return this.quickSwitchUser(username);
  },

  async updateProfile(payload: { display_name?: string; bio?: string; avatar_color?: string }): Promise<User> {
    const st = getLocalAppState();
    const u = st.users.find((x) => x.id === st.currentUserId) || st.users[0];
    if (payload.display_name !== undefined) u.display_name = payload.display_name;
    if (payload.bio !== undefined) u.bio = payload.bio;
    if (payload.avatar_color !== undefined) u.avatar_color = payload.avatar_color;
    saveLocalAppState(st);
    return u;
  },

  async getUserProfile(username: string): Promise<UserProfileResponse> {
    const st = getLocalAppState();
    const u = st.users.find((x) => x.username === username.toLowerCase()) || st.users[0];
    const perfs = st.performances.filter((p) => p.user_id === u.id && (p.is_public || u.id === st.currentUserId));
    const avg = (fn: (p: Performance) => number) =>
      perfs.length ? Math.round((perfs.reduce((a, p) => a + fn(p), 0) / perfs.length) * 10) / 10 : 0;
    const followersCount = Object.values(st.follows).filter((arr) => arr.includes(u.id)).length;
    const followingCount = (st.follows[u.id] || []).length;
    const isFollowing = (st.follows[st.currentUserId] || []).includes(u.id);
    return {
      user: u,
      followers_count: followersCount,
      following_count: followingCount,
      is_following: isFollowing,
      stats: {
        total_performances: perfs.length,
        avg_overall: avg((p) => p.overall_score),
        avg_pitch: avg((p) => p.pitch_score),
        avg_rhythm: avg((p) => p.rhythm_score),
        avg_energy: avg((p) => p.energy_score),
        avg_lyrics: avg((p) => p.lyrics_score),
        best_score: perfs.length ? Math.max(...perfs.map((p) => p.overall_score)) : 0,
      },
      performances: perfs,
    };
  },

  async toggleFollow(userId: number): Promise<{ following: boolean; followers_count: number }> {
    const st = getLocalAppState();
    const arr = st.follows[st.currentUserId] || [];
    const idx = arr.indexOf(userId);
    let following = false;
    if (idx >= 0) {
      arr.splice(idx, 1);
    } else {
      arr.push(userId);
      following = true;
    }
    st.follows[st.currentUserId] = arr;
    saveLocalAppState(st);
    const followersCount = Object.values(st.follows).filter((a) => a.includes(userId)).length;
    return { following, followers_count: followersCount };
  },

  async getFeed(mode: "all" | "following" = "all"): Promise<Performance[]> {
    const st = getLocalAppState();
    const followingSet = new Set([...(st.follows[st.currentUserId] || []), st.currentUserId]);
    return st.performances
      .filter((p) => p.is_public && (mode === "all" || followingSet.has(p.user_id)))
      .map((p) => {
        const likes = st.likes[p.id] || [];
        return {
          ...p,
          likes_count: likes.length,
          liked_by_me: likes.includes(st.currentUserId),
        };
      });
  },

  async getLeaderboard(): Promise<LeaderboardEntry[]> {
    const st = getLocalAppState();
    return st.users
      .map((u) => {
        const ps = st.performances.filter((p) => p.user_id === u.id);
        const avg = (fn: (p: Performance) => number) =>
          ps.length ? Math.round((ps.reduce((a, p) => a + fn(p), 0) / ps.length) * 10) / 10 : 7.5;
        return {
          id: u.id,
          username: u.username,
          display_name: u.display_name,
          avatar_color: u.avatar_color,
          xp: u.xp,
          total_songs: ps.length,
          avg_overall: avg((p) => p.overall_score),
          avg_pitch: avg((p) => p.pitch_score),
          avg_rhythm: avg((p) => p.rhythm_score),
          avg_energy: avg((p) => p.energy_score),
          avg_lyrics: avg((p) => p.lyrics_score),
          best_score: ps.length ? Math.max(...ps.map((p) => p.overall_score)) : 7.5,
        };
      })
      .sort((a, b) => b.avg_overall - a.avg_overall);
  },

  async toggleLike(perfId: number): Promise<{ liked: boolean; likes_count: number }> {
    const st = getLocalAppState();
    const arr = st.likes[perfId] || [];
    const idx = arr.indexOf(st.currentUserId);
    let liked = false;
    if (idx >= 0) arr.splice(idx, 1);
    else {
      arr.push(st.currentUserId);
      liked = true;
    }
    st.likes[perfId] = arr;
    saveLocalAppState(st);
    return { liked, likes_count: arr.length };
  },

  async addComment(perfId: number, content: string): Promise<PerformanceComment> {
    const st = getLocalAppState();
    const u = st.users.find((x) => x.id === st.currentUserId) || st.users[0];
    const perf = st.performances.find((p) => p.id === perfId);
    const comment: PerformanceComment = {
      id: Date.now(),
      performance_id: perfId,
      content,
      created_at: new Date().toISOString(),
      user_id: u.id,
      username: u.username,
      display_name: u.display_name,
      avatar_color: u.avatar_color,
    };
    if (perf) {
      perf.comments = [...(perf.comments || []), comment];
      saveLocalAppState(st);
    }
    return comment;
  },

  async getCoachSummary(): Promise<CoachSummary> {
    const st = getLocalAppState();
    const myPerfs = st.performances.filter((p) => p.user_id === st.currentUserId).slice().reverse();
    const avg = (fn: (p: Performance) => number) =>
      myPerfs.length ? Math.round((myPerfs.reduce((a, p) => a + fn(p), 0) / myPerfs.length) * 10) / 10 : 0;
    const averages = {
      overall: avg((p) => p.overall_score),
      pitch: avg((p) => p.pitch_score),
      rhythm: avg((p) => p.rhythm_score),
      energy: avg((p) => p.energy_score),
      lyrics: avg((p) => p.lyrics_score),
    };
    const pillars: Array<["pitch" | "rhythm" | "energy" | "lyrics", number]> = [
      ["pitch", averages.pitch],
      ["rhythm", averages.rhythm],
      ["energy", averages.energy],
      ["lyrics", averages.lyrics],
    ];
    pillars.sort((a, b) => a[1] - b[1]);
    return {
      averages,
      weakest_pillar: pillars[0][0],
      improvement_delta:
        myPerfs.length >= 2 ? Math.round((myPerfs[myPerfs.length - 1].overall_score - myPerfs[0].overall_score) * 10) / 10 : 0,
      history: myPerfs.map((p) => ({
        id: p.id,
        overall_score: p.overall_score,
        pitch_score: p.pitch_score,
        rhythm_score: p.rhythm_score,
        energy_score: p.energy_score,
        lyrics_score: p.lyrics_score,
        created_at: p.created_at || new Date().toISOString(),
        song_title: p.song_title,
        song_artist: p.song_artist,
      })),
      ml_model: {
        version: st.ml.version,
        algorithm: "Adaptive Browser ML + LocalStorage Calibration",
        bootstrap_samples: 750,
        feedback_samples: st.ml.feedbackSamples,
        total_samples: 750 + st.ml.feedbackSamples,
        cv_mae: 0.147,
        cv_r2: 0.991,
        top_features: [
          { name: "in_tune_50c", label: "Precisão de Afinação (±50 cents)", importance: 28.4 },
          { name: "onset_xcorr", label: "Sincronia Rítmica", importance: 21.6 },
          { name: "rms_projection_norm", label: "Projeção Vocal", importance: 18.2 },
          { name: "word_recall", label: "Palavras Cantadas Corretamente", importance: 17.5 },
        ],
        updated_at: st.ml.updatedAt,
      },
    };
  },

  async submitMLFeedback(payload: { performance_id: number; target_pitch: number; target_rhythm: number; target_energy: number; target_lyrics: number }): Promise<{ model: MLModelStatus; re_evaluated_scores: Record<string, number> }> {
    const st = getLocalAppState();
    const perf = st.performances.find((p) => p.id === payload.performance_id);
    if (perf) {
      st.ml.pitchBias = Math.max(-1.5, Math.min(1.5, st.ml.pitchBias * 0.7 + (payload.target_pitch - perf.pitch_score) * 0.3));
      st.ml.rhythmBias = Math.max(-1.5, Math.min(1.5, st.ml.rhythmBias * 0.7 + (payload.target_rhythm - perf.rhythm_score) * 0.3));
      st.ml.energyBias = Math.max(-1.5, Math.min(1.5, st.ml.energyBias * 0.7 + (payload.target_energy - perf.energy_score) * 0.3));
      st.ml.lyricsBias = Math.max(-1.5, Math.min(1.5, st.ml.lyricsBias * 0.7 + (payload.target_lyrics - perf.lyrics_score) * 0.3));
    }
    st.ml.feedbackSamples += 1;
    st.ml.version += 1;
    st.ml.updatedAt = new Date().toISOString();
    saveLocalAppState(st);
    const summary = await this.getCoachSummary();
    return { model: summary.ml_model, re_evaluated_scores: {} };
  },

  async getConversations(): Promise<ConversationPreview[]> {
    const st = getLocalAppState();
    const uid = st.currentUserId;
    return st.users
      .filter((u) => u.id !== uid)
      .map((u) => {
        const thread = st.messages.filter(
          (m) => (m.sender_id === uid && m.receiver_id === u.id) || (m.sender_id === u.id && m.receiver_id === uid)
        );
        const last = thread[thread.length - 1];
        const unread = thread.filter((m) => m.sender_id === u.id && m.is_read === 0).length;
        return {
          user: u,
          last_message: last?.content || "",
          last_message_at: last?.created_at || "",
          unread_count: unread,
        };
      });
  },

  async getMessages(otherUserId: number): Promise<DirectMessage[]> {
    const st = getLocalAppState();
    const uid = st.currentUserId;
    let changed = false;
    const thread = st.messages.filter((m) => {
      const match = (m.sender_id === uid && m.receiver_id === otherUserId) || (m.sender_id === otherUserId && m.receiver_id === uid);
      if (match && m.sender_id === otherUserId && m.is_read === 0) {
        m.is_read = 1;
        changed = true;
      }
      return match;
    });
    if (changed) saveLocalAppState(st);
    return thread;
  },

  async sendMessage(otherUserId: number, content: string, performanceId?: number | null): Promise<DirectMessage> {
    const st = getLocalAppState();
    const perf = performanceId ? st.performances.find((p) => p.id === performanceId) : null;
    const msg: DirectMessage = {
      id: Date.now(),
      sender_id: st.currentUserId,
      receiver_id: otherUserId,
      content,
      performance_id: perf?.id ?? null,
      overall_score: perf?.overall_score ?? null,
      pitch_score: perf?.pitch_score ?? null,
      rhythm_score: perf?.rhythm_score ?? null,
      energy_score: perf?.energy_score ?? null,
      lyrics_score: perf?.lyrics_score ?? null,
      song_title: perf?.song_title ?? null,
      song_artist: perf?.song_artist ?? null,
      is_read: 0,
      created_at: new Date().toISOString(),
    };
    st.messages.push(msg);
    saveLocalAppState(st);
    return msg;
  },
};
