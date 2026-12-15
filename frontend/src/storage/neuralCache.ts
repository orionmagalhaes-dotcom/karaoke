/**
 * Persistent localStorage + CacheStorage engine for Neural AI vocal/karaoke data,
 * ML model calibration weights, and standalone social/performance state.
 */

import type { DirectMessage, Performance, SongFeatures, User } from "../types";

const NSONG_PREFIX = "vozativa_nsong:";
const NSONG_INDEX_KEY = "vozativa_nsong_index_v1";
const AUDIO_CACHE_NAME = "vozativa-neural-audio-v1";
const APP_STATE_KEY = "vozativa_app_state_v1";
const MAX_CACHED_SONGS = 75;
const MAX_STORAGE_BYTES = 3_600_000; // ~3.6 MB guard inside browser 5 MB localStorage quota

export interface CachedNeuralSong {
  norm_key: string;
  title: string;
  artist: string;
  duration_sec: number;
  synced_lyrics: string;
  plain_lyrics: string;
  prep_mode: string;
  key_name?: string;
  scale_pitches?: number[];
  ui_frames: [number, number, number, number][];
  saved_at: string;
}

interface CacheIndexEntry {
  key: string;
  bytes: number;
  ts: number;
}

export function makeClientNormKey(title: string, artist: string): string {
  const norm = (s: string) =>
    (s || "")
      .normalize("NFKD")
      .replace(/[\u0300-\u036f]/g, "")
      .replace(/\([^)]*\)|\[[^\]]*\]/g, " ")
      .replace(/\s*(?:-|\u2013|\u2014)\s*(?:ao vivo|live|remaster.*|acustico|acoustic|version).*$/i, "")
      .replace(/\s+(?:feat\.?|ft\.?|part\.?)\s+.*$/i, "")
      .toLowerCase()
      .replace(/[^a-z0-9\s]/g, " ")
      .replace(/\s+/g, " ")
      .trim();
  return `${norm(title)}|${norm(artist)}`;
}

function readIndex(): CacheIndexEntry[] {
  try {
    const raw = localStorage.getItem(NSONG_INDEX_KEY);
    return raw ? (JSON.parse(raw) as CacheIndexEntry[]) : [];
  } catch {
    return [];
  }
}

function writeIndex(idx: CacheIndexEntry[]): void {
  try {
    localStorage.setItem(NSONG_INDEX_KEY, JSON.stringify(idx));
  } catch {
    // ignore
  }
}

export function hasNeuralSongCache(title: string, artist: string): boolean {
  try {
    const nk = makeClientNormKey(title, artist);
    return localStorage.getItem(NSONG_PREFIX + nk) !== null;
  } catch {
    return false;
  }
}

export function getNeuralSongCache(title: string, artist: string): CachedNeuralSong | null {
  try {
    const nk = makeClientNormKey(title, artist);
    const raw = localStorage.getItem(NSONG_PREFIX + nk);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as CachedNeuralSong;
    // Touch LRU timestamp
    const idx = readIndex().filter((e) => e.key !== nk);
    idx.push({ key: nk, bytes: raw.length, ts: Date.now() });
    writeIndex(idx);
    return parsed;
  } catch {
    return null;
  }
}

export function saveNeuralSongCache(
  title: string,
  artist: string,
  data: Omit<CachedNeuralSong, "norm_key" | "title" | "artist" | "saved_at">
): void {
  try {
    const nk = makeClientNormKey(title, artist);
    // Compact ui_frames to ~1200 frames max so JSON fits comfortably in localStorage
    const step = data.ui_frames.length > 1400 ? Math.ceil(data.ui_frames.length / 1200) : 1;
    const compactFrames = step > 1 ? data.ui_frames.filter((_, i) => i % step === 0) : data.ui_frames;

    const payload: CachedNeuralSong = {
      norm_key: nk,
      title,
      artist,
      duration_sec: data.duration_sec,
      synced_lyrics: data.synced_lyrics || "",
      plain_lyrics: data.plain_lyrics || "",
      prep_mode: data.prep_mode || "karaoke_yt",
      key_name: data.key_name || "",
      scale_pitches: data.scale_pitches || [0, 2, 4, 5, 7, 9, 11],
      ui_frames: compactFrames,
      saved_at: new Date().toISOString(),
    };

    const json = JSON.stringify(payload);
    let idx = readIndex().filter((e) => e.key !== nk);
    let totalBytes = idx.reduce((acc, e) => acc + e.bytes, 0) + json.length;

    while ((idx.length >= MAX_CACHED_SONGS || totalBytes > MAX_STORAGE_BYTES) && idx.length > 0) {
      const oldest = idx.shift()!;
      localStorage.removeItem(NSONG_PREFIX + oldest.key);
      totalBytes -= oldest.bytes;
    }

    try {
      localStorage.setItem(NSONG_PREFIX + nk, json);
    } catch {
      // Emergency eviction on QuotaExceededError
      while (idx.length > 0) {
        const oldest = idx.shift()!;
        localStorage.removeItem(NSONG_PREFIX + oldest.key);
      }
      localStorage.setItem(NSONG_PREFIX + nk, json);
    }
    idx.push({ key: nk, bytes: json.length, ts: Date.now() });
    writeIndex(idx);
  } catch {
    // ignore quota failures gracefully
  }
}

export function getNeuralCacheStats(): { count: number; totalKB: number } {
  const idx = readIndex();
  const bytes = idx.reduce((s, e) => s + e.bytes, 0);
  return { count: idx.length, totalKB: Math.round(bytes / 1024) };
}

export async function clearNeuralSongCache(): Promise<void> {
  const idx = readIndex();
  for (const item of idx) {
    localStorage.removeItem(NSONG_PREFIX + item.key);
  }
  localStorage.removeItem(NSONG_INDEX_KEY);
  try {
    if ("caches" in window) {
      await caches.delete(AUDIO_CACHE_NAME);
    }
  } catch {
    // ignore
  }
}

export async function saveAudioBlobCache(normKey: string, blob: Blob): Promise<string> {
  const objectUrl = URL.createObjectURL(blob);
  try {
    if ("caches" in window) {
      const cache = await caches.open(AUDIO_CACHE_NAME);
      const req = new Request(`/__neural_audio/${encodeURIComponent(normKey)}`);
      await cache.put(
        req,
        new Response(blob, {
          headers: { "Content-Type": blob.type || "audio/wav" },
        })
      );
    }
  } catch {
    // ignore CacheStorage unavailability
  }
  return objectUrl;
}

export async function getAudioBlobUrlCache(normKey: string): Promise<string | null> {
  try {
    if (!("caches" in window)) return null;
    const cache = await caches.open(AUDIO_CACHE_NAME);
    const resp = await cache.match(`/__neural_audio/${encodeURIComponent(normKey)}`);
    if (!resp) return null;
    const blob = await resp.blob();
    return URL.createObjectURL(blob);
  } catch {
    return null;
  }
}

// ---------------- Local ML Calibration + Social Persistence ----------------

export interface LocalAppState {
  currentUserId: number;
  users: User[];
  performances: Performance[];
  follows: Record<number, number[]>; // followerId -> followingIds[]
  likes: Record<number, number[]>; // perfId -> userIds[]
  messages: DirectMessage[];
  ml: {
    version: number;
    feedbackSamples: number;
    pitchBias: number;
    rhythmBias: number;
    energyBias: number;
    lyricsBias: number;
    updatedAt: string;
  };
}

const DEFAULT_USERS: User[] = [
  { id: 1, username: "voce_cantor", display_name: "Você (Cantor)", avatar_color: "#ec4899", bio: "Explorando o palco do VozAtiva! Pronto para melhorar minha afinação.", xp: 140 },
  { id: 2, username: "marina_voz", display_name: "Marina Silva", avatar_color: "#8b5cf6", bio: "Apaixonada por MPB, pop acústico e duetos de karaokê.", xp: 380 },
  { id: 3, username: "lucas_sertanejo", display_name: "Lucas Mendes", avatar_color: "#06b6d4", bio: "Clássicos sertanejos e modão toda sexta-feira!", xp: 340 },
  { id: 4, username: "bia_pop", display_name: "Beatriz Costa", avatar_color: "#f59e0b", bio: "Diva do pop internacional e desafios de alcance vocal.", xp: 410 },
  { id: 5, username: "rafa_rock", display_name: "Rafael Rocha", avatar_color: "#10b981", bio: "Rock nacional anos 80/90 e muita empolgação no microfone.", xp: 290 },
];

const DEFAULT_PERFS: Performance[] = [
  {
    id: 101,
    user_id: 2,
    username: "marina_voz",
    display_name: "Marina Silva",
    avatar_color: "#8b5cf6",
    song_id: 1,
    song_title: "Evidências",
    song_artist: "Chitãozinho & Xororó",
    cover_url: "",
    overall_score: 9.2,
    pitch_score: 9.4,
    rhythm_score: 9.1,
    energy_score: 8.9,
    lyrics_score: 9.3,
    transcript_text: "E nessa loucura de dizer que não te quero...",
    expected_lyrics_text: "E nessa loucura de dizer que não te quero",
    raw_metrics: { in_tune_pct: 91, lag_ms: 8, word_recall_pct: 93 },
    coaching_tips: ["Ótima afinação! Sua voz acompanhou os intervalos com firmeza."],
    model_version: 4,
    is_public: true,
    likes_count: 3,
    liked_by_me: true,
    comments: [
      { id: 1, performance_id: 101, user_id: 4, username: "bia_pop", display_name: "Beatriz Costa", avatar_color: "#f59e0b", content: "Arrasou nesse refrão!", created_at: "2026-12-14T18:00:00Z" },
    ],
    created_at: "2026-12-14T17:40:00Z",
  },
  {
    id: 102,
    user_id: 3,
    username: "lucas_sertanejo",
    display_name: "Lucas Mendes",
    avatar_color: "#06b6d4",
    song_id: 2,
    song_title: "Infiel",
    song_artist: "Marília Mendonça",
    cover_url: "",
    overall_score: 8.7,
    pitch_score: 8.5,
    rhythm_score: 8.8,
    energy_score: 9.2,
    lyrics_score: 8.4,
    transcript_text: "Isso não é uma disputa, eu não quero te ver...",
    expected_lyrics_text: "Isso não é uma disputa",
    raw_metrics: { in_tune_pct: 84, lag_ms: 14, word_recall_pct: 86 },
    coaching_tips: ["Presença vocal marcante! Ótima projeção e emoção."],
    model_version: 4,
    is_public: true,
    likes_count: 2,
    liked_by_me: false,
    comments: [],
    created_at: "2026-12-14T19:10:00Z",
  },
];

const DEFAULT_MESSAGES: DirectMessage[] = [
  {
    id: 1,
    sender_id: 2,
    receiver_id: 1,
    content: "Oi! Bem-vindo ao VozAtiva Karaokê 🎤 Escolha um Sertanejo ou MPB no catálogo para cantar agora!",
    performance_id: 101,
    overall_score: 9.2,
    pitch_score: 9.4,
    rhythm_score: 9.1,
    energy_score: 8.9,
    lyrics_score: 9.3,
    song_title: "Evidências",
    song_artist: "Chitãozinho & Xororó",
    is_read: 0,
    created_at: "2026-12-14T18:15:00Z",
  },
  {
    id: 2,
    sender_id: 4,
    receiver_id: 1,
    content: "Os dados neurais ficam salvos no seu dispositivo (localStorage) — na segunda vez a música abre na hora!",
    performance_id: null,
    is_read: 0,
    created_at: "2026-12-14T18:20:00Z",
  },
];

export function getLocalAppState(): LocalAppState {
  try {
    const raw = localStorage.getItem(APP_STATE_KEY);
    if (raw) {
      return JSON.parse(raw) as LocalAppState;
    }
  } catch {
    // ignore
  }
  const initial: LocalAppState = {
    currentUserId: 1,
    users: DEFAULT_USERS,
    performances: DEFAULT_PERFS,
    follows: { 1: [2, 3, 4] },
    likes: { 101: [1, 3, 4], 102: [2, 5] },
    messages: DEFAULT_MESSAGES,
    ml: {
      version: 4,
      feedbackSamples: 0,
      pitchBias: 0,
      rhythmBias: 0,
      energyBias: 0,
      lyricsBias: 0,
      updatedAt: new Date().toISOString(),
    },
  };
  saveLocalAppState(initial);
  return initial;
}

export function saveLocalAppState(state: LocalAppState): void {
  try {
    // Avoid saving transient blob URLs in localStorage
    const cleanState: LocalAppState = {
      ...state,
      performances: state.performances.slice(0, 60).map((p) => ({
        ...p,
        media_url: p.media_url?.startsWith("blob:") ? null : p.media_url,
        mix_url: p.mix_url?.startsWith("blob:") ? null : p.mix_url,
      })),
    };
    localStorage.setItem(APP_STATE_KEY, JSON.stringify(cleanState));
  } catch {
    // ignore
  }
}

export function getCachedSongFeatures(songTitle: string, songArtist: string): SongFeatures | null {
  const cached = getNeuralSongCache(songTitle, songArtist);
  if (!cached) return null;
  return {
    duration_sec: cached.duration_sec,
    ui_frames: cached.ui_frames,
  };
}
