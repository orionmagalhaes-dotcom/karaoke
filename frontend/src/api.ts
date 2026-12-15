import { cloudApi } from "./engine/cloudMode";
import { getNeuralSongCache, saveNeuralSongCache } from "./storage/neuralCache";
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
} from "./types";

const TOKEN_KEY = "vozativa_token";
const BACKEND_URL_KEY = "vozativa_backend_url";

export function getStoredToken(): string | null {
  return localStorage.getItem(TOKEN_KEY);
}

export function setStoredToken(token: string | null): void {
  if (token) localStorage.setItem(TOKEN_KEY, token);
  else localStorage.removeItem(TOKEN_KEY);
}

function trimBase(url: string): string {
  return url.trim().replace(/\/+$/, "");
}

/**
 * Base URL of the Python backend (e.g. the Render service). An empty string means the
 * backend runs on the same origin (local `iniciar_karaoke.bat` or self-hosted server).
 * Resolution order: runtime override in localStorage > build-time VITE_BACKEND_URL.
 */
export function getBackendBase(): string {
  try {
    const stored = localStorage.getItem(BACKEND_URL_KEY);
    if (stored) return trimBase(stored);
  } catch {
    // ignore (private mode / storage disabled)
  }
  return trimBase(import.meta.env.VITE_BACKEND_URL || "");
}

export function setBackendBase(url: string | null): void {
  if (url && url.trim()) localStorage.setItem(BACKEND_URL_KEY, trimBase(url));
  else localStorage.removeItem(BACKEND_URL_KEY);
  resetBackendMode();
}

function withBase(path: string): string {
  if (/^https?:\/\//i.test(path)) return path;
  return `${getBackendBase()}${path}`;
}

function absolutizeUrl(url: string): string {
  const base = getBackendBase();
  if (!base) return url;
  return /^\/(media|api)\//.test(url) ? `${base}${url}` : url;
}

/** Rewrite relative `/media/*` and `/api/*` URLs returned by the remote backend into absolute ones. */
function absolutizeDeep<T>(value: T): T {
  if (typeof value === "string") return absolutizeUrl(value) as unknown as T;
  if (Array.isArray(value)) return value.map((v) => absolutizeDeep(v)) as unknown as T;
  if (value && typeof value === "object") {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) out[k] = absolutizeDeep(v);
    return out as unknown as T;
  }
  return value;
}

export type BackendMode = "local-python" | "cloud-standalone";

// How long a negative (degraded) result is trusted before probing the server again, so the
// app recovers on its own as soon as the Python backend becomes reachable again.
const MODE_RETRY_MS = 12000;

let _mode: BackendMode | null = null;
let _modePromise: Promise<BackendMode> | null = null;
let _modeCheckedAt = 0;
const _modeListeners = new Set<(mode: BackendMode) => void>();

function resetBackendMode(): void {
  _mode = null;
  _modePromise = null;
  _modeCheckedAt = 0;
}

async function detectBackendMode(): Promise<BackendMode> {
  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 8000);
    const resp = await fetch(withBase("/api/health"), { method: "GET", signal: controller.signal });
    clearTimeout(timer);
    if (resp.ok) {
      const data = (await resp.json()) as { status?: string; ml?: unknown };
      if (data.status === "ok" && data.ml) return "local-python";
    }
  } catch {
    // unreachable or timed out
  }
  return "cloud-standalone";
}

export function getBackendMode(): Promise<BackendMode> {
  // A reachable Python backend is sticky: no need to re-probe on every call.
  if (_mode === "local-python") return Promise.resolve(_mode);
  if (_modePromise) return _modePromise;
  if (_mode && Date.now() - _modeCheckedAt < MODE_RETRY_MS) return Promise.resolve(_mode);
  _modePromise = detectBackendMode().then((mode) => {
    _mode = mode;
    _modeCheckedAt = Date.now();
    _modePromise = null;
    _modeListeners.forEach((cb) => cb(mode));
    return mode;
  });
  return _modePromise;
}

/** Force a fresh probe (e.g. the user pasted a new server address, or clicked "Reconectar"). */
export function refreshBackendMode(): Promise<BackendMode> {
  resetBackendMode();
  return getBackendMode();
}

/** Observe mode changes so the UI can warn the user instead of degrading silently. */
export function onBackendModeChange(cb: (mode: BackendMode) => void): () => void {
  _modeListeners.add(cb);
  return () => {
    _modeListeners.delete(cb);
  };
}

async function apiFetch<T>(path: string, init: RequestInit = {}): Promise<T> {
  const token = getStoredToken();
  const headers = new Headers(init.headers || {});
  if (token && !headers.has("Authorization")) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  if (!(init.body instanceof FormData) && !headers.has("Content-Type") && init.body) {
    headers.set("Content-Type", "application/json");
  }
  const resp = await fetch(withBase(path), { ...init, headers });
  if (!resp.ok) {
    let detail = `Erro ${resp.status}`;
    try {
      const data = await resp.json();
      detail = data.detail || detail;
    } catch {
      // ignore
    }
    throw new Error(detail);
  }
  return absolutizeDeep((await resp.json()) as T);
}

export const api = {
  async getMe(): Promise<User> {
    if ((await getBackendMode()) === "cloud-standalone") return cloudApi.getMe();
    return apiFetch<User>("/api/auth/me");
  },
  async listDemoUsers(): Promise<User[]> {
    if ((await getBackendMode()) === "cloud-standalone") return cloudApi.listDemoUsers();
    return apiFetch<User[]>("/api/auth/demo-users");
  },
  async quickSwitchUser(username: string): Promise<{ token: string; user: User }> {
    if ((await getBackendMode()) === "cloud-standalone") return cloudApi.quickSwitchUser(username);
    return apiFetch<{ token: string; user: User }>(`/api/auth/quick-switch/${encodeURIComponent(username)}`, {
      method: "POST",
    });
  },
  async login(username: string, password: string): Promise<{ token: string; user: User }> {
    if ((await getBackendMode()) === "cloud-standalone") return cloudApi.login(username);
    return apiFetch<{ token: string; user: User }>("/api/auth/login", {
      method: "POST",
      body: JSON.stringify({ username, password }),
    });
  },
  async register(payload: { username: string; display_name: string; password: string; bio: string; avatar_color: string }): Promise<{ token: string; user: User }> {
    if ((await getBackendMode()) === "cloud-standalone") return cloudApi.register(payload);
    return apiFetch<{ token: string; user: User }>("/api/auth/register", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },
  async updateProfile(payload: { display_name?: string; bio?: string; avatar_color?: string }): Promise<User> {
    if ((await getBackendMode()) === "cloud-standalone") return cloudApi.updateProfile(payload);
    return apiFetch<User>("/api/users/me", {
      method: "PUT",
      body: JSON.stringify(payload),
    });
  },
  async getUserProfile(username: string): Promise<UserProfileResponse> {
    if ((await getBackendMode()) === "cloud-standalone") return cloudApi.getUserProfile(username);
    return apiFetch<UserProfileResponse>(`/api/users/${encodeURIComponent(username)}`);
  },
  async toggleFollow(userId: number): Promise<{ following: boolean; followers_count: number }> {
    if ((await getBackendMode()) === "cloud-standalone") return cloudApi.toggleFollow(userId);
    return apiFetch<{ following: boolean; followers_count: number }>(`/api/users/${userId}/follow`, {
      method: "POST",
    });
  },

  async getFeaturedCatalog(): Promise<Song[]> {
    if ((await getBackendMode()) === "cloud-standalone") {
      return (await cloudApi.browseCatalog({ limit: 60 })).items;
    }
    return apiFetch<Song[]>("/api/catalog/featured");
  },
  async browseCatalog(params: { q?: string; status?: string; genre?: string; offset?: number; limit?: number }): Promise<BrowseResponse> {
    if ((await getBackendMode()) === "cloud-standalone") return cloudApi.browseCatalog(params);
    const sp = new URLSearchParams();
    if (params.q) sp.set("q", params.q);
    if (params.status) sp.set("status", params.status);
    if (params.genre) sp.set("genre", params.genre);
    if (params.offset !== undefined) sp.set("offset", String(params.offset));
    if (params.limit !== undefined) sp.set("limit", String(params.limit));
    return apiFetch<BrowseResponse>(`/api/catalog/browse?${sp.toString()}`);
  },
  async getGenres(): Promise<GenreStat[]> {
    if ((await getBackendMode()) === "cloud-standalone") return cloudApi.getGenres();
    return apiFetch<GenreStat[]>("/api/catalog/genres");
  },
  async getFactoryStatus(): Promise<FactoryStatus> {
    if ((await getBackendMode()) === "cloud-standalone") return cloudApi.getFactoryStatus();
    return apiFetch<FactoryStatus>("/api/factory/status");
  },
  async toggleFactory(enabled: boolean): Promise<FactoryStatus> {
    if ((await getBackendMode()) === "cloud-standalone") return cloudApi.getFactoryStatus();
    return apiFetch<FactoryStatus>("/api/factory/toggle", {
      method: "POST",
      body: JSON.stringify({ enabled }),
    });
  },
  async searchCatalog(q: string): Promise<Song[]> {
    if ((await getBackendMode()) === "cloud-standalone") return cloudApi.searchCatalog(q);
    return apiFetch<Song[]>(`/api/catalog/search?q=${encodeURIComponent(q)}`);
  },
  async getSong(id: number): Promise<Song> {
    if ((await getBackendMode()) === "cloud-standalone") return cloudApi.getSong(id);
    const s = await apiFetch<Song>(`/api/songs/${id}`);
    // Hydrate from localStorage if lyrics/metadata already saved locally
    const cached = getNeuralSongCache(s.title, s.artist);
    if (cached && !s.synced_lyrics && cached.synced_lyrics) {
      s.synced_lyrics = cached.synced_lyrics;
    }
    return s;
  },
  async getSongFeatures(id: number, songMeta?: { title: string; artist: string; synced_lyrics?: string; plain_lyrics?: string; prep_mode?: string }): Promise<SongFeatures> {
    if ((await getBackendMode()) === "cloud-standalone") return cloudApi.getSongFeatures(id);
    if (songMeta) {
      const cached = getNeuralSongCache(songMeta.title, songMeta.artist);
      if (cached && cached.ui_frames.length > 0) {
        return { duration_sec: cached.duration_sec, ui_frames: cached.ui_frames };
      }
    }
    const feats = await apiFetch<SongFeatures>(`/api/songs/${id}/features`);
    if (songMeta && feats.ui_frames.length > 0) {
      saveNeuralSongCache(songMeta.title, songMeta.artist, {
        duration_sec: feats.duration_sec,
        synced_lyrics: songMeta.synced_lyrics || "",
        plain_lyrics: songMeta.plain_lyrics || "",
        prep_mode: songMeta.prep_mode || "mdx_ai",
        ui_frames: feats.ui_frames,
      });
    }
    return feats;
  },
  async prepareSong(song: Partial<Song> & { song_id?: number | null; youtube_url?: string }, mode: "auto" | "mdx" = "auto"): Promise<Song> {
    if ((await getBackendMode()) === "cloud-standalone") return cloudApi.prepareSong(song);
    return apiFetch<Song>("/api/songs/prepare", {
      method: "POST",
      body: JSON.stringify({
        song_id: song.id ?? song.song_id ?? null,
        lrclib_id: song.lrclib_id ?? null,
        title: song.title,
        artist: song.artist,
        album: song.album,
        duration_sec: song.duration_sec,
        cover_url: song.cover_url,
        synced_lyrics: song.synced_lyrics,
        plain_lyrics: song.plain_lyrics,
        youtube_url: song.youtube_url,
        mode,
      }),
    });
  },
  async uploadSong(form: FormData): Promise<Song> {
    if ((await getBackendMode()) === "cloud-standalone") return cloudApi.uploadSong(form);
    return apiFetch<Song>("/api/songs/upload", { method: "POST", body: form });
  },

  async evaluatePerformance(form: FormData): Promise<Performance> {
    if ((await getBackendMode()) === "cloud-standalone") return cloudApi.evaluatePerformance(form);
    return apiFetch<Performance>("/api/performances/evaluate", { method: "POST", body: form });
  },
  async setPerformanceVisibility(perfId: number, isPublic: boolean): Promise<{ id: number; is_public: boolean }> {
    if ((await getBackendMode()) === "cloud-standalone") return { id: perfId, is_public: isPublic };
    return apiFetch<{ id: number; is_public: boolean }>(
      `/api/performances/${perfId}/visibility?is_public=${isPublic}`,
      { method: "PATCH" }
    );
  },
  async getFeed(mode: "all" | "following" = "all"): Promise<Performance[]> {
    if ((await getBackendMode()) === "cloud-standalone") return cloudApi.getFeed(mode);
    return apiFetch<Performance[]>(`/api/performances/feed?filter_mode=${mode}`);
  },
  async getLeaderboard(category: string = "overall"): Promise<LeaderboardEntry[]> {
    if ((await getBackendMode()) === "cloud-standalone") return cloudApi.getLeaderboard();
    return apiFetch<LeaderboardEntry[]>(`/api/performances/leaderboard?category=${category}`);
  },
  async toggleLike(perfId: number): Promise<{ liked: boolean; likes_count: number }> {
    if ((await getBackendMode()) === "cloud-standalone") return cloudApi.toggleLike(perfId);
    return apiFetch<{ liked: boolean; likes_count: number }>(`/api/performances/${perfId}/like`, {
      method: "POST",
    });
  },
  async addComment(perfId: number, content: string): Promise<PerformanceComment> {
    if ((await getBackendMode()) === "cloud-standalone") return cloudApi.addComment(perfId, content);
    return apiFetch<PerformanceComment>(`/api/performances/${perfId}/comments`, {
      method: "POST",
      body: JSON.stringify({ content }),
    });
  },

  async getCoachSummary(): Promise<CoachSummary> {
    if ((await getBackendMode()) === "cloud-standalone") return cloudApi.getCoachSummary();
    return apiFetch<CoachSummary>("/api/coach/summary");
  },
  async submitMLFeedback(payload: {
    performance_id: number;
    target_pitch: number;
    target_rhythm: number;
    target_energy: number;
    target_lyrics: number;
    notes?: string;
  }): Promise<{ model: MLModelStatus; re_evaluated_scores: Record<string, number> }> {
    if ((await getBackendMode()) === "cloud-standalone") return cloudApi.submitMLFeedback(payload);
    return apiFetch<{ model: MLModelStatus; re_evaluated_scores: Record<string, number> }>("/api/ml/feedback", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },
  async retrainML(): Promise<{ model: MLModelStatus }> {
    if ((await getBackendMode()) === "cloud-standalone") return { model: (await cloudApi.getCoachSummary()).ml_model };
    return apiFetch<{ model: MLModelStatus }>("/api/ml/retrain", { method: "POST" });
  },

  async getConversations(): Promise<ConversationPreview[]> {
    if ((await getBackendMode()) === "cloud-standalone") return cloudApi.getConversations();
    return apiFetch<ConversationPreview[]>("/api/messages/conversations");
  },
  async getMessages(otherUserId: number): Promise<DirectMessage[]> {
    if ((await getBackendMode()) === "cloud-standalone") return cloudApi.getMessages(otherUserId);
    return apiFetch<DirectMessage[]>(`/api/messages/${otherUserId}`);
  },
  async sendMessage(otherUserId: number, content: string, performanceId?: number | null): Promise<DirectMessage> {
    if ((await getBackendMode()) === "cloud-standalone") return cloudApi.sendMessage(otherUserId, content, performanceId);
    return apiFetch<DirectMessage>(`/api/messages/${otherUserId}`, {
      method: "POST",
      body: JSON.stringify({ content, performance_id: performanceId ?? null }),
    });
  },
};

export function buildWsUrl(path: string): string {
  const base = getBackendBase();
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  if (base) {
    const host = base.replace(/^https?:\/\//i, "").replace(/\/.*$/, "");
    return `${proto}//${host}${path}`;
  }
  return `${proto}//${window.location.host}${path}`;
}
