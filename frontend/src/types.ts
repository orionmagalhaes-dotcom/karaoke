export interface User {
  id: number;
  username: string;
  display_name: string;
  avatar_color: string;
  avatar_url?: string;
  bio: string;
  xp: number;
  created_at?: string;
  unread_messages?: number;
}

export interface Song {
  id: number | null;
  lrclib_id?: number | null;
  title: string;
  artist: string;
  album: string;
  duration_sec: number;
  cover_url: string;
  synced_lyrics?: string;
  plain_lyrics?: string;
  status: "catalog" | "processing" | "ready" | "error";
  progress_pct: number;
  status_msg: string;
  source_type: string;
  prep_mode?: string;
  genre_tag?: string;
  popularity?: number;
  has_synced_lyrics: boolean;
  play_count: number;
  instrumental_url?: string | null;
  vocals_url?: string | null;
  has_features?: boolean;
}

export interface BrowseResponse {
  items: Song[];
  total: number;
  ready_total: number;
  grand_total: number;
}

export interface GenreStat {
  genre: string;
  total: number;
  ready: number;
}

export interface FactoryStatus {
  enabled: boolean;
  total_count: number;
  ready_count: number;
  catalog_count: number;
  processing_count: number;
  lyrics_ready_count: number;
  current: { id: number; title: string; artist: string } | null;
  processed_session: number;
  avg_sec_per_song: number;
  songs_per_hour: number;
}

export interface SongFeatures {
  duration_sec: number;
  /** [time, f0_hz, midi, rms_norm] */
  ui_frames: [number, number, number, number][];
}

export interface WordDiffItem {
  word: string;
  matched: boolean;
}

export interface PerformanceComment {
  id: number;
  performance_id: number;
  content: string;
  created_at: string;
  user_id: number;
  username: string;
  display_name: string;
  avatar_color: string;
}

export interface Performance {
  id: number;
  user_id: number;
  username?: string;
  display_name?: string;
  avatar_color?: string;
  avatar_url?: string;
  song_id: number;
  song_title: string;
  song_artist: string;
  cover_url: string;
  overall_score: number;
  pitch_score: number;
  rhythm_score: number;
  energy_score: number;
  lyrics_score: number;
  start_sec?: number;
  end_sec?: number;
  transcript_text: string;
  expected_lyrics_text: string;
  raw_metrics: {
    in_tune_pct?: number;
    exact_tune_pct?: number;
    median_signed_cents?: number;
    lag_ms?: number;
    active_voiced_pct?: number;
    word_recall_pct?: number;
    word_diff?: WordDiffItem[];
  };
  coaching_tips: string[];
  model_version: number;
  xp_gained?: number;
  mix_url?: string | null;
  media_url?: string | null;
  is_public: boolean;
  likes_count?: number;
  liked_by_me?: boolean;
  comments?: PerformanceComment[];
  created_at?: string;
}

export interface MLModelStatus {
  version: number;
  algorithm: string;
  bootstrap_samples: number;
  feedback_samples: number;
  total_samples: number;
  cv_mae: number;
  cv_r2: number;
  top_features: { name: string; label: string; importance: number }[];
  updated_at: string;
}

export interface CoachSummary {
  averages: {
    overall: number;
    pitch: number;
    rhythm: number;
    energy: number;
    lyrics: number;
  };
  weakest_pillar: "pitch" | "rhythm" | "energy" | "lyrics";
  improvement_delta: number;
  history: {
    id: number;
    overall_score: number;
    pitch_score: number;
    rhythm_score: number;
    energy_score: number;
    lyrics_score: number;
    created_at: string;
    song_title: string;
    song_artist: string;
  }[];
  ml_model: MLModelStatus;
}

export interface UserProfileResponse {
  user: User;
  followers_count: number;
  following_count: number;
  is_following: boolean;
  stats: {
    total_performances: number;
    avg_overall: number;
    avg_pitch: number;
    avg_rhythm: number;
    avg_energy: number;
    avg_lyrics: number;
    best_score: number;
  };
  performances: Performance[];
}

export interface LeaderboardEntry {
  id: number;
  username: string;
  display_name: string;
  avatar_color: string;
  avatar_url?: string;
  xp: number;
  total_songs: number;
  avg_overall: number;
  avg_pitch: number;
  avg_rhythm: number;
  avg_energy: number;
  avg_lyrics: number;
  best_score: number;
}

export interface ConversationPreview {
  user: User;
  last_message: string;
  last_message_at: string;
  unread_count: number;
}

export interface DirectMessage {
  id: number;
  sender_id: number;
  receiver_id: number;
  content: string;
  performance_id?: number | null;
  overall_score?: number | null;
  pitch_score?: number | null;
  rhythm_score?: number | null;
  energy_score?: number | null;
  lyrics_score?: number | null;
  song_title?: string | null;
  song_artist?: string | null;
  is_read: number;
  created_at: string;
}
