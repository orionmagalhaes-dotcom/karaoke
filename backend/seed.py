"""Seed initial studio calibration track, 24 karaoke classics, community profiles, performances, and DMs."""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from backend.audio_separator import encode_audio_ffmpeg, extract_reference_features
from backend.auth import hash_password
from backend.catalog import fetch_song_metadata_single
from backend.config import RECORDINGS_DIR, SONGS_DIR
from backend.database import db_session, utc_now_iso
from backend.ml_model import ensure_model_loaded
from backend.textnorm import make_song_norm_key

logger = logging.getLogger("vozativa.seed")

FEATURED_SONGS = [
    ("Evidências", "Chitãozinho & Xororó"),
    ("Tempo Perdido", "Legião Urbana"),
    ("Anna Júlia", "Los Hermanos"),
    ("Cheia de Manias", "Raça Negra"),
    ("Trem-Bala", "Ana Vilela"),
    ("Dormi na Praça", "Bruno & Marrone"),
    ("Anunciação", "Alceu Valença"),
    ("País Tropical", "Jorge Ben Jor"),
    ("Meu Erro", "Os Paralamas do Sucesso"),
    ("Fico Assim Sem Você", "Claudinho & Buchecha"),
    ("Pintura Íntima", "Kid Abelha"),
    ("Garota de Ipanema", "Tom Jobim"),
    ("Bohemian Rhapsody", "Queen"),
    ("Shallow", "Lady Gaga"),
    ("Billie Jean", "Michael Jackson"),
    ("Someone Like You", "Adele"),
    ("Imagine", "John Lennon"),
    ("Don't Stop Believin'", "Journey"),
    ("I Want It That Way", "Backstreet Boys"),
    ("Rolling in the Deep", "Adele"),
    ("Wonderwall", "Oasis"),
    ("Fly Me to the Moon", "Frank Sinatra"),
    ("Viva La Vida", "Coldplay"),
    ("Perfect", "Ed Sheeran"),
]

STUDIO_SYNCED_LYRICS = """[00:01.00] Cante comigo essa melodia no tom
[00:06.50] Solte a sua voz com alegria e emoção
[00:12.00] Sinta o ritmo bater no coração
[00:17.50] Brilhe no palco com total afinação"""

STUDIO_PLAIN_LYRICS = "\n".join(
    line.split("] ", 1)[1] for line in STUDIO_SYNCED_LYRICS.splitlines()
)


def _synth_studio_calibration_track(song_id: int) -> dict[str, str]:
    """Synthesize a pleasant 24-second studio calibration track with separate instrumental & vocal guide."""
    sr = 44100
    dur = 24.0
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float32) / sr

    inst_mono = np.zeros(n, dtype=np.float32)
    voc_mono = np.zeros(n, dtype=np.float32)

    # Chord progression: Cmaj -> Gmaj -> Am -> Fmaj (6s per phrase, 1.5s per chord change)
    chords = [
        (261.63, 329.63, 392.00),
        (196.00, 246.94, 293.66),
        (220.00, 261.63, 329.63),
        (174.61, 220.00, 261.63),
    ]
    for bar in range(16):
        s_t = bar * 1.5
        e_t = s_t + 1.5
        s_i = int(s_t * sr)
        e_i = min(n, int(e_t * sr))
        local_t = t[s_i:e_i] - s_t
        env = np.exp(-1.5 * local_t) * np.minimum(1.0, local_t / 0.03)
        freqs = chords[bar % 4]
        pad = sum(np.sin(2 * np.pi * f * local_t) * 0.12 for f in freqs)
        bass = np.sin(2 * np.pi * (freqs[0] * 0.5) * local_t) * 0.16
        # Soft kick/hihat pulse every 0.5s
        inst_mono[s_i:e_i] += (pad + bass) * env

    for beat in range(48):
        b_i = int(beat * 0.5 * sr)
        kick_len = min(int(0.12 * sr), n - b_i)
        if kick_len > 10:
            kt = np.arange(kick_len, dtype=np.float32) / sr
            freq_k = 110.0 * np.exp(-22.0 * kt) + 45.0
            inst_mono[b_i : b_i + kick_len] += 0.22 * np.sin(2 * np.pi * freq_k * kt) * np.exp(-18.0 * kt)

    # Vocal melody notes aligned with the 4 lyric phrases
    melody = [
        # Phrase 1 (1.0 - 5.5)
        (1.0, 0.85, 261.63), (1.95, 0.85, 293.66), (2.90, 0.85, 329.63), (3.85, 1.45, 392.00),
        # Phrase 2 (6.5 - 11.0)
        (6.5, 0.85, 392.00), (7.45, 0.85, 440.00), (8.40, 0.85, 392.00), (9.35, 1.45, 329.63),
        # Phrase 3 (12.0 - 16.5)
        (12.0, 0.85, 329.63), (12.95, 0.85, 349.23), (13.90, 0.85, 392.00), (14.85, 1.45, 440.00),
        # Phrase 4 (17.5 - 22.0)
        (17.5, 0.85, 392.00), (18.45, 0.85, 349.23), (19.40, 0.85, 329.63), (20.35, 1.65, 261.63),
    ]
    for start_n, dur_n, f0 in melody:
        s_i = int(start_n * sr)
        e_i = min(n, int((start_n + dur_n) * sr))
        nt = np.arange(e_i - s_i, dtype=np.float32) / sr
        env = np.minimum(1.0, nt / 0.05) * np.minimum(1.0, (dur_n - nt) / 0.08)
        phase = 2.0 * np.pi * f0 * nt + (0.004 * f0 / 5.2) * (1.0 - np.cos(2.0 * np.pi * 5.2 * nt))
        voice = (
            0.42 * np.sin(phase)
            + 0.22 * np.sin(2.0 * phase)
            + 0.10 * np.sin(3.0 * phase)
        )
        voc_mono[s_i:e_i] += voice * np.maximum(0.0, env)

    inst_stereo = np.stack([inst_mono, inst_mono], axis=0)
    voc_stereo = np.stack([voc_mono, voc_mono], axis=0)
    orig_stereo = inst_stereo + voc_stereo

    song_dir = SONGS_DIR / str(song_id)
    song_dir.mkdir(parents=True, exist_ok=True)
    orig_path = song_dir / "original.mp3"
    inst_path = song_dir / "instrumental.mp3"
    voc_path = song_dir / "vocals.mp3"
    feats_path = song_dir / "ref_features.json"

    encode_audio_ffmpeg(orig_stereo, orig_path, sr, "192k")
    encode_audio_ffmpeg(inst_stereo, inst_path, sr, "192k")
    encode_audio_ffmpeg(voc_stereo, voc_path, sr, "128k")
    extract_reference_features(voc_stereo, feats_path)

    return {
        "original_path": str(orig_path),
        "instrumental_path": str(inst_path),
        "vocals_path": str(voc_path),
        "ref_features_path": str(feats_path),
        "duration_sec": dur,
    }


def seed_initial_data() -> None:
    """Populate initial users, songs, performances, and messages if the database is empty."""
    ensure_model_loaded()

    with db_session() as conn:
        user_count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        if user_count > 0:
            return

    logger.info("Seeding initial VozAtiva Karaokê data...")
    now = utc_now_iso()
    default_pw = hash_password("karaoke")

    users_seed = [
        ("voce_cantor", "Você (Cantor)", "#ec4899", "Explorando o palco do VozAtiva! Pronto para melhorar minha afinação."),
        ("marina_voz", "Marina Silva", "#8b5cf6", "Apaixonada por MPB, pop acústico e duetos de karaokê."),
        ("lucas_sertanejo", "Lucas Mendes", "#06b6d4", "Clássicos sertanejos e modão toda sexta-feira!"),
        ("bia_pop", "Beatriz Costa", "#f59e0b", "Diva do pop internacional e desafios de alcance vocal."),
        ("rafa_rock", "Rafael Rocha", "#10b981", "Rock nacional anos 80/90 e muita empolgação no microfone."),
    ]

    user_ids: dict[str, int] = {}
    with db_session() as conn:
        for uname, dname, color, bio in users_seed:
            cur = conn.execute(
                "INSERT INTO users (username, display_name, password_hash, avatar_color, bio, xp, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (uname, dname, default_pw, color, bio, 320 if uname != "voce_cantor" else 120, now),
            )
            user_ids[uname] = int(cur.lastrowid)

        # Insert Studio Calibration Track immediately ready
        cur_studio = conn.execute(
            "INSERT INTO songs (title, artist, album, duration_sec, cover_url, synced_lyrics, plain_lyrics, "
            "status, progress_pct, status_msg, source_type, prep_mode, play_count, popularity, genre_tag, norm_key, created_at) "
            "VALUES (?, ?, ?, 24.0, '', ?, ?, 'ready', 100, 'Pronta! Faixa de estúdio calibrada.', 'synth', 'synth', 18, 999999, 'Treino IA', ?, ?)",
            (
                "Desafio VozAtiva — Escala Guiada",
                "VozAtiva Studio",
                "Treino & Calibração",
                STUDIO_SYNCED_LYRICS,
                STUDIO_PLAIN_LYRICS,
                make_song_norm_key("Desafio VozAtiva — Escala Guiada", "VozAtiva Studio"),
                now,
            ),
        )
        studio_id = int(cur_studio.lastrowid)

    studio_paths = _synth_studio_calibration_track(studio_id)
    with db_session() as conn:
        conn.execute(
            "UPDATE songs SET original_path = ?, instrumental_path = ?, vocals_path = ?, ref_features_path = ?, duration_sec = ? WHERE id = ?",
            (
                studio_paths["original_path"],
                studio_paths["instrumental_path"],
                studio_paths["vocals_path"],
                studio_paths["ref_features_path"],
                studio_paths["duration_sec"],
                studio_id,
            ),
        )

    # Fetch metadata (lyrics + cover art) for the 24 featured songs in parallel
    def _fetch_one(pair: tuple[str, str]) -> tuple[str, str, dict]:
        t, a = pair
        try:
            return t, a, fetch_song_metadata_single(t, a)
        except Exception:
            return t, a, {"lrclib_id": None, "album": "", "duration_sec": 0, "synced_lyrics": "", "plain_lyrics": "", "cover_url": ""}

    with ThreadPoolExecutor(max_workers=6) as pool:
        fetched = list(pool.map(_fetch_one, FEATURED_SONGS))

    song_ids: list[int] = [studio_id]
    with db_session() as conn:
        for idx, (title, artist, meta) in enumerate(fetched):
            cur = conn.execute(
                "INSERT OR IGNORE INTO songs (lrclib_id, title, artist, album, duration_sec, cover_url, synced_lyrics, plain_lyrics, "
                "status, progress_pct, status_msg, source_type, play_count, popularity, genre_tag, norm_key, lyrics_checked, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'catalog', 0, '', 'youtube', ?, ?, 'Clássicos Karaokê', ?, ?, ?)",
                (
                    meta["lrclib_id"],
                    title,
                    artist,
                    meta["album"],
                    meta["duration_sec"],
                    meta["cover_url"],
                    meta["synced_lyrics"],
                    meta["plain_lyrics"],
                    max(1, 25 - idx),
                    950000 - idx * 1000,
                    make_song_norm_key(title, artist),
                    1 if meta["synced_lyrics"] else 0,
                    now,
                ),
            )
            if cur.lastrowid:
                song_ids.append(int(cur.lastrowid))

        # Seed sample performances so Social Feed, Leaderboards & Profiles are immediately rich
        sample_perfs = [
            ("marina_voz", studio_id, 9.2, 9.4, 9.1, 8.9, 9.3, "Que música gostosa para aquecer a voz!"),
            ("lucas_sertanejo", studio_id, 8.6, 8.3, 8.9, 9.2, 8.1, "Soltei o gogó no refrão!"),
            ("bia_pop", studio_id, 9.5, 9.6, 9.4, 9.5, 9.4, "A IA acertou certinho minha afinação."),
            ("rafa_rock", studio_id, 7.9, 7.4, 8.2, 8.8, 7.5, "Primeira tentativa tentando pegar o ritmo."),
            ("voce_cantor", studio_id, 7.4, 7.1, 7.6, 7.8, 7.2, "Primeira gravação de teste — dá para melhorar bastante!"),
        ]
        perf_ids: list[int] = []
        for uname, sid, ov, p, r, e, l, comment_txt in sample_perfs:
            uid = user_ids[uname]
            tips = [
                "Ótima projeção vocal! Continue mantendo o apoio respiratório.",
                "Pratique no Treinador de Afinação para consolidar notas sustentadas.",
            ]
            cur_p = conn.execute(
                "INSERT INTO performances (user_id, song_id, overall_score, pitch_score, rhythm_score, energy_score, lyrics_score, "
                "start_sec, end_sec, transcript_text, expected_lyrics_text, raw_metrics_json, feature_vector_json, coaching_tips_json, "
                "mix_path, model_version, is_public, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 0, 24, ?, ?, ?, ?, ?, ?, 1, 1, ?)",
                (
                    uid,
                    sid,
                    ov, p, r, e, l,
                    STUDIO_PLAIN_LYRICS,
                    STUDIO_PLAIN_LYRICS,
                    json.dumps({"in_tune_pct": round(p * 9.5, 1), "lag_ms": 12, "word_recall_pct": round(l * 9.6, 1)}),
                    json.dumps([p / 10.0] * 6 + [r / 10.0] * 4 + [e / 10.0] * 5 + [l / 10.0] * 3),
                    json.dumps(tips, ensure_ascii=False),
                    studio_paths["original_path"],
                    now,
                ),
            )
            pid = int(cur_p.lastrowid)
            perf_ids.append(pid)
            conn.execute(
                "INSERT INTO comments (performance_id, user_id, content, created_at) VALUES (?, ?, ?, ?)",
                (pid, user_ids["marina_voz" if uname != "marina_voz" else "bia_pop"], comment_txt, now),
            )

        # Social follows, likes & welcome DMs
        for follower in ("voce_cantor", "marina_voz", "lucas_sertanejo"):
            for target in ("marina_voz", "bia_pop", "lucas_sertanejo", "rafa_rock"):
                if follower != target:
                    conn.execute(
                        "INSERT OR IGNORE INTO follows (follower_id, following_id, created_at) VALUES (?, ?, ?)",
                        (user_ids[follower], user_ids[target], now),
                    )
        for pid in perf_ids[:3]:
            conn.execute(
                "INSERT OR IGNORE INTO likes (performance_id, user_id, created_at) VALUES (?, ?, ?)",
                (pid, user_ids["voce_cantor"], now),
            )

        conn.execute(
            "INSERT INTO messages (sender_id, receiver_id, content, performance_id, is_read, created_at) VALUES (?, ?, ?, ?, 0, ?)",
            (
                user_ids["marina_voz"],
                user_ids["voce_cantor"],
                "Oi! Bem-vindo ao VozAtiva Karaokê 🎤 Ouvi seu teste, bora cantar Evidências juntos?",
                perf_ids[0],
                now,
            ),
        )
        conn.execute(
            "INSERT INTO messages (sender_id, receiver_id, content, performance_id, is_read, created_at) VALUES (?, ?, ?, NULL, 0, ?)",
            (
                user_ids["bia_pop"],
                user_ids["voce_cantor"],
                "Dica: na aba 'IA & Evolução' você pode calibrar o juiz de IA e treinar as notas ao vivo!",
                now,
            ),
        )
    logger.info("Initial seed completed: %d users, %d songs.", len(users_seed), len(song_ids))
