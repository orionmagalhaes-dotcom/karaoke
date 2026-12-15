"""Universal song catalog (Local + Deezer + LRCLIB + iTunes), instant karaoke & continuous factory worker."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

import requests
from faster_whisper import WhisperModel

from backend.audio_separator import extract_instrumental_karaoke_features, separate_song_audio
from backend.config import CPU_THREADS, SONGS_DIR, STORAGE_DIR, USER_AGENT, WHISPER_DIR
from backend.database import db_session, utc_now_iso
from backend.textnorm import make_song_norm_key, normalize_key
from backend.ws_manager import ws_manager

logger = logging.getLogger("vozativa.catalog")

AUTO_PREP_PATH = STORAGE_DIR / "auto_prep.json"

_WHISPER_LOCK = threading.Lock()
_WHISPER_MODEL: Optional[WhisperModel] = None

_JOBS_LOCK = threading.Lock()
_ACTIVE_JOBS: set[int] = set()
_PENDING_OPTS: dict[int, dict[str, Any]] = {}
_MDX_SEMAPHORE = threading.Semaphore(1)
_PRIORITY_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="fast-prep")

_QUEUE_EVENT = threading.Event()
_WORKER_STARTED = False
_FACTORY_LOCK = threading.Lock()
_FACTORY_STATE: dict[str, Any] = {
    "enabled": True,
    "current": None,
    "processed_session": 0,
    "total_sec_session": 0.0,
    "avg_sec_per_song": 9.0,
}

KARAOKE_POS_KEYS = (
    "karaok",
    "instrumental",
    "playback",
    "backing track",
    "minus one",
    "sem voz",
    "no vocal",
    "off vocal",
    "versao karaoke",
    "versão karaokê",
)
KARAOKE_NEG_KEYS = (
    "reaction",
    "reagindo",
    "tutorial",
    "aula ",
    "como tocar",
    "guitar cover",
    "drum cover",
    "piano tutorial",
    "bass cover",
    "1 hour",
    "1 hora",
    "loop",
    "slowed",
    "sped up",
    "8d audio",
)


def _load_factory_enabled() -> bool:
    if AUTO_PREP_PATH.exists():
        try:
            return bool(json.loads(AUTO_PREP_PATH.read_text(encoding="utf-8")).get("enabled", True))
        except Exception:
            pass
    # Default can be overridden per host (e.g. disable the always-on pre-processing factory
    # on small cloud instances so on-demand MDX separation stays responsive).
    return os.getenv("VOZATIVA_FACTORY_ENABLED", "1").strip().lower() not in ("0", "false", "no", "off")


def _save_factory_enabled(enabled: bool) -> None:
    AUTO_PREP_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUTO_PREP_PATH.write_text(json.dumps({"enabled": bool(enabled)}), encoding="utf-8")


def get_whisper_model() -> WhisperModel:
    """Return a singleton int8 CPU faster-whisper 'base' model cached in local storage."""
    global _WHISPER_MODEL
    with _WHISPER_LOCK:
        if _WHISPER_MODEL is None:
            WHISPER_DIR.mkdir(parents=True, exist_ok=True)
            _WHISPER_MODEL = WhisperModel(
                "base",
                device="cpu",
                compute_type="int8",
                cpu_threads=min(4, CPU_THREADS),
                download_root=str(WHISPER_DIR),
            )
        return _WHISPER_MODEL


def format_lrc_timestamp(seconds: float) -> str:
    """Format seconds into [mm:ss.xx] LRC tag."""
    sec = max(0.0, float(seconds))
    mins = int(sec // 60)
    rem = sec - mins * 60
    return f"[{mins:02d}:{rem:05.2f}]"


def auto_generate_lrc(audio_path: Path, language: Optional[str] = None) -> tuple[str, str]:
    """Generate synced [mm:ss.xx] LRC and plain lyrics from vocal audio using faster-whisper."""
    model = get_whisper_model()
    segments, _ = model.transcribe(
        str(audio_path),
        language=language,
        vad_filter=False,
        beam_size=2,
    )
    lrc_lines: list[str] = []
    plain_lines: list[str] = []
    for seg in segments:
        txt = (seg.text or "").strip()
        if not txt:
            continue
        lrc_lines.append(f"{format_lrc_timestamp(seg.start)} {txt}")
        plain_lines.append(txt)
    return "\n".join(lrc_lines), "\n".join(plain_lines)


def _fetch_lrclib(query: str) -> list[dict[str, Any]]:
    try:
        resp = requests.get(
            "https://lrclib.net/api/search",
            params={"q": query},
            headers={"User-Agent": USER_AGENT},
            timeout=8,
        )
        resp.raise_for_status()
        data = resp.json()
        return data if isinstance(data, list) else []
    except Exception as exc:
        logger.warning("LRCLIB search error for %r: %s", query, exc)
        return []


def _fetch_itunes(query: str) -> list[dict[str, Any]]:
    try:
        resp = requests.get(
            "https://itunes.apple.com/search",
            params={"term": query, "entity": "song", "limit": 20, "country": "BR"},
            headers={"User-Agent": USER_AGENT},
            timeout=8,
        )
        resp.raise_for_status()
        data = resp.json()
        return data.get("results", []) if isinstance(data, dict) else []
    except Exception as exc:
        logger.warning("iTunes search error for %r: %s", query, exc)
        return []


def _fetch_deezer_search(query: str) -> list[dict[str, Any]]:
    try:
        resp = requests.get(
            "https://api.deezer.com/search",
            params={"q": query, "limit": 25},
            headers={"User-Agent": USER_AGENT},
            timeout=8,
        )
        resp.raise_for_status()
        return resp.json().get("data", []) if isinstance(resp.json(), dict) else []
    except Exception as exc:
        logger.warning("Deezer search error for %r: %s", query, exc)
        return []


def _best_itunes_art(title: str, artist: str, itunes_items: list[dict[str, Any]]) -> str:
    t_key = normalize_key(title)
    a_key = normalize_key(artist)
    for item in itunes_items:
        it_t = normalize_key(item.get("trackName", ""))
        it_a = normalize_key(item.get("artistName", ""))
        if (t_key and (t_key in it_t or it_t in t_key)) and (
            not a_key or a_key in it_a or it_a in a_key or a_key.split(" ")[0] in it_a
        ):
            art = item.get("artworkUrl100", "")
            if art:
                return art.replace("100x100bb", "600x600bb")
    if itunes_items:
        t_tokens = {w for w in t_key.split() if len(w) >= 3}
        for item in itunes_items:
            it_t = normalize_key(item.get("trackName", ""))
            if t_tokens and any(tok in it_t for tok in t_tokens):
                art = item.get("artworkUrl100", "")
                if art:
                    return art.replace("100x100bb", "600x600bb")
    return ""


def fetch_song_metadata_single(title: str, artist: str) -> dict[str, Any]:
    """Fetch synced lyrics (LRCLIB) and artwork (iTunes) for a single title + artist."""
    query = f"{title} {artist}".strip()
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_lrc = pool.submit(_fetch_lrclib, query)
        f_it = pool.submit(_fetch_itunes, query)
        lrc_list = f_lrc.result()
        it_list = f_it.result()

    best_lrc: Optional[dict[str, Any]] = None
    t_key = normalize_key(title)
    a_key = normalize_key(artist)

    for item in lrc_list:
        it_t = normalize_key(item.get("trackName", ""))
        it_a = normalize_key(item.get("artistName", ""))
        if t_key and (t_key in it_t or it_t in t_key):
            if not a_key or a_key.split(" ")[0] in it_a or it_a.split(" ")[0] in a_key:
                if item.get("syncedLyrics"):
                    best_lrc = item
                    break
                if best_lrc is None:
                    best_lrc = item
    if best_lrc is None and lrc_list:
        for item in lrc_list:
            if item.get("syncedLyrics"):
                best_lrc = item
                break
        if best_lrc is None:
            best_lrc = lrc_list[0]

    cover = _best_itunes_art(title, artist, it_list)
    if not cover and it_list:
        cover = (it_list[0].get("artworkUrl100") or "").replace("100x100bb", "600x600bb")

    return {
        "lrclib_id": best_lrc.get("id") if best_lrc else None,
        "album": (best_lrc.get("albumName") if best_lrc else "") or "",
        "duration_sec": float(best_lrc.get("duration") or 0) if best_lrc else 0.0,
        "synced_lyrics": (best_lrc.get("syncedLyrics") or "") if best_lrc else "",
        "plain_lyrics": (best_lrc.get("plainLyrics") or "") if best_lrc else "",
        "cover_url": cover,
    }


def serialize_song_row(row: Any, include_lyrics: bool = True) -> dict[str, Any]:
    """Convert a SQLite song row to a clean API dict."""
    d = dict(row)
    song_id = d["id"]
    has_inst = bool(d.get("instrumental_path")) and Path(d["instrumental_path"]).exists()
    has_voc = bool(d.get("vocals_path")) and Path(d["vocals_path"]).exists()
    has_feats = bool(d.get("ref_features_path")) and Path(d["ref_features_path"]).exists()
    out = {
        "id": song_id,
        "lrclib_id": d.get("lrclib_id"),
        "title": d["title"],
        "artist": d["artist"],
        "album": d.get("album") or "",
        "duration_sec": float(d.get("duration_sec") or 0),
        "cover_url": d.get("cover_url") or "",
        "status": d.get("status") or "catalog",
        "progress_pct": int(d.get("progress_pct") or 0),
        "status_msg": d.get("status_msg") or "",
        "source_type": d.get("source_type") or "youtube",
        "prep_mode": d.get("prep_mode") or "",
        "genre_tag": d.get("genre_tag") or "",
        "popularity": int(d.get("popularity") or 0),
        "preview_url": d.get("preview_url") or "",
        "has_synced_lyrics": bool((d.get("synced_lyrics") or "").strip()),
        "play_count": int(d.get("play_count") or 0),
        "instrumental_url": f"/media/songs/{song_id}/instrumental" if has_inst else None,
        "vocals_url": f"/media/songs/{song_id}/vocals" if has_voc else None,
        "has_features": has_feats,
    }
    if include_lyrics:
        out["synced_lyrics"] = d.get("synced_lyrics") or ""
        out["plain_lyrics"] = d.get("plain_lyrics") or ""
    return out


BRAZILIAN_GENRES = (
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
)


def browse_catalog(
    q: str = "",
    status: str = "all",
    genre: str = "",
    offset: int = 0,
    limit: int = 60,
) -> dict[str, Any]:
    """Paginated SQLite catalog browsing with status, genre, and query filters."""
    where_parts: list[str] = []
    params: list[Any] = []

    q_clean = (q or "").strip().lower()
    if q_clean:
        where_parts.append("(lower(title) LIKE ? OR lower(artist) LIKE ?)")
        params.extend([f"%{q_clean}%", f"%{q_clean}%"])

    if status == "ready":
        where_parts.append("status = 'ready'")
    elif status == "processing":
        where_parts.append("status = 'processing'")
    elif status == "synced":
        where_parts.append("synced_lyrics != ''")

    if genre and genre != "all":
        if genre == "Top Brasil":
            placeholders = ",".join("?" for _ in BRAZILIAN_GENRES)
            where_parts.append(f"genre_tag IN ({placeholders})")
            params.extend(BRAZILIAN_GENRES)
        else:
            where_parts.append("genre_tag = ?")
            params.append(genre)

    where_sql = ("WHERE " + " AND ".join(where_parts)) if where_parts else ""
    order_sql = (
        "ORDER BY CASE status WHEN 'ready' THEN 0 WHEN 'processing' THEN 1 ELSE 2 END, "
        "popularity DESC, play_count DESC, id ASC"
    )

    with db_session() as conn:
        total = int(conn.execute(f"SELECT COUNT(*) FROM songs {where_sql}", params).fetchone()[0])
        rows = conn.execute(
            f"SELECT * FROM songs {where_sql} {order_sql} LIMIT ? OFFSET ?",
            [*params, max(1, min(200, int(limit))), max(0, int(offset))],
        ).fetchall()
        ready_total = int(conn.execute("SELECT COUNT(*) FROM songs WHERE status = 'ready'").fetchone()[0])
        grand_total = int(conn.execute("SELECT COUNT(*) FROM songs").fetchone()[0])

    return {
        "items": [serialize_song_row(r, include_lyrics=False) for r in rows],
        "total": total,
        "ready_total": ready_total,
        "grand_total": grand_total,
    }


def get_catalog_genres() -> list[dict[str, Any]]:
    """Return genre tags with total and ready counts, including virtual Top Brasil aggregate."""
    with db_session() as conn:
        rows = conn.execute(
            "SELECT genre_tag AS genre, COUNT(*) AS total, "
            "SUM(CASE WHEN status = 'ready' THEN 1 ELSE 0 END) AS ready "
            "FROM songs WHERE genre_tag != '' AND genre_tag != 'Treino IA' "
            "GROUP BY genre_tag ORDER BY total DESC"
        ).fetchall()
    real_genres = [{"genre": r["genre"], "total": int(r["total"]), "ready": int(r["ready"])} for r in rows]
    br_set = set(BRAZILIAN_GENRES)
    br_total = sum(g["total"] for g in real_genres if g["genre"] in br_set)
    br_ready = sum(g["ready"] for g in real_genres if g["genre"] in br_set)
    if br_total > 0:
        return [{"genre": "Top Brasil", "total": br_total, "ready": br_ready}, *real_genres]
    return real_genres


def search_universal_catalog(query: str) -> list[dict[str, Any]]:
    """Search Local SQLite + Deezer + LRCLIB + iTunes and return unified song entries."""
    q = (query or "").strip()
    if not q:
        return browse_catalog(limit=60)["items"]

    with db_session() as conn:
        local_rows = conn.execute(
            "SELECT * FROM songs WHERE lower(title) LIKE ? OR lower(artist) LIKE ? "
            "ORDER BY CASE status WHEN 'ready' THEN 0 WHEN 'processing' THEN 1 ELSE 2 END, popularity DESC, play_count DESC LIMIT 60",
            (f"%{q.lower()}%", f"%{q.lower()}%"),
        ).fetchall()

    results: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for r in local_rows:
        item = serialize_song_row(r, include_lyrics=False)
        nk = make_song_norm_key(item["title"], item["artist"])
        seen_keys.add(nk)
        results.append(item)

    with ThreadPoolExecutor(max_workers=3) as pool:
        f_dz = pool.submit(_fetch_deezer_search, q)
        f_lrc = pool.submit(_fetch_lrclib, q)
        f_it = pool.submit(_fetch_itunes, q)
        dz_items = f_dz.result()
        lrc_items = f_lrc.result()
        it_items = f_it.result()

    # Merge Deezer results
    for t in dz_items:
        if len(results) >= 75:
            break
        title = (t.get("title") or "").strip()
        artist = (t.get("artist", {}).get("name") or "").strip()
        if not title or not artist:
            continue
        nk = make_song_norm_key(title, artist)
        if nk in seen_keys:
            continue
        seen_keys.add(nk)
        results.append(
            {
                "id": None,
                "lrclib_id": None,
                "title": title,
                "artist": artist,
                "album": t.get("album", {}).get("title") or "",
                "duration_sec": float(t.get("duration") or 0),
                "cover_url": t.get("album", {}).get("cover_big") or "",
                "synced_lyrics": "",
                "plain_lyrics": "",
                "status": "catalog",
                "progress_pct": 0,
                "status_msg": "",
                "source_type": "youtube",
                "prep_mode": "",
                "genre_tag": "",
                "popularity": int(t.get("rank") or 0),
                "has_synced_lyrics": False,
                "play_count": 0,
                "instrumental_url": None,
                "vocals_url": None,
                "has_features": False,
            }
        )

    # Merge LRCLIB results
    lrc_sorted = sorted(lrc_items, key=lambda x: (0 if x.get("syncedLyrics") else 1))
    for item in lrc_sorted:
        if len(results) >= 90:
            break
        title = (item.get("trackName") or "").strip()
        artist = (item.get("artistName") or "").strip()
        if not title or not artist:
            continue
        nk = make_song_norm_key(title, artist)
        if nk in seen_keys:
            continue
        seen_keys.add(nk)
        cover = _best_itunes_art(title, artist, it_items)
        results.append(
            {
                "id": None,
                "lrclib_id": item.get("id"),
                "title": title,
                "artist": artist,
                "album": item.get("albumName") or "",
                "duration_sec": float(item.get("duration") or 0),
                "cover_url": cover,
                "synced_lyrics": item.get("syncedLyrics") or "",
                "plain_lyrics": item.get("plainLyrics") or "",
                "status": "catalog",
                "progress_pct": 0,
                "status_msg": "",
                "source_type": "youtube",
                "prep_mode": "",
                "genre_tag": "",
                "popularity": 0,
                "has_synced_lyrics": bool((item.get("syncedLyrics") or "").strip()),
                "play_count": 0,
                "instrumental_url": None,
                "vocals_url": None,
                "has_features": False,
            }
        )

    # Merge iTunes fallback
    for it in it_items:
        if len(results) >= 100:
            break
        title = (it.get("trackName") or "").strip()
        artist = (it.get("artistName") or "").strip()
        if not title or not artist:
            continue
        nk = make_song_norm_key(title, artist)
        if nk in seen_keys:
            continue
        seen_keys.add(nk)
        results.append(
            {
                "id": None,
                "lrclib_id": None,
                "title": title,
                "artist": artist,
                "album": it.get("collectionName") or "",
                "duration_sec": round(float(it.get("trackTimeMillis") or 0) / 1000.0, 1),
                "cover_url": (it.get("artworkUrl100") or "").replace("100x100bb", "600x600bb"),
                "synced_lyrics": "",
                "plain_lyrics": "",
                "status": "catalog",
                "progress_pct": 0,
                "status_msg": "",
                "source_type": "youtube",
                "prep_mode": "",
                "genre_tag": "",
                "popularity": 0,
                "has_synced_lyrics": False,
                "play_count": 0,
                "instrumental_url": None,
                "vocals_url": None,
                "has_features": False,
            }
        )

    return results


def _update_song_progress(song_id: int, pct: int, msg: str, status: str = "processing") -> None:
    with db_session() as conn:
        conn.execute(
            "UPDATE songs SET status = ?, progress_pct = ?, status_msg = ? WHERE id = ?",
            (status, int(pct), msg, song_id),
        )
    ws_manager.broadcast_job_sync(
        {
            "type": "song_progress",
            "song_id": song_id,
            "status": status,
            "progress_pct": int(pct),
            "status_msg": msg,
        }
    )


def _try_download_karaoke_yt(
    title: str,
    artist: str,
    expected_duration: float,
    output_mp3: Path,
) -> Optional[tuple[str, float]]:
    """
    Search YouTube for a verified studio karaoke / instrumental track and download it in ~6-10s.
    Returns (youtube_id, duration_sec) or None if no reliable karaoke track was found.
    """
    search_q = f"ytsearch6:{artist} - {title} karaoke instrumental"
    try:
        proc = subprocess.run(
            ["yt-dlp", search_q, "--dump-json", "--flat-playlist", "--no-warnings"],
            capture_output=True,
            text=True,
            timeout=25,
        )
    except Exception as exc:
        logger.warning("yt-dlp karaoke search failed for %s: %s", title, exc)
        return None

    title_norm = normalize_key(title)
    title_words = [w for w in title_norm.split() if len(w) >= 3]
    best_cand: Optional[tuple[int, str, float]] = None

    for line in (proc.stdout or "").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            info = json.loads(line)
        except Exception:
            continue
        vid_id = info.get("id") or ""
        vid_title = (info.get("title") or "").lower()
        dur = float(info.get("duration") or 0)
        if not vid_id or dur < 45 or dur > 660:
            continue
        if expected_duration and expected_duration > 40 and abs(dur - expected_duration) > 70:
            continue
        if not any(k in vid_title for k in KARAOKE_POS_KEYS):
            continue
        if any(neg in vid_title and neg not in title_norm for neg in KARAOKE_NEG_KEYS):
            continue

        vid_norm = normalize_key(vid_title)
        score = 10
        if title_words:
            hits = sum(1 for w in title_words if w in vid_norm)
            if hits == 0:
                continue
            score += hits * 5
        if "karaok" in vid_title:
            score += 8
        if "instrumental" in vid_title or "playback" in vid_title:
            score += 4
        if expected_duration and expected_duration > 40:
            score -= int(abs(dur - expected_duration) / 10)

        if best_cand is None or score > best_cand[0]:
            best_cand = (score, vid_id, dur)

    if best_cand is None:
        return None

    _, vid_id, dur = best_cand
    output_mp3.parent.mkdir(parents=True, exist_ok=True)
    raw_template = str(output_mp3.parent / "raw_karaoke.%(ext)s")
    dl = subprocess.run(
        [
            "yt-dlp",
            f"https://www.youtube.com/watch?v={vid_id}",
            "--no-playlist",
            "--no-warnings",
            "-f",
            "bestaudio/best",
            "-o",
            raw_template,
        ],
        capture_output=True,
        text=True,
        timeout=90,
    )
    if dl.returncode != 0:
        return None

    downloaded_files = [
        p for p in output_mp3.parent.glob("raw_karaoke.*") if not p.name.endswith(".part")
    ]
    if not downloaded_files:
        return None

    raw_file = downloaded_files[0]
    try:
        subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(raw_file),
                "-vn", "-ar", "44100", "-ac", "2",
                "-c:a", "libmp3lame", "-b:a", "192k",
                str(output_mp3),
            ],
            check=True,
            capture_output=True,
        )
    finally:
        raw_file.unlink(missing_ok=True)

    if not output_mp3.exists() or output_mp3.stat().st_size < 60_000:
        return None
    return vid_id, dur


def _download_audio_ytdlp(
    title: str,
    artist: str,
    expected_duration: float,
    output_mp3: Path,
    youtube_url: Optional[str] = None,
) -> tuple[str, float]:
    """Download best original audio via yt-dlp and convert to original.mp3 via ffmpeg."""
    output_mp3.parent.mkdir(parents=True, exist_ok=True)
    raw_template = str(output_mp3.parent / "raw_download.%(ext)s")

    if youtube_url and youtube_url.strip():
        target = youtube_url.strip()
        cmd = [
            "yt-dlp",
            target,
            "--no-playlist",
            "--no-warnings",
            "-f",
            "bestaudio/best",
            "--print",
            "after_move:id=%(id)s|dur=%(duration)s",
            "-o",
            raw_template,
        ]
    else:
        search_q = f"ytsearch5:{artist} - {title} audio"
        cmd = [
            "yt-dlp",
            search_q,
            "--no-playlist",
            "--no-warnings",
            "--max-downloads",
            "1",
            "-f",
            "bestaudio/best",
            "--print",
            "after_move:id=%(id)s|dur=%(duration)s",
            "-o",
            raw_template,
        ]
        if expected_duration and expected_duration > 30:
            min_d = max(30, int(expected_duration - 65))
            max_d = int(expected_duration + 75)
            cmd.extend(["--match-filter", f"duration >= {min_d} & duration <= {max_d}"])

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if proc.returncode not in (0, 101):
        if "--match-filter" in cmd:
            fallback_cmd = [
                "yt-dlp",
                f"ytsearch1:{artist} - {title}",
                "--no-playlist",
                "--no-warnings",
                "-f",
                "bestaudio/best",
                "--print",
                "after_move:id=%(id)s|dur=%(duration)s",
                "-o",
                raw_template,
            ]
            proc = subprocess.run(fallback_cmd, capture_output=True, text=True, timeout=180)
            if proc.returncode not in (0, 101):
                raise RuntimeError(f"yt-dlp falhou: {(proc.stderr or proc.stdout)[-400:]}")
        else:
            raise RuntimeError(f"yt-dlp falhou: {(proc.stderr or proc.stdout)[-400:]}")

    downloaded_files = [
        p for p in output_mp3.parent.glob("raw_download.*") if not p.name.endswith(".part")
    ]
    if not downloaded_files:
        raise RuntimeError("Arquivo de áudio não foi encontrado após download do yt-dlp.")

    raw_file = downloaded_files[0]
    yt_id = ""
    dur = float(expected_duration or 0)
    for line in (proc.stdout or "").splitlines():
        if line.startswith("id="):
            parts = dict(seg.split("=", 1) for seg in line.split("|") if "=" in seg)
            yt_id = parts.get("id", "")
            try:
                dur = float(parts.get("dur") or dur)
            except ValueError:
                pass

    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(raw_file),
            "-vn", "-ar", "44100", "-ac", "2",
            "-c:a", "libmp3lame", "-b:a", "192k",
            str(output_mp3),
        ],
        check=True,
        capture_output=True,
    )
    raw_file.unlink(missing_ok=True)
    return yt_id, dur


def _run_prepare_pipeline(
    song_id: int,
    youtube_url: Optional[str] = None,
    mode: str = "auto",
) -> None:
    t0 = time.monotonic()
    with _JOBS_LOCK:
        if song_id in _ACTIVE_JOBS:
            return
        _ACTIVE_JOBS.add(song_id)

    try:
        with db_session() as conn:
            row = conn.execute("SELECT * FROM songs WHERE id = ?", (song_id,)).fetchone()
        if not row:
            return
        song = dict(row)
        song_dir = SONGS_DIR / str(song_id)
        song_dir.mkdir(parents=True, exist_ok=True)
        original_path = song_dir / "original.mp3"
        inst_path = song_dir / "instrumental.mp3"
        feats_path = song_dir / "ref_features.json"

        # Step 1: Fetch lyrics/art if missing
        if not song.get("synced_lyrics") or not song.get("cover_url"):
            _update_song_progress(song_id, 8, "Buscando letra sincronizada e capa...")
            meta = fetch_song_metadata_single(song["title"], song["artist"])
            with db_session() as conn:
                conn.execute(
                    "UPDATE songs SET lrclib_id = COALESCE(lrclib_id, ?), "
                    "album = CASE WHEN album='' THEN ? ELSE album END, "
                    "cover_url = CASE WHEN cover_url='' THEN ? ELSE cover_url END, "
                    "synced_lyrics = CASE WHEN synced_lyrics='' THEN ? ELSE synced_lyrics END, "
                    "plain_lyrics = CASE WHEN plain_lyrics='' THEN ? ELSE plain_lyrics END, "
                    "duration_sec = CASE WHEN duration_sec<=0 THEN ? ELSE duration_sec END, "
                    "lyrics_checked = 1 "
                    "WHERE id = ?",
                    (
                        meta["lrclib_id"],
                        meta["album"],
                        meta["cover_url"],
                        meta["synced_lyrics"],
                        meta["plain_lyrics"],
                        meta["duration_sec"],
                        song_id,
                    ),
                )
            with db_session() as conn:
                song = dict(conn.execute("SELECT * FROM songs WHERE id = ?", (song_id,)).fetchone())

        # Step 2: Fast Studio Karaoke path when mode == "auto" and no custom original upload/url
        used_fast_karaoke = False
        if mode == "auto" and not youtube_url and song.get("source_type") != "upload" and not original_path.exists():
            _update_song_progress(song_id, 25, "Buscando instrumental de estúdio...")
            fast_res = _try_download_karaoke_yt(
                song["title"],
                song["artist"],
                float(song.get("duration_sec") or 0),
                inst_path,
            )
            if fast_res is not None:
                yt_id, dur = fast_res
                _update_song_progress(song_id, 82, "Extraindo tom musical e ritmo...")
                feats = extract_instrumental_karaoke_features(inst_path, feats_path)
                final_dur = float(feats.get("duration_sec") or dur or song.get("duration_sec") or 0)
                with db_session() as conn:
                    conn.execute(
                        "UPDATE songs SET status = 'ready', progress_pct = 100, "
                        "status_msg = ?, prep_mode = 'karaoke_yt', youtube_id = ?, "
                        "duration_sec = ?, instrumental_path = ?, ref_features_path = ?, queue_priority = 0 "
                        "WHERE id = ?",
                        (
                            f"Pronta! Karaokê estúdio ({feats.get('key_name', 'Tom detectado')}).",
                            yt_id,
                            final_dur,
                            str(inst_path),
                            str(feats_path),
                            song_id,
                        ),
                    )
                ws_manager.broadcast_job_sync(
                    {
                        "type": "song_progress",
                        "song_id": song_id,
                        "status": "ready",
                        "progress_pct": 100,
                        "status_msg": f"Pronta! Karaokê estúdio ({feats.get('key_name', '')}).",
                    }
                )
                used_fast_karaoke = True

        # Step 3: Neural MDX-Net Separation path (explicit mode="mdx", uploads, or fallback)
        if not used_fast_karaoke:
            yt_id = song.get("youtube_id") or ""
            if not original_path.exists():
                _update_song_progress(song_id, 16, "Baixando faixa original em alta qualidade...")
                yt_id, dur = _download_audio_ytdlp(
                    song["title"],
                    song["artist"],
                    float(song.get("duration_sec") or 0),
                    original_path,
                    youtube_url=youtube_url,
                )
                with db_session() as conn:
                    conn.execute(
                        "UPDATE songs SET original_path = ?, youtube_id = ?, duration_sec = ? WHERE id = ?",
                        (str(original_path), yt_id, dur, song_id),
                    )

            with _MDX_SEMAPHORE:
                sep = separate_song_audio(
                    original_path,
                    song_dir,
                    progress_cb=lambda p, m: _update_song_progress(song_id, p, m),
                )

            with db_session() as conn:
                song = dict(conn.execute("SELECT * FROM songs WHERE id = ?", (song_id,)).fetchone())
            synced_lrc = song.get("synced_lyrics") or ""
            plain_lrc = song.get("plain_lyrics") or ""
            if not synced_lrc.strip():
                _update_song_progress(song_id, 96, "Sincronizando letra automaticamente com Whisper IA...")
                try:
                    gen_lrc, gen_plain = auto_generate_lrc(Path(sep["vocals_path"]))
                    if gen_lrc.strip():
                        synced_lrc = gen_lrc
                        if not plain_lrc.strip():
                            plain_lrc = gen_plain
                except Exception as exc:
                    logger.warning("Auto LRC generation failed for song %s: %s", song_id, exc)

            with db_session() as conn:
                conn.execute(
                    "UPDATE songs SET status = 'ready', progress_pct = 100, "
                    "status_msg = 'Pronta! Instrumental limpo pela IA MDX-Net.', prep_mode = 'mdx_ai', "
                    "duration_sec = ?, original_path = ?, instrumental_path = ?, "
                    "vocals_path = ?, ref_features_path = ?, synced_lyrics = ?, plain_lyrics = ?, queue_priority = 0 "
                    "WHERE id = ?",
                    (
                        sep["duration_sec"],
                        str(original_path),
                        sep["instrumental_path"],
                        sep["vocals_path"],
                        sep["ref_features_path"],
                        synced_lrc,
                        plain_lrc,
                        song_id,
                    ),
                )

            ws_manager.broadcast_job_sync(
                {
                    "type": "song_progress",
                    "song_id": song_id,
                    "status": "ready",
                    "progress_pct": 100,
                    "status_msg": "Pronta! Instrumental limpo pela IA MDX-Net.",
                }
            )

        elapsed = max(1.0, time.monotonic() - t0)
        with _FACTORY_LOCK:
            _FACTORY_STATE["processed_session"] += 1
            _FACTORY_STATE["total_sec_session"] += elapsed
            _FACTORY_STATE["avg_sec_per_song"] = round(
                _FACTORY_STATE["total_sec_session"] / _FACTORY_STATE["processed_session"], 1
            )

    except Exception as exc:
        logger.exception("Error preparing song %s: %s", song_id, exc)
        with db_session() as conn:
            conn.execute(
                "UPDATE songs SET fail_count = fail_count + 1, queue_priority = 0 WHERE id = ?",
                (song_id,),
            )
        _update_song_progress(song_id, 0, f"Erro ao preparar: {str(exc)[:180]}", status="error")
    finally:
        with _JOBS_LOCK:
            _ACTIVE_JOBS.discard(song_id)
            _PENDING_OPTS.pop(song_id, None)


def start_prepare_song(payload: dict[str, Any], mode: str = "auto") -> dict[str, Any]:
    """Ensure a song row exists in SQLite and prepare it immediately with user priority."""
    song_id = payload.get("song_id")
    youtube_url = payload.get("youtube_url")
    title = (payload.get("title") or "").strip()
    artist = (payload.get("artist") or "").strip()
    req_mode = "mdx" if mode == "mdx" else "auto"

    with db_session() as conn:
        row = None
        if song_id:
            row = conn.execute("SELECT * FROM songs WHERE id = ?", (int(song_id),)).fetchone()
        elif title and artist:
            nk = make_song_norm_key(title, artist)
            row = conn.execute("SELECT * FROM songs WHERE norm_key = ?", (nk,)).fetchone()

        if row:
            song = dict(row)
            song_id = song["id"]
            already_ready = song["status"] == "ready" and Path(song.get("instrumental_path") or "").exists()
            if already_ready and not (req_mode == "mdx" and song.get("prep_mode") != "mdx_ai"):
                return serialize_song_row(row, include_lyrics=True)
            conn.execute(
                "UPDATE songs SET status = 'processing', progress_pct = 5, "
                "status_msg = ?, queue_priority = 100 WHERE id = ?",
                (
                    "Separando voz original com IA MDX-Net..." if req_mode == "mdx" else "Preparando karaokê prioritário...",
                    song_id,
                ),
            )
        else:
            if not title:
                raise ValueError("Título da música é obrigatório.")
            art_val = artist or "Artista Desconhecido"
            nk = make_song_norm_key(title, art_val)
            conn.execute(
                "INSERT OR IGNORE INTO songs (lrclib_id, title, artist, album, duration_sec, cover_url, synced_lyrics, plain_lyrics, "
                "status, progress_pct, status_msg, source_type, norm_key, queue_priority, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'processing', 5, 'Preparando karaokê prioritário...', 'youtube', ?, 100, ?)",
                (
                    payload.get("lrclib_id"),
                    title,
                    art_val,
                    payload.get("album") or "",
                    float(payload.get("duration_sec") or 0),
                    payload.get("cover_url") or "",
                    payload.get("synced_lyrics") or "",
                    payload.get("plain_lyrics") or "",
                    nk,
                    utc_now_iso(),
                ),
            )
            row = conn.execute("SELECT * FROM songs WHERE norm_key = ?", (nk,)).fetchone()
            song_id = int(row["id"])

        row = conn.execute("SELECT * FROM songs WHERE id = ?", (song_id,)).fetchone()
        result = serialize_song_row(row, include_lyrics=True)

    with _JOBS_LOCK:
        _PENDING_OPTS[song_id] = {"youtube_url": youtube_url, "mode": req_mode}
        is_running = song_id in _ACTIVE_JOBS

    if not is_running:
        if req_mode == "auto":
            _PRIORITY_EXECUTOR.submit(_run_prepare_pipeline, song_id, youtube_url, "auto")
        else:
            _QUEUE_EVENT.set()

    return result


def start_uploaded_song(
    title: str,
    artist: str,
    audio_bytes: bytes,
    filename: str,
    synced_lyrics: str = "",
    plain_lyrics: str = "",
) -> dict[str, Any]:
    """Store an uploaded audio file and run neural vocal removal in background."""
    art_val = artist.strip() or "Independente"
    nk = f"{make_song_norm_key(title, art_val)}#{int(time.time())}"
    with db_session() as conn:
        cur = conn.execute(
            "INSERT INTO songs (title, artist, synced_lyrics, plain_lyrics, status, progress_pct, status_msg, source_type, norm_key, queue_priority, created_at) "
            "VALUES (?, ?, ?, ?, 'processing', 10, 'Recebendo áudio enviado...', 'upload', ?, 200, ?)",
            (title.strip(), art_val, synced_lyrics, plain_lyrics, nk, utc_now_iso()),
        )
        song_id = int(cur.lastrowid)

    song_dir = SONGS_DIR / str(song_id)
    song_dir.mkdir(parents=True, exist_ok=True)
    raw_ext = Path(filename or "upload.mp3").suffix or ".mp3"
    raw_path = song_dir / f"uploaded_raw{raw_ext}"
    raw_path.write_bytes(audio_bytes)
    original_mp3 = song_dir / "original.mp3"

    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(raw_path),
            "-vn", "-ar", "44100", "-ac", "2",
            "-c:a", "libmp3lame", "-b:a", "192k",
            str(original_mp3),
        ],
        check=True,
        capture_output=True,
    )
    raw_path.unlink(missing_ok=True)

    with db_session() as conn:
        conn.execute("UPDATE songs SET original_path = ? WHERE id = ?", (str(original_mp3), song_id))
        row = conn.execute("SELECT * FROM songs WHERE id = ?", (song_id,)).fetchone()
        result = serialize_song_row(row, include_lyrics=True)

    with _JOBS_LOCK:
        _PENDING_OPTS[song_id] = {"youtube_url": None, "mode": "mdx"}
    _PRIORITY_EXECUTOR.submit(_run_prepare_pipeline, song_id, None, "mdx")
    return result


def get_factory_status() -> dict[str, Any]:
    """Return live status of the continuous background Karaoke Factory."""
    with db_session() as conn:
        total = int(conn.execute("SELECT COUNT(*) FROM songs").fetchone()[0])
        ready = int(conn.execute("SELECT COUNT(*) FROM songs WHERE status = 'ready'").fetchone()[0])
        processing = int(conn.execute("SELECT COUNT(*) FROM songs WHERE status = 'processing'").fetchone()[0])
        synced = int(conn.execute("SELECT COUNT(*) FROM songs WHERE synced_lyrics != ''").fetchone()[0])

    with _FACTORY_LOCK:
        enabled = bool(_FACTORY_STATE["enabled"])
        current = _FACTORY_STATE["current"]
        avg_sec = float(_FACTORY_STATE["avg_sec_per_song"] or 9.0)
        processed = int(_FACTORY_STATE["processed_session"])

    songs_per_hour = round(3600.0 / max(3.0, avg_sec))
    return {
        "enabled": enabled,
        "total_count": total,
        "ready_count": ready,
        "catalog_count": max(0, total - ready - processing),
        "processing_count": processing,
        "lyrics_ready_count": synced,
        "current": current,
        "processed_session": processed,
        "avg_sec_per_song": avg_sec,
        "songs_per_hour": songs_per_hour,
    }


def toggle_factory(enabled: bool) -> dict[str, Any]:
    """Pause or resume automatic background pre-caching of catalog songs."""
    with _FACTORY_LOCK:
        _FACTORY_STATE["enabled"] = bool(enabled)
    _save_factory_enabled(bool(enabled))
    if enabled:
        _QUEUE_EVENT.set()
    status = get_factory_status()
    ws_manager.broadcast_job_sync({"type": "factory_status", **status})
    return status


def _worker_loop() -> None:
    """Single continuous background worker preparing queued and top popular songs."""
    with db_session() as conn:
        conn.execute(
            "UPDATE songs SET status = CASE WHEN instrumental_path != '' THEN 'ready' ELSE 'catalog' END, "
            "progress_pct = CASE WHEN instrumental_path != '' THEN 100 ELSE 0 END "
            "WHERE status = 'processing' AND queue_priority < 100"
        )

    while True:
        try:
            free_gb = shutil.disk_usage(STORAGE_DIR).free / (1024 ** 3)
            with _FACTORY_LOCK:
                auto_on = bool(_FACTORY_STATE["enabled"])

            next_row = None
            with db_session() as conn:
                next_row = conn.execute(
                    "SELECT id, title, artist FROM songs WHERE status = 'processing' "
                    "ORDER BY queue_priority DESC, popularity DESC LIMIT 1"
                ).fetchone()
                if next_row is None and auto_on and free_gb > 10.0:
                    next_row = conn.execute(
                        "SELECT id, title, artist FROM songs "
                        "WHERE status = 'catalog' AND fail_count < 2 AND duration_sec BETWEEN 50 AND 540 "
                        "ORDER BY (synced_lyrics != '') DESC, popularity DESC LIMIT 1"
                    ).fetchone()
                    if next_row is not None:
                        conn.execute(
                            "UPDATE songs SET status = 'processing', progress_pct = 3, "
                            "status_msg = 'Fábrica automática preparando...' WHERE id = ?",
                            (next_row["id"],),
                        )

            if next_row is None:
                with _FACTORY_LOCK:
                    _FACTORY_STATE["current"] = None
                _QUEUE_EVENT.wait(20.0)
                _QUEUE_EVENT.clear()
                continue

            sid = int(next_row["id"])
            with _JOBS_LOCK:
                if sid in _ACTIVE_JOBS:
                    time.sleep(1.0)
                    continue
                opts = _PENDING_OPTS.get(sid, {})

            with _FACTORY_LOCK:
                _FACTORY_STATE["current"] = {
                    "id": sid,
                    "title": next_row["title"],
                    "artist": next_row["artist"],
                }
            ws_manager.broadcast_job_sync({"type": "factory_status", **get_factory_status()})

            _run_prepare_pipeline(
                sid,
                youtube_url=opts.get("youtube_url"),
                mode=opts.get("mode", "auto"),
            )

            with _FACTORY_LOCK:
                _FACTORY_STATE["current"] = None
            ws_manager.broadcast_job_sync({"type": "factory_status", **get_factory_status()})
            time.sleep(1.5)
        except Exception as exc:
            logger.warning("Factory worker error: %s", exc)
            time.sleep(5.0)


def start_prep_worker() -> None:
    """Initialize factory settings and start the single background worker thread."""
    global _WORKER_STARTED
    if _WORKER_STARTED:
        return
    _WORKER_STARTED = True
    with _FACTORY_LOCK:
        _FACTORY_STATE["enabled"] = _load_factory_enabled()
    threading.Thread(target=_worker_loop, daemon=True, name="karaoke-factory-worker").start()


def precache_top_hits(count: int = 24) -> int:
    """Synchronously pre-prepare top popular catalog songs in parallel fast karaoke mode."""
    with db_session() as conn:
        rows = conn.execute(
            "SELECT id FROM songs "
            "WHERE status = 'catalog' AND fail_count < 2 AND duration_sec BETWEEN 50 AND 540 "
            "ORDER BY (synced_lyrics != '') DESC, popularity DESC LIMIT ?",
            (int(count),),
        ).fetchall()

    ids = [int(r["id"]) for r in rows]
    if not ids:
        return 0

    def _prep_one(sid: int) -> int:
        _run_prepare_pipeline(sid, youtube_url=None, mode="auto")
        with db_session() as conn:
            st = conn.execute("SELECT status FROM songs WHERE id = ?", (sid,)).fetchone()
        return 1 if st and st["status"] == "ready" else 0

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_prep_one, ids))
    return sum(results)
