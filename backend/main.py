"""FastAPI main application: REST endpoints, WebSockets, media streaming, and PWA static hosting."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend.ai_scoring import evaluate_singing_performance
from backend.auth import (
    create_access_token,
    get_current_user,
    get_optional_user,
    get_user_by_token,
    hash_password,
    verify_password,
)
from backend.catalog import (
    browse_catalog,
    get_catalog_genres,
    get_factory_status,
    search_universal_catalog,
    serialize_song_row,
    start_prepare_song,
    start_prep_worker,
    start_uploaded_song,
    toggle_factory,
)
from backend.catalog_import import (
    run_catalog_import,
    start_catalog_import_background,
    start_lyrics_enricher,
)
from backend.config import AVATARS_DIR, FRONTEND_DIST_DIR
from backend.database import db_session, init_db, utc_now_iso
from backend.ml_model import get_model_status, submit_feedback_and_retrain, train_and_persist_model
from backend.seed import seed_initial_data
from backend.ws_manager import ws_manager

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
logger = logging.getLogger("vozativa.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    ws_manager.set_loop(asyncio.get_running_loop())
    init_db()
    seed_initial_data()
    start_catalog_import_background()
    start_lyrics_enricher()
    start_prep_worker()
    yield


app = FastAPI(title="VozAtiva AI Karaokê", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv("VOZATIVA_CORS_ORIGINS", "*").split(",") if o.strip()],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)


# -------------------- Pydantic Schemas --------------------
class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=32)
    display_name: str = Field(..., min_length=2, max_length=60)
    password: str = Field(..., min_length=4, max_length=100)
    bio: str = ""
    avatar_color: str = "#ec4899"


class LoginRequest(BaseModel):
    username: str
    password: str


class UpdateProfileRequest(BaseModel):
    display_name: Optional[str] = None
    bio: Optional[str] = None
    avatar_color: Optional[str] = None


class PrepareSongRequest(BaseModel):
    song_id: Optional[int] = None
    lrclib_id: Optional[int] = None
    title: Optional[str] = None
    artist: Optional[str] = None
    album: Optional[str] = ""
    duration_sec: Optional[float] = 0.0
    cover_url: Optional[str] = ""
    synced_lyrics: Optional[str] = ""
    plain_lyrics: Optional[str] = ""
    youtube_url: Optional[str] = None
    mode: str = "auto"


class FactoryToggleRequest(BaseModel):
    enabled: bool


class CommentRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=500)


class MessageRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=1000)
    performance_id: Optional[int] = None


class MLFeedbackRequest(BaseModel):
    performance_id: int
    target_pitch: float = Field(..., ge=0.0, le=10.0)
    target_rhythm: float = Field(..., ge=0.0, le=10.0)
    target_energy: float = Field(..., ge=0.0, le=10.0)
    target_lyrics: float = Field(..., ge=0.0, le=10.0)
    target_overall: Optional[float] = Field(default=None, ge=0.0, le=10.0)
    notes: str = ""


# -------------------- Auth & User Endpoints --------------------
@app.get("/api/health")
def health():
    return {"status": "ok", "ml": get_model_status()}


@app.post("/api/auth/register")
def register(body: RegisterRequest):
    uname = body.username.strip().lower().replace("@", "").replace(" ", "_")
    if len(uname) < 2:
        raise HTTPException(status_code=400, detail="Nome de usuário inválido.")
    pw_hash = hash_password(body.password)
    with db_session() as conn:
        exists = conn.execute("SELECT id FROM users WHERE username = ?", (uname,)).fetchone()
        if exists:
            raise HTTPException(status_code=409, detail="Este nome de usuário já está em uso.")
        cur = conn.execute(
            "INSERT INTO users (username, display_name, password_hash, avatar_color, bio, xp, created_at) "
            "VALUES (?, ?, ?, ?, ?, 50, ?)",
            (uname, body.display_name.strip(), pw_hash, body.avatar_color, body.bio.strip(), utc_now_iso()),
        )
        uid = int(cur.lastrowid)
        user_row = conn.execute(
            "SELECT id, username, display_name, avatar_color, avatar_url, bio, xp, created_at FROM users WHERE id = ?",
            (uid,),
        ).fetchone()
    token = create_access_token(uid, uname)
    return {"token": token, "user": dict(user_row)}


@app.post("/api/auth/login")
def login(body: LoginRequest):
    uname = body.username.strip().lower().replace("@", "")
    with db_session() as conn:
        row = conn.execute("SELECT * FROM users WHERE username = ?", (uname,)).fetchone()
    if not row or not verify_password(body.password, row["password_hash"]):
        raise HTTPException(status_code=401, detail="Usuário ou senha incorretos.")
    user_dict = {k: row[k] for k in ("id", "username", "display_name", "avatar_color", "avatar_url", "bio", "xp", "created_at")}
    token = create_access_token(row["id"], row["username"])
    return {"token": token, "user": user_dict}


@app.post("/api/auth/quick-switch/{username}")
def quick_switch_demo_user(username: str):
    """Convenient local testing login switch for pre-seeded demo profiles."""
    uname = username.strip().lower().replace("@", "")
    with db_session() as conn:
        row = conn.execute(
            "SELECT id, username, display_name, avatar_color, avatar_url, bio, xp, created_at FROM users WHERE username = ?",
            (uname,),
        ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Perfil não encontrado.")
    token = create_access_token(row["id"], row["username"])
    return {"token": token, "user": dict(row)}


@app.get("/api/auth/demo-users")
def list_demo_users():
    with db_session() as conn:
        rows = conn.execute(
            "SELECT id, username, display_name, avatar_color, avatar_url, bio, xp FROM users ORDER BY id ASC LIMIT 20"
        ).fetchall()
    return [dict(r) for r in rows]


@app.get("/api/auth/me")
def get_me(user: dict[str, Any] = Depends(get_current_user)):
    with db_session() as conn:
        unread = conn.execute(
            "SELECT COUNT(*) FROM messages WHERE receiver_id = ? AND is_read = 0",
            (user["id"],),
        ).fetchone()[0]
    return {**user, "unread_messages": int(unread)}


@app.put("/api/users/me")
def update_my_profile(body: UpdateProfileRequest, user: dict[str, Any] = Depends(get_current_user)):
    with db_session() as conn:
        conn.execute(
            "UPDATE users SET display_name = COALESCE(?, display_name), "
            "bio = COALESCE(?, bio), avatar_color = COALESCE(?, avatar_color) WHERE id = ?",
            (
                body.display_name.strip() if body.display_name is not None else None,
                body.bio.strip() if body.bio is not None else None,
                body.avatar_color if body.avatar_color is not None else None,
                user["id"],
            ),
        )
        row = conn.execute(
            "SELECT id, username, display_name, avatar_color, avatar_url, bio, xp, created_at FROM users WHERE id = ?",
            (user["id"],),
        ).fetchone()
    return dict(row)


@app.post("/api/users/me/avatar")
async def upload_avatar(file: UploadFile = File(...), user: dict[str, Any] = Depends(get_current_user)):
    data = await file.read()
    if len(data) > 5 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Imagem muito grande (máx 5 MB).")
    ext = Path(file.filename or "avatar.png").suffix or ".png"
    out = AVATARS_DIR / f"user_{user['id']}{ext}"
    out.write_bytes(data)
    url = f"/media/avatars/{user['id']}"
    with db_session() as conn:
        conn.execute("UPDATE users SET avatar_url = ? WHERE id = ?", (url, user["id"]))
    return {"avatar_url": url}


def _enrich_performances(rows: list[Any], viewer_id: Optional[int]) -> list[dict[str, Any]]:
    if not rows:
        return []
    perf_ids = [int(r["id"]) for r in rows]
    placeholders = ",".join("?" for _ in perf_ids)
    with db_session() as conn:
        like_rows = conn.execute(
            f"SELECT performance_id, COUNT(*) AS cnt FROM likes WHERE performance_id IN ({placeholders}) GROUP BY performance_id",
            perf_ids,
        ).fetchall()
        likes_map = {int(r["performance_id"]): int(r["cnt"]) for r in like_rows}

        liked_by_me: set[int] = set()
        if viewer_id:
            my_likes = conn.execute(
                f"SELECT performance_id FROM likes WHERE user_id = ? AND performance_id IN ({placeholders})",
                [viewer_id, *perf_ids],
            ).fetchall()
            liked_by_me = {int(r["performance_id"]) for r in my_likes}

        comment_rows = conn.execute(
            f"SELECT c.id, c.performance_id, c.content, c.created_at, u.id AS user_id, u.username, u.display_name, u.avatar_color "
            f"FROM comments c JOIN users u ON u.id = c.user_id "
            f"WHERE c.performance_id IN ({placeholders}) ORDER BY c.created_at ASC",
            perf_ids,
        ).fetchall()
        comments_map: dict[int, list[dict[str, Any]]] = {}
        for cr in comment_rows:
            comments_map.setdefault(int(cr["performance_id"]), []).append(dict(cr))

    result = []
    for r in rows:
        d = dict(r)
        pid = int(d["id"])
        has_mix = bool(d.get("mix_path")) and Path(d["mix_path"]).exists()
        has_rec = bool(d.get("recording_path")) and Path(d["recording_path"]).exists()
        media_url = f"/media/performances/{pid}/mix" if has_mix else (f"/media/performances/{pid}/vocal" if has_rec else None)
        result.append(
            {
                "id": pid,
                "user_id": d["user_id"],
                "username": d.get("username", ""),
                "display_name": d.get("display_name", ""),
                "avatar_color": d.get("avatar_color", "#ec4899"),
                "avatar_url": d.get("avatar_url", ""),
                "song_id": d["song_id"],
                "song_title": d.get("song_title", ""),
                "song_artist": d.get("song_artist", ""),
                "cover_url": d.get("cover_url", ""),
                "overall_score": float(d["overall_score"]),
                "pitch_score": float(d["pitch_score"]),
                "rhythm_score": float(d["rhythm_score"]),
                "energy_score": float(d["energy_score"]),
                "lyrics_score": float(d["lyrics_score"]),
                "transcript_text": d.get("transcript_text", ""),
                "expected_lyrics_text": d.get("expected_lyrics_text", ""),
                "raw_metrics": json.loads(d.get("raw_metrics_json") or "{}"),
                "coaching_tips": json.loads(d.get("coaching_tips_json") or "[]"),
                "model_version": int(d.get("model_version") or 1),
                "is_public": bool(d.get("is_public", 1)),
                "media_url": media_url,
                "likes_count": likes_map.get(pid, 0),
                "liked_by_me": pid in liked_by_me,
                "comments": comments_map.get(pid, []),
                "created_at": d["created_at"],
            }
        )
    return result


@app.get("/api/users/{username}")
def get_user_profile(username: str, viewer: Optional[dict[str, Any]] = Depends(get_optional_user)):
    uname = username.strip().lower().replace("@", "")
    viewer_id = viewer["id"] if viewer else None
    with db_session() as conn:
        u_row = conn.execute(
            "SELECT id, username, display_name, avatar_color, avatar_url, bio, xp, created_at FROM users WHERE username = ?",
            (uname,),
        ).fetchone()
        if not u_row:
            raise HTTPException(status_code=404, detail="Usuário não encontrado.")
        u = dict(u_row)
        uid = u["id"]

        followers = conn.execute("SELECT COUNT(*) FROM follows WHERE following_id = ?", (uid,)).fetchone()[0]
        following = conn.execute("SELECT COUNT(*) FROM follows WHERE follower_id = ?", (uid,)).fetchone()[0]
        is_following = False
        if viewer_id:
            is_following = bool(
                conn.execute(
                    "SELECT 1 FROM follows WHERE follower_id = ? AND following_id = ?",
                    (viewer_id, uid),
                ).fetchone()
            )

        stats_row = conn.execute(
            "SELECT COUNT(*) AS cnt, AVG(overall_score) AS overall, AVG(pitch_score) AS pitch, "
            "AVG(rhythm_score) AS rhythm, AVG(energy_score) AS energy, AVG(lyrics_score) AS lyrics, "
            "MAX(overall_score) AS best_score "
            "FROM performances WHERE user_id = ?",
            (uid,),
        ).fetchone()

        vis_filter = "" if viewer_id == uid else "AND p.is_public = 1"
        perf_rows = conn.execute(
            f"SELECT p.*, u.username, u.display_name, u.avatar_color, u.avatar_url, "
            f"s.title AS song_title, s.artist AS song_artist, s.cover_url "
            f"FROM performances p JOIN users u ON u.id = p.user_id JOIN songs s ON s.id = p.song_id "
            f"WHERE p.user_id = ? {vis_filter} ORDER BY p.created_at DESC LIMIT 30",
            (uid,),
        ).fetchall()

    return {
        "user": u,
        "followers_count": int(followers),
        "following_count": int(following),
        "is_following": is_following,
        "stats": {
            "total_performances": int(stats_row["cnt"] or 0),
            "avg_overall": round(float(stats_row["overall"] or 0), 1),
            "avg_pitch": round(float(stats_row["pitch"] or 0), 1),
            "avg_rhythm": round(float(stats_row["rhythm"] or 0), 1),
            "avg_energy": round(float(stats_row["energy"] or 0), 1),
            "avg_lyrics": round(float(stats_row["lyrics"] or 0), 1),
            "best_score": round(float(stats_row["best_score"] or 0), 1),
        },
        "performances": _enrich_performances(perf_rows, viewer_id),
    }


@app.post("/api/users/{target_user_id}/follow")
def toggle_follow(target_user_id: int, user: dict[str, Any] = Depends(get_current_user)):
    if target_user_id == user["id"]:
        raise HTTPException(status_code=400, detail="Você não pode seguir a si mesmo.")
    with db_session() as conn:
        exists = conn.execute(
            "SELECT 1 FROM follows WHERE follower_id = ? AND following_id = ?",
            (user["id"], target_user_id),
        ).fetchone()
        if exists:
            conn.execute(
                "DELETE FROM follows WHERE follower_id = ? AND following_id = ?",
                (user["id"], target_user_id),
            )
            following = False
        else:
            conn.execute(
                "INSERT INTO follows (follower_id, following_id, created_at) VALUES (?, ?, ?)",
                (user["id"], target_user_id, utc_now_iso()),
            )
            following = True
        cnt = conn.execute("SELECT COUNT(*) FROM follows WHERE following_id = ?", (target_user_id,)).fetchone()[0]
    return {"following": following, "followers_count": int(cnt)}


# -------------------- Catalog & Song Endpoints --------------------
@app.get("/api/catalog/featured")
def catalog_featured():
    with db_session() as conn:
        rows = conn.execute(
            "SELECT * FROM songs ORDER BY CASE status WHEN 'ready' THEN 0 WHEN 'processing' THEN 1 ELSE 2 END, popularity DESC, play_count DESC, id ASC LIMIT 100"
        ).fetchall()
    return [serialize_song_row(r, include_lyrics=False) for r in rows]


@app.get("/api/catalog/browse")
def catalog_browse(q: str = "", status: str = "all", genre: str = "", offset: int = 0, limit: int = 60):
    return browse_catalog(q=q, status=status, genre=genre, offset=offset, limit=limit)


@app.get("/api/catalog/genres")
def catalog_genres():
    return get_catalog_genres()


@app.post("/api/catalog/sync-now")
def catalog_sync_now():
    start_catalog_import_background()
    return {"started": True}


@app.get("/api/factory/status")
def factory_status():
    return get_factory_status()


@app.post("/api/factory/toggle")
def factory_toggle(body: FactoryToggleRequest):
    return toggle_factory(body.enabled)


@app.get("/api/catalog/search")
def catalog_search(q: str = ""):
    return search_universal_catalog(q)


@app.get("/api/songs/{song_id}")
def get_song(song_id: int):
    with db_session() as conn:
        row = conn.execute("SELECT * FROM songs WHERE id = ?", (song_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Música não encontrada.")
    return serialize_song_row(row, include_lyrics=True)


@app.get("/api/songs/{song_id}/features")
def get_song_features(song_id: int):
    with db_session() as conn:
        row = conn.execute("SELECT ref_features_path FROM songs WHERE id = ?", (song_id,)).fetchone()
    if not row or not row["ref_features_path"]:
        raise HTTPException(status_code=404, detail="Recursos musicais não disponíveis.")
    p = Path(row["ref_features_path"])
    if not p.exists():
        raise HTTPException(status_code=404, detail="Arquivo de melodia não encontrado.")
    data = json.loads(p.read_text(encoding="utf-8"))
    return {
        "duration_sec": data.get("duration_sec", 0),
        "ui_frames": data.get("ui_frames", []),
    }


@app.post("/api/songs/prepare")
def prepare_song(body: PrepareSongRequest):
    try:
        return start_prepare_song(body.model_dump(), mode=body.mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/songs/upload")
async def upload_song(
    title: str = Form(...),
    artist: str = Form("Independente"),
    synced_lyrics: str = Form(""),
    plain_lyrics: str = Form(""),
    file: UploadFile = File(...),
):
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Arquivo de áudio vazio.")
    return start_uploaded_song(
        title=title,
        artist=artist,
        audio_bytes=data,
        filename=file.filename or "audio.mp3",
        synced_lyrics=synced_lyrics,
        plain_lyrics=plain_lyrics,
    )


# -------------------- AI Performance, Social Feed & Coach --------------------
@app.post("/api/performances/evaluate")
async def evaluate_performance(
    song_id: int = Form(...),
    start_sec: float = Form(0.0),
    end_sec: Optional[float] = Form(None),
    is_public: bool = Form(True),
    audio: UploadFile = File(...),
    user: dict[str, Any] = Depends(get_current_user),
):
    audio_bytes = await audio.read()
    if len(audio_bytes) < 512:
        raise HTTPException(status_code=400, detail="Áudio gravado está vazio.")
    try:
        return evaluate_singing_performance(
            user_id=user["id"],
            song_id=song_id,
            audio_bytes=audio_bytes,
            filename=audio.filename or "mic.webm",
            start_sec=start_sec,
            end_sec=end_sec,
            is_public=is_public,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Error evaluating performance: %s", exc)
        raise HTTPException(status_code=500, detail=f"Erro na análise da IA: {exc}") from exc


@app.patch("/api/performances/{perf_id}/visibility")
def set_performance_visibility(perf_id: int, is_public: bool, user: dict[str, Any] = Depends(get_current_user)):
    with db_session() as conn:
        row = conn.execute("SELECT user_id FROM performances WHERE id = ?", (perf_id,)).fetchone()
        if not row or row["user_id"] != user["id"]:
            raise HTTPException(status_code=403, detail="Sem permissão para alterar esta gravação.")
        conn.execute("UPDATE performances SET is_public = ? WHERE id = ?", (1 if is_public else 0, perf_id))
    return {"id": perf_id, "is_public": is_public}


@app.get("/api/performances/feed")
def get_social_feed(
    filter_mode: str = "all",
    viewer: Optional[dict[str, Any]] = Depends(get_optional_user),
):
    viewer_id = viewer["id"] if viewer else None
    with db_session() as conn:
        if filter_mode == "following" and viewer_id:
            rows = conn.execute(
                "SELECT p.*, u.username, u.display_name, u.avatar_color, u.avatar_url, "
                "s.title AS song_title, s.artist AS song_artist, s.cover_url "
                "FROM performances p "
                "JOIN users u ON u.id = p.user_id "
                "JOIN songs s ON s.id = p.song_id "
                "WHERE p.is_public = 1 AND (p.user_id = ? OR p.user_id IN (SELECT following_id FROM follows WHERE follower_id = ?)) "
                "ORDER BY p.created_at DESC LIMIT 40",
                (viewer_id, viewer_id),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT p.*, u.username, u.display_name, u.avatar_color, u.avatar_url, "
                "s.title AS song_title, s.artist AS song_artist, s.cover_url "
                "FROM performances p "
                "JOIN users u ON u.id = p.user_id "
                "JOIN songs s ON s.id = p.song_id "
                "WHERE p.is_public = 1 "
                "ORDER BY p.created_at DESC LIMIT 40"
            ).fetchall()
    return _enrich_performances(rows, viewer_id)


@app.get("/api/performances/leaderboard")
def get_leaderboard(category: str = "overall"):
    col_map = {
        "overall": "AVG(p.overall_score)",
        "pitch": "AVG(p.pitch_score)",
        "rhythm": "AVG(p.rhythm_score)",
        "energy": "AVG(p.energy_score)",
        "lyrics": "AVG(p.lyrics_score)",
    }
    order_expr = col_map.get(category, "AVG(p.overall_score)")
    with db_session() as conn:
        rows = conn.execute(
            f"SELECT u.id, u.username, u.display_name, u.avatar_color, u.avatar_url, u.xp, "
            f"COUNT(p.id) AS total_songs, "
            f"ROUND(AVG(p.overall_score), 1) AS avg_overall, "
            f"ROUND(AVG(p.pitch_score), 1) AS avg_pitch, "
            f"ROUND(AVG(p.rhythm_score), 1) AS avg_rhythm, "
            f"ROUND(AVG(p.energy_score), 1) AS avg_energy, "
            f"ROUND(AVG(p.lyrics_score), 1) AS avg_lyrics, "
            f"ROUND(MAX(p.overall_score), 1) AS best_score "
            f"FROM users u JOIN performances p ON p.user_id = u.id "
            f"GROUP BY u.id ORDER BY {order_expr} DESC, u.xp DESC LIMIT 25"
        ).fetchall()
    return [dict(r) for r in rows]


@app.post("/api/performances/{perf_id}/like")
def toggle_like(perf_id: int, user: dict[str, Any] = Depends(get_current_user)):
    with db_session() as conn:
        exists = conn.execute(
            "SELECT 1 FROM likes WHERE performance_id = ? AND user_id = ?",
            (perf_id, user["id"]),
        ).fetchone()
        if exists:
            conn.execute("DELETE FROM likes WHERE performance_id = ? AND user_id = ?", (perf_id, user["id"]))
            liked = False
        else:
            conn.execute(
                "INSERT INTO likes (performance_id, user_id, created_at) VALUES (?, ?, ?)",
                (perf_id, user["id"], utc_now_iso()),
            )
            liked = True
        cnt = conn.execute("SELECT COUNT(*) FROM likes WHERE performance_id = ?", (perf_id,)).fetchone()[0]
    return {"liked": liked, "likes_count": int(cnt)}


@app.post("/api/performances/{perf_id}/comments")
def add_comment(perf_id: int, body: CommentRequest, user: dict[str, Any] = Depends(get_current_user)):
    with db_session() as conn:
        cur = conn.execute(
            "INSERT INTO comments (performance_id, user_id, content, created_at) VALUES (?, ?, ?, ?)",
            (perf_id, user["id"], body.content.strip(), utc_now_iso()),
        )
        cid = int(cur.lastrowid)
        row = conn.execute(
            "SELECT c.id, c.performance_id, c.content, c.created_at, u.id AS user_id, u.username, u.display_name, u.avatar_color "
            "FROM comments c JOIN users u ON u.id = c.user_id WHERE c.id = ?",
            (cid,),
        ).fetchone()
    return dict(row)


@app.get("/api/coach/summary")
def get_coach_summary(user: dict[str, Any] = Depends(get_current_user)):
    with db_session() as conn:
        history = conn.execute(
            "SELECT p.id, p.overall_score, p.pitch_score, p.rhythm_score, p.energy_score, p.lyrics_score, p.created_at, "
            "s.title AS song_title, s.artist AS song_artist "
            "FROM performances p JOIN songs s ON s.id = p.song_id "
            "WHERE p.user_id = ? ORDER BY p.created_at ASC LIMIT 30",
            (user["id"],),
        ).fetchall()

    items = [dict(r) for r in history]
    averages = {"overall": 0.0, "pitch": 0.0, "rhythm": 0.0, "energy": 0.0, "lyrics": 0.0}
    weakest_pillar = "pitch"
    if items:
        averages = {
            "overall": round(sum(x["overall_score"] for x in items) / len(items), 1),
            "pitch": round(sum(x["pitch_score"] for x in items) / len(items), 1),
            "rhythm": round(sum(x["rhythm_score"] for x in items) / len(items), 1),
            "energy": round(sum(x["energy_score"] for x in items) / len(items), 1),
            "lyrics": round(sum(x["lyrics_score"] for x in items) / len(items), 1),
        }
        pillar_scores = {k: averages[k] for k in ("pitch", "rhythm", "energy", "lyrics")}
        weakest_pillar = min(pillar_scores, key=pillar_scores.get)  # type: ignore[arg-type]

    improvement = 0.0
    if len(items) >= 2:
        improvement = round(items[-1]["overall_score"] - items[0]["overall_score"], 1)

    return {
        "averages": averages,
        "weakest_pillar": weakest_pillar,
        "improvement_delta": improvement,
        "history": items,
        "ml_model": get_model_status(),
    }


@app.post("/api/ml/feedback")
def post_ml_feedback(body: MLFeedbackRequest, user: dict[str, Any] = Depends(get_current_user)):
    try:
        return submit_feedback_and_retrain(
            performance_id=body.performance_id,
            user_id=user["id"],
            target_pitch=body.target_pitch,
            target_rhythm=body.target_rhythm,
            target_energy=body.target_energy,
            target_lyrics=body.target_lyrics,
            target_overall=body.target_overall,
            notes=body.notes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/ml/retrain")
def force_retrain_ml(user: dict[str, Any] = Depends(get_current_user)):
    return {"model": train_and_persist_model(increment_version=True)}


# -------------------- Direct Messages --------------------
@app.get("/api/messages/conversations")
def list_conversations(user: dict[str, Any] = Depends(get_current_user)):
    uid = user["id"]
    with db_session() as conn:
        users = conn.execute(
            "SELECT id, username, display_name, avatar_color, avatar_url, bio, xp FROM users WHERE id != ? ORDER BY id ASC",
            (uid,),
        ).fetchall()
        convs = []
        for u in users:
            other_id = u["id"]
            last_msg = conn.execute(
                "SELECT content, created_at, sender_id FROM messages "
                "WHERE (sender_id = ? AND receiver_id = ?) OR (sender_id = ? AND receiver_id = ?) "
                "ORDER BY created_at DESC, id DESC LIMIT 1",
                (uid, other_id, other_id, uid),
            ).fetchone()
            unread = conn.execute(
                "SELECT COUNT(*) FROM messages WHERE sender_id = ? AND receiver_id = ? AND is_read = 0",
                (other_id, uid),
            ).fetchone()[0]
            convs.append(
                {
                    "user": dict(u),
                    "last_message": last_msg["content"] if last_msg else "",
                    "last_message_at": last_msg["created_at"] if last_msg else "",
                    "unread_count": int(unread),
                }
            )
    convs.sort(key=lambda c: (1 if c["last_message_at"] else 0, c["last_message_at"]), reverse=True)
    return convs


@app.get("/api/messages/{other_user_id}")
def get_messages_with_user(other_user_id: int, user: dict[str, Any] = Depends(get_current_user)):
    uid = user["id"]
    with db_session() as conn:
        conn.execute(
            "UPDATE messages SET is_read = 1 WHERE sender_id = ? AND receiver_id = ? AND is_read = 0",
            (other_user_id, uid),
        )
        rows = conn.execute(
            "SELECT m.*, p.overall_score, p.pitch_score, p.rhythm_score, p.energy_score, p.lyrics_score, "
            "s.title AS song_title, s.artist AS song_artist "
            "FROM messages m "
            "LEFT JOIN performances p ON p.id = m.performance_id "
            "LEFT JOIN songs s ON s.id = p.song_id "
            "WHERE (m.sender_id = ? AND m.receiver_id = ?) OR (m.sender_id = ? AND m.receiver_id = ?) "
            "ORDER BY m.created_at ASC, m.id ASC LIMIT 150",
            (uid, other_user_id, other_user_id, uid),
        ).fetchall()
    return [dict(r) for r in rows]


@app.post("/api/messages/{other_user_id}")
def send_direct_message(other_user_id: int, body: MessageRequest, user: dict[str, Any] = Depends(get_current_user)):
    uid = user["id"]
    if uid == other_user_id:
        raise HTTPException(status_code=400, detail="Escolha outro cantor para conversar.")
    with db_session() as conn:
        target = conn.execute("SELECT id FROM users WHERE id = ?", (other_user_id,)).fetchone()
        if not target:
            raise HTTPException(status_code=404, detail="Destinatário não encontrado.")
        cur = conn.execute(
            "INSERT INTO messages (sender_id, receiver_id, content, performance_id, is_read, created_at) "
            "VALUES (?, ?, ?, ?, 0, ?)",
            (uid, other_user_id, body.content.strip(), body.performance_id, utc_now_iso()),
        )
        mid = int(cur.lastrowid)
        row = conn.execute(
            "SELECT m.*, p.overall_score, p.pitch_score, p.rhythm_score, p.energy_score, p.lyrics_score, "
            "s.title AS song_title, s.artist AS song_artist "
            "FROM messages m "
            "LEFT JOIN performances p ON p.id = m.performance_id "
            "LEFT JOIN songs s ON s.id = p.song_id "
            "WHERE m.id = ?",
            (mid,),
        ).fetchone()
    msg_dict = dict(row)
    ws_manager.send_to_user_sync(
        other_user_id,
        {"type": "dm", "message": msg_dict, "from_user": user},
    )
    return msg_dict


# -------------------- Range-Enabled Media Endpoints --------------------
@app.get("/media/songs/{song_id}/{stem}")
def serve_song_media(song_id: int, stem: str):
    if stem not in ("instrumental", "vocals", "original"):
        raise HTTPException(status_code=404, detail="Faixa inválida.")
    col = f"{stem}_path"
    with db_session() as conn:
        row = conn.execute(f"SELECT {col} FROM songs WHERE id = ?", (song_id,)).fetchone()
    if not row or not row[col]:
        raise HTTPException(status_code=404, detail="Áudio não disponível.")
    path = Path(row[col])
    if not path.exists():
        raise HTTPException(status_code=404, detail="Arquivo não encontrado no disco.")
    return FileResponse(path, media_type="audio/mpeg", filename=path.name)


@app.get("/media/performances/{perf_id}/{kind}")
def serve_performance_media(perf_id: int, kind: str):
    col = "mix_path" if kind == "mix" else "recording_path"
    with db_session() as conn:
        row = conn.execute(f"SELECT {col} FROM performances WHERE id = ?", (perf_id,)).fetchone()
    if not row or not row[col]:
        raise HTTPException(status_code=404, detail="Gravação não encontrada.")
    path = Path(row[col])
    if not path.exists():
        raise HTTPException(status_code=404, detail="Arquivo de gravação ausente.")
    media_type = "audio/mpeg" if path.suffix.lower() == ".mp3" else "audio/wav"
    return FileResponse(path, media_type=media_type, filename=path.name)


@app.get("/media/avatars/{user_id}")
def serve_avatar(user_id: int):
    matches = list(AVATARS_DIR.glob(f"user_{user_id}.*"))
    if not matches:
        raise HTTPException(status_code=404, detail="Avatar não encontrado.")
    return FileResponse(matches[0])


# -------------------- WebSockets --------------------
@app.websocket("/ws/jobs")
async def ws_jobs(ws: WebSocket):
    await ws_manager.connect_jobs(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        ws_manager.disconnect_jobs(ws)


@app.websocket("/ws/user/{token}")
async def ws_user(ws: WebSocket, token: str):
    user = get_user_by_token(token)
    if not user:
        await ws.close(code=1008)
        return
    uid = int(user["id"])
    await ws_manager.connect_user(uid, ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        ws_manager.disconnect_user(uid, ws)


# -------------------- PWA Static Files & SPA Fallback --------------------
@app.get("/{full_path:path}")
def serve_spa(full_path: str):
    if full_path.startswith("api/") or full_path.startswith("media/") or full_path.startswith("ws/"):
        raise HTTPException(status_code=404, detail="Endpoint não encontrado.")
    if FRONTEND_DIST_DIR.exists():
        candidate = (FRONTEND_DIST_DIR / full_path).resolve()
        if full_path and str(candidate).startswith(str(FRONTEND_DIST_DIR.resolve())) and candidate.is_file():
            return FileResponse(candidate)
        index_file = FRONTEND_DIST_DIR / "index.html"
        if index_file.exists():
            return FileResponse(index_file)
    return {
        "app": "VozAtiva AI Karaokê API",
        "message": "Frontend ainda não compilado em frontend/dist. Execute npm run build na pasta frontend.",
    }
