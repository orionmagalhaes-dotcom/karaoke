"""Pure-genre artist-discography catalog importer (Deezer) + LRCLIB synced lyrics enricher + static JSON export."""

from __future__ import annotations

import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import requests

from backend.config import BASE_DIR, STORAGE_DIR, USER_AGENT
from backend.database import db_session, utc_now_iso
from backend.textnorm import make_song_norm_key, normalize_key

logger = logging.getLogger("vozativa.importer")

IMPORT_META_PATH = STORAGE_DIR / "catalog_import.json"
DEFAULT_STATIC_CATALOG_PATH = BASE_DIR / "frontend" / "public" / "data" / "catalog.json"

_IMPORT_LOCK = threading.Lock()
_IMPORT_STARTED = False
_LYRICS_STARTED = False

ARTISTS_BY_GENRE: dict[str, list[str]] = {
    "Sertanejo": [
        "Marília Mendonça", "Jorge & Mateus", "Henrique & Juliano", "Gusttavo Lima",
        "Zé Neto & Cristiano", "Maiara & Maraisa", "Luan Santana", "Ana Castela",
        "Bruno & Marrone", "Simone Mendes", "Matheus & Kauan", "Cristiano Araújo",
        "Murilo Huff", "Lauana Prado", "Guilherme & Benuto", "Israel & Rodolffo",
        "Marcos & Belutti", "Hugo & Guilherme", "Gustavo Mioto", "Diego & Victor Hugo",
        "Michel Teló", "Naiara Azevedo", "Felipe Araújo", "Yasmin Santos",
    ],
    "Sertanejo Raiz": [
        "Chitãozinho & Xororó", "Zezé Di Camargo & Luciano", "Leandro & Leonardo", "Leonardo",
        "Milionário & José Rico", "Matogrosso & Mathias", "João Paulo & Daniel", "Daniel",
        "Trio Parada Dura", "Gian & Giovani", "Rionegro & Solimões", "Sérgio Reis",
        "Almir Sater", "Roberta Miranda", "Chrystian & Ralf", "Eduardo Costa", "Cezar & Paulinho",
    ],
    "Pagode": [
        "Raça Negra", "Exaltasamba", "Thiaguinho", "Péricles", "Sorriso Maroto", "Ferrugem",
        "Grupo Revelação", "Grupo Menos É Mais", "Turma do Pagode", "Belo", "Alexandre Pires",
        "Só Pra Contrariar", "Pixote", "Dilsinho", "Mumuzinho", "Os Travessos", "Molejo",
        "Art Popular", "Jeito Moleque",
    ],
    "Samba": [
        "Zeca Pagodinho", "Alcione", "Beth Carvalho", "Jorge Aragão", "Fundo de Quintal",
        "Cartola", "Martinho da Vila", "Diogo Nogueira", "Maria Rita", "Clara Nunes",
        "Adoniran Barbosa", "Paulinho da Viola", "Arlindo Cruz", "Demônios da Garoa",
    ],
    "MPB": [
        "Djavan", "Caetano Veloso", "Gilberto Gil", "Marisa Monte", "Elis Regina",
        "Chico Buarque", "Milton Nascimento", "Maria Bethânia", "Gal Costa", "Tim Maia",
        "Jorge Ben Jor", "Alceu Valença", "Zé Ramalho", "Fagner", "Seu Jorge",
        "Vanessa da Mata", "Tribalistas", "Ana Carolina", "Nando Reis", "Cássia Eller",
        "Ney Matogrosso", "Belchior", "Ana Vilela",
    ],
    "Bossa Nova": [
        "Tom Jobim", "João Gilberto", "Vinicius de Moraes", "Toquinho", "Nara Leão",
        "Marcos Valle", "Maysa", "Bebel Gilberto", "Roberto Menescal",
    ],
    "Rock Nacional": [
        "Legião Urbana", "Charlie Brown Jr.", "Capital Inicial", "Os Paralamas do Sucesso",
        "Skank", "Jota Quest", "Titãs", "Barão Vermelho", "Cazuza", "Raul Seixas",
        "Engenheiros do Hawaii", "RPM", "Kid Abelha", "Lulu Santos", "Pitty", "O Rappa",
        "Raimundos", "CPM 22", "NX Zero", "Detonautas", "Los Hermanos", "Mamonas Assassinas",
        "Biquini Cavadão",
    ],
    "Pop Brasil": [
        "Anitta", "Luísa Sonza", "IZA", "Jão", "Pabllo Vittar", "Gloria Groove", "Ludmilla",
        "Melim", "ANAVITÓRIA", "Vitor Kley", "Lagum", "Sandy & Junior", "Rouge",
        "Kelly Key", "Marina Sena", "Duda Beat", "Liniker",
    ],
    "Funk Brasil": [
        "Pedro Sampaio", "MC Kevinho", "Kevin o Chris", "Dennis DJ", "MC Livinho",
        "MC Hariel", "MC Ryan SP", "MC Don Juan", "MC Marcinho", "Claudinho & Buchecha",
        "Bonde do Tigrão", "MC Guimê", "MC IG", "MC PH", "MC Cabelinho", "Lexa", "Pocah",
        "MC Daleste",
    ],
    "Forró & Piseiro": [
        "Wesley Safadão", "Aviões do Forró", "Calcinha Preta", "Mastruz com Leite",
        "Falamansa", "Luiz Gonzaga", "Dominguinhos", "João Gomes", "Zé Vaqueiro",
        "Xand Avião", "Os Barões da Pisadinha", "NATTAN", "Mari Fernandez",
        "Tarcísio do Acordeon", "Vitor Fernandes", "Limão com Mel", "Magníficos",
        "Felipe Amorim", "Léo Foguete", "Matheus Fernandes", "Eric Land", "Solange Almeida",
    ],
    "Axé & Carnaval": [
        "Ivete Sangalo", "Chiclete com Banana", "Asa de Águia", "Banda Eva", "É o Tchan",
        "Olodum", "Daniela Mercury", "Ara Ketu", "Harmonia do Samba", "Léo Santana",
        "Psirico", "Bell Marques", "Timbalada", "Claudia Leitte", "Babado Novo",
    ],
    "Brega & Arrocha": [
        "Reginaldo Rossi", "Pablo", "Tayrone", "Silvanno Salles", "Nadson O Ferinha",
        "Tierry", "Unha Pintada", "Waldick Soriano", "Odair José", "Banda Calypso",
        "Joelma", "Amado Batista", "Zezo",
    ],
    "Gospel": [
        "Aline Barros", "Fernandinho", "Gabriela Rocha", "Anderson Freire", "Bruna Karla",
        "Diante do Trono", "Casa Worship", "Morada", "Isadora Pompeo", "Midian Lima",
        "Maria Marçal", "Thalles Roberto", "Kleber Lucas", "Preto no Branco",
        "Ministério Zoe", "Cassiane", "Damares",
    ],
    "Românticas": [
        "Roberto Carlos", "Fábio Jr.", "Roupa Nova", "José Augusto", "Peninha",
        "Guilherme Arantes", "Whitney Houston", "Celine Dion", "Mariah Carey",
        "Bryan Adams", "Air Supply", "Lionel Richie", "Elton John", "Phil Collins",
        "Adele", "Frank Sinatra", "John Lennon",
    ],
    "Pop Internacional": [
        "Michael Jackson", "Madonna", "Lady Gaga", "Bruno Mars", "Taylor Swift",
        "Ed Sheeran", "Justin Bieber", "Dua Lipa", "Rihanna", "Beyoncé", "Katy Perry",
        "Ariana Grande", "The Weeknd", "Billie Eilish", "Britney Spears",
        "Backstreet Boys", "Maroon 5", "Harry Styles", "Miley Cyrus", "Sia",
        "Shawn Mendes", "Camila Cabello", "Sam Smith",
    ],
    "Rock Internacional": [
        "Queen", "The Beatles", "Bon Jovi", "Guns N' Roses", "AC/DC", "Nirvana",
        "Linkin Park", "Red Hot Chili Peppers", "Aerosmith", "Metallica", "U2", "Oasis",
        "Coldplay", "Journey", "Scorpions", "Pink Floyd", "Led Zeppelin",
        "The Rolling Stones", "Foo Fighters", "Green Day", "Evanescence",
        "System of a Down", "Imagine Dragons", "A-ha", "Roxette", "Cyndi Lauper",
    ],
    "Hip-Hop & R&B": [
        "Eminem", "Racionais MC's", "Hungria Hip Hop", "Matuê", "Filipe Ret", "Projota",
        "Criolo", "Emicida", "Marcelo D2", "Gabriel O Pensador", "Drake", "50 Cent",
        "Snoop Dogg", "Alicia Keys", "Usher", "Chris Brown", "Ne-Yo",
        "Black Eyed Peas", "Post Malone",
    ],
    "Latina": [
        "Shakira", "Bad Bunny", "Karol G", "Luis Fonsi", "Daddy Yankee",
        "Enrique Iglesias", "Maluma", "J Balvin", "Ricky Martin", "RBD", "Maná",
        "Alejandro Sanz", "Romeo Santos",
    ],
    "Infantil & Disney": [
        "Mundo Bita", "Galinha Pintadinha", "Turma do Balão Mágico", "Xuxa",
        "Palavra Cantada", "Trem da Alegria",
    ],
}

# Build fast lowercase artist->genre map
_ARTIST_GENRE_MAP: dict[str, str] = {}
for _g, _arts in ARTISTS_BY_GENRE.items():
    for _a in _arts:
        _ARTIST_GENRE_MAP[normalize_key(_a)] = _g


def infer_genre_for_artist(artist_name: str) -> str:
    """Infer pure genre from curated artist map, falling back cleanly."""
    nk = normalize_key(artist_name)
    if nk in _ARTIST_GENRE_MAP:
        return _ARTIST_GENRE_MAP[nk]
    for k, g in _ARTIST_GENRE_MAP.items():
        if k and (k in nk or nk in k):
            return g
    return ""


def _fetch_artist_top_tracks(artist_name: str, genre_tag: str) -> list[dict[str, Any]]:
    """Query Deezer official artist search + /artist/{id}/top?limit=35 for pure discography tracks."""
    headers = {"User-Agent": USER_AGENT}
    target_norm = normalize_key(artist_name)
    try:
        r = requests.get(
            "https://api.deezer.com/search/artist",
            params={"q": artist_name, "limit": 5},
            headers=headers,
            timeout=10,
        )
        if not r.ok:
            return []
        candidates = r.json().get("data", [])
        if not candidates:
            return []

        chosen = None
        for c in candidates:
            cn = normalize_key(c.get("name", ""))
            if cn == target_norm:
                chosen = c
                break
        if chosen is None:
            for c in candidates:
                cn = normalize_key(c.get("name", ""))
                if target_norm in cn or cn in target_norm:
                    chosen = c
                    break
        if chosen is None:
            chosen = candidates[0]

        aid = chosen["id"]
        chosen_norm = normalize_key(chosen.get("name", ""))
        time.sleep(0.06)

        tr = requests.get(
            f"https://api.deezer.com/artist/{aid}/top",
            params={"limit": 35},
            headers=headers,
            timeout=10,
        )
        if not tr.ok:
            return []

        items: list[dict[str, Any]] = []
        for t in tr.json().get("data", []):
            title = (t.get("title") or "").strip()
            tr_artist = (t.get("artist", {}).get("name") or chosen.get("name") or artist_name).strip()
            dur = float(t.get("duration") or 0)
            if not title or not tr_artist or dur < 45 or dur > 720:
                continue
            tr_norm = normalize_key(tr_artist)
            # Keep only tracks where the primary artist matches our curated artist
            if target_norm not in tr_norm and tr_norm not in target_norm and chosen_norm not in tr_norm:
                continue
            nk = make_song_norm_key(title, tr_artist)
            if not nk or nk == "|":
                continue
            cover = (
                t.get("album", {}).get("cover_big")
                or t.get("album", {}).get("cover_xl")
                or t.get("album", {}).get("cover_medium")
                or ""
            )
            items.append(
                {
                    "deezer_id": t.get("id"),
                    "title": title,
                    "artist": tr_artist,
                    "album": t.get("album", {}).get("title") or "",
                    "duration_sec": dur,
                    "cover_url": cover,
                    "preview_url": t.get("preview") or "",
                    "popularity": int(t.get("rank") or 400_000),
                    "genre_tag": genre_tag,
                    "norm_key": nk,
                }
            )
        return items
    except Exception as exc:
        logger.warning("Deezer artist fetch error (%s): %s", artist_name, exc)
        return []


def _upsert_batch(records: list[dict[str, Any]], force_genre: bool = True) -> int:
    """Batch-insert new songs and update genre_tag, preview_url, popularity on matches."""
    if not records:
        return 0
    now = utc_now_iso()
    inserted = 0
    with db_session() as conn:
        for i in range(0, len(records), 300):
            chunk = records[i : i + 300]
            before = conn.total_changes
            conn.executemany(
                "INSERT OR IGNORE INTO songs "
                "(deezer_id, title, artist, album, duration_sec, cover_url, preview_url, popularity, genre_tag, norm_key, status, source_type, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'catalog', 'youtube', ?)",
                [
                    (
                        r.get("deezer_id"),
                        r["title"][:180],
                        r["artist"][:150],
                        r.get("album", "")[:150],
                        float(r.get("duration_sec") or 0),
                        r.get("cover_url", ""),
                        r.get("preview_url", ""),
                        int(r.get("popularity") or 0),
                        r.get("genre_tag", ""),
                        r["norm_key"],
                        now,
                    )
                    for r in chunk
                ],
            )
            inserted += conn.total_changes - before

            if force_genre:
                conn.executemany(
                    "UPDATE songs SET "
                    "popularity = MAX(popularity, ?), "
                    "deezer_id = COALESCE(deezer_id, ?), "
                    "cover_url = CASE WHEN cover_url = '' THEN ? ELSE cover_url END, "
                    "preview_url = CASE WHEN ? != '' THEN ? ELSE preview_url END, "
                    "genre_tag = ? "
                    "WHERE norm_key = ?",
                    [
                        (
                            int(r.get("popularity") or 0),
                            r.get("deezer_id"),
                            r.get("cover_url", ""),
                            r.get("preview_url", ""),
                            r.get("preview_url", ""),
                            r.get("genre_tag", ""),
                            r["norm_key"],
                        )
                        for r in chunk
                    ],
                )
    return inserted


def export_static_catalog_json(
    output_path: Path = DEFAULT_STATIC_CATALOG_PATH,
    per_genre_limit: int = 100000,
) -> int:
    """Export the full pure-genre catalog to frontend/public/data/catalog.json for Cloudflare Pages.

    The per-genre limit only exists to cap the file size; it is set high enough by default
    so every catalog song is exported and nothing is left out of the cloud build.
    """
    exported: list[dict[str, Any]] = []
    seen_ids: set[int] = set()

    with db_session() as conn:
        # Always include ready songs first
        ready_rows = conn.execute(
            "SELECT id, title, artist, album, duration_sec, cover_url, genre_tag, popularity, preview_url "
            "FROM songs WHERE status = 'ready' AND source_type != 'synth' ORDER BY popularity DESC"
        ).fetchall()
        for r in ready_rows:
            d = dict(r)
            seen_ids.add(d["id"])
            exported.append(d)

        for genre in ARTISTS_BY_GENRE.keys():
            rows = conn.execute(
                "SELECT id, title, artist, album, duration_sec, cover_url, genre_tag, popularity, preview_url "
                "FROM songs WHERE genre_tag = ? ORDER BY popularity DESC LIMIT ?",
                (genre, int(per_genre_limit)),
            ).fetchall()
            for r in rows:
                d = dict(r)
                if d["id"] not in seen_ids:
                    seen_ids.add(d["id"])
                    exported.append(d)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(exported, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    logger.info("Exported %d pure-genre songs to %s", len(exported), output_path)
    return len(exported)


def rebuild_clean_catalog(export_json_path: Optional[Path] = DEFAULT_STATIC_CATALOG_PATH) -> dict[str, Any]:
    """
    Purge polluted playlist-scraped catalog rows, re-tag existing ready/performed tracks
    to their true genre, import ~5,500+ pure-genre tracks via artist discographies,
    and export static catalog JSON for Cloudflare Pages.
    """
    with _IMPORT_LOCK:
        # 1. Clean polluted unplayed catalog rows (preserve ready, processing, or tracks referenced by performances)
        with db_session() as conn:
            conn.execute(
                "DELETE FROM songs WHERE status IN ('catalog', 'error') "
                "AND id NOT IN (SELECT DISTINCT song_id FROM performances)"
            )
            # Re-classify remaining rows (ready/performed) cleanly by artist
            rem_rows = conn.execute("SELECT id, title, artist, genre_tag, source_type FROM songs").fetchall()
            for r in rem_rows:
                inferred = infer_genre_for_artist(r["artist"])
                if inferred:
                    conn.execute("UPDATE songs SET genre_tag = ? WHERE id = ?", (inferred, r["id"]))
                elif r["genre_tag"] in ("Top Brasil", "Top Global", "Clássicos Karaokê", ""):
                    if r["source_type"] == "synth":
                        conn.execute("UPDATE songs SET genre_tag = 'Treino IA' WHERE id = ?", (r["id"],))
                    else:
                        conn.execute("UPDATE songs SET genre_tag = 'Pop Internacional' WHERE id = ?", (r["id"],))

        # 2. Fetch official top tracks per curated artist in parallel
        tasks: list[tuple[str, str]] = [
            (artist, genre)
            for genre, artists in ARTISTS_BY_GENRE.items()
            for artist in artists
        ]
        with ThreadPoolExecutor(max_workers=6) as pool:
            batches = list(pool.map(lambda p: _fetch_artist_top_tracks(p[0], p[1]), tasks))

        seen: dict[str, dict[str, Any]] = {}
        for batch in batches:
            for item in batch:
                nk = item["norm_key"]
                # Keep first curated genre assignment or higher popularity if same genre
                if nk not in seen:
                    seen[nk] = item

        records = list(seen.values())
        inserted = _upsert_batch(records, force_genre=True)

        with db_session() as conn:
            total = int(conn.execute("SELECT COUNT(*) FROM songs").fetchone()[0])

        exported_count = export_static_catalog_json(export_json_path) if export_json_path else 0

        meta = {
            "last_import": utc_now_iso(),
            "schema": "pure_artist_v2",
            "fetched_unique": len(records),
            "newly_inserted": inserted,
            "total_songs": total,
            "exported_static": exported_count,
        }
        IMPORT_META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        logger.info("Clean catalog rebuild complete: %s", meta)
        return meta


def run_catalog_import(target_min: int = 4000) -> dict[str, Any]:
    """Alias calling rebuild_clean_catalog for compatibility."""
    return rebuild_clean_catalog(DEFAULT_STATIC_CATALOG_PATH)


def start_catalog_import_background() -> None:
    """Launch background catalog import if DB lacks pure_artist_v2 import or is stale (> 7 days)."""
    global _IMPORT_STARTED
    if _IMPORT_STARTED:
        return
    _IMPORT_STARTED = True

    with db_session() as conn:
        count = int(conn.execute("SELECT COUNT(*) FROM songs").fetchone()[0])

    needs_rebuild = True
    if IMPORT_META_PATH.exists() and count >= 3000:
        try:
            meta = json.loads(IMPORT_META_PATH.read_text(encoding="utf-8"))
            dt = datetime.fromisoformat(meta["last_import"])
            if meta.get("schema") == "pure_artist_v2" and (datetime.now(timezone.utc) - dt < timedelta(days=7)):
                needs_rebuild = False
        except Exception:
            needs_rebuild = True

    if not needs_rebuild:
        return

    threading.Thread(
        target=rebuild_clean_catalog,
        args=(DEFAULT_STATIC_CATALOG_PATH,),
        daemon=True,
        name="catalog-importer",
    ).start()


def _fetch_lrclib_for_row(row_dict: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    sid = int(row_dict["id"])
    title = row_dict["title"]
    artist = row_dict["artist"]
    dur = float(row_dict.get("duration_sec") or 0)
    headers = {"User-Agent": USER_AGENT}

    try:
        params: dict[str, Any] = {"track_name": title, "artist_name": artist}
        if dur > 10:
            params["duration"] = int(round(dur))
        r = requests.get("https://lrclib.net/api/get", params=params, headers=headers, timeout=8)
        if r.ok:
            d = r.json()
            if d.get("syncedLyrics") or d.get("plainLyrics"):
                return sid, {
                    "lrclib_id": d.get("id"),
                    "synced_lyrics": d.get("syncedLyrics") or "",
                    "plain_lyrics": d.get("plainLyrics") or "",
                }
    except Exception:
        pass

    try:
        r = requests.get(
            "https://lrclib.net/api/search",
            params={"q": f"{title} {artist}"},
            headers=headers,
            timeout=8,
        )
        if r.ok:
            items = r.json()
            if isinstance(items, list) and items:
                synced = [
                    x for x in items
                    if x.get("syncedLyrics")
                    and (dur <= 10 or abs(float(x.get("duration") or 0) - dur) <= 20)
                ]
                pick = synced[0] if synced else next((x for x in items if x.get("syncedLyrics")), items[0])
                return sid, {
                    "lrclib_id": pick.get("id"),
                    "synced_lyrics": pick.get("syncedLyrics") or "",
                    "plain_lyrics": pick.get("plainLyrics") or "",
                }
    except Exception:
        pass

    return sid, {"lrclib_id": None, "synced_lyrics": "", "plain_lyrics": ""}


def enrich_lyrics_batch(limit: int = 80) -> int:
    """Fetch LRCLIB synced lyrics for up to `limit` un-checked popular songs."""
    with db_session() as conn:
        rows = conn.execute(
            "SELECT id, title, artist, duration_sec FROM songs "
            "WHERE lyrics_checked = 0 AND synced_lyrics = '' "
            "ORDER BY CASE status WHEN 'ready' THEN 0 ELSE 1 END, popularity DESC LIMIT ?",
            (int(limit),),
        ).fetchall()

    if not rows:
        return 0

    dicts = [dict(r) for r in rows]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_fetch_lrclib_for_row, dicts))

    synced_hits = 0
    with db_session() as conn:
        for sid, res in results:
            if res["synced_lyrics"]:
                synced_hits += 1
            conn.execute(
                "UPDATE songs SET "
                "lrclib_id = COALESCE(lrclib_id, ?), "
                "synced_lyrics = CASE WHEN synced_lyrics = '' THEN ? ELSE synced_lyrics END, "
                "plain_lyrics = CASE WHEN plain_lyrics = '' THEN ? ELSE plain_lyrics END, "
                "lyrics_checked = 1 WHERE id = ?",
                (res["lrclib_id"], res["synced_lyrics"], res["plain_lyrics"], sid),
            )
    return synced_hits


def _lyrics_enricher_loop() -> None:
    while True:
        try:
            with db_session() as conn:
                pending = conn.execute(
                    "SELECT COUNT(*) FROM songs WHERE lyrics_checked = 0 AND synced_lyrics = ''"
                ).fetchone()[0]
            if pending > 0:
                enrich_lyrics_batch(limit=40)
                time.sleep(2.0)
            else:
                time.sleep(300.0)
        except Exception as exc:
            logger.warning("Lyrics enricher loop error: %s", exc)
            time.sleep(15.0)


def start_lyrics_enricher() -> None:
    """Start the background daemon thread enriching LRCLIB synced lyrics."""
    global _LYRICS_STARTED
    if _LYRICS_STARTED:
        return
    _LYRICS_STARTED = True
    threading.Thread(
        target=_lyrics_enricher_loop,
        daemon=True,
        name="lyrics-enricher",
    ).start()
