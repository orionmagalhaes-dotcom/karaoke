"""4-Pillar AI Singing Analysis: Pitch (Afinada), Rhythm (Ritmada), Excitement (Empolgação), and Lyrics (Letra)."""

from __future__ import annotations

import json
import logging
import re
import subprocess
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Optional

import numpy as np

from backend.audio_separator import extract_pitch_and_onsets
from backend.catalog import get_whisper_model
from backend.config import RECORDINGS_DIR
from backend.database import db_session, utc_now_iso
from backend.ml_model import FEATURE_NAMES, predict_scores

logger = logging.getLogger("vozativa.scoring")

LRC_LINE_RE = re.compile(r"\[(\d{1,2}):(\d{2}(?:\.\d{1,3})?)\]")

PT_STOPWORDS = {
    "que", "nao", "não", "voce", "você", "eu", "meu", "minha", "seu", "sua",
    "com", "por", "para", "pra", "mais", "quando", "amor", "coracao", "coração",
    "uma", "como", "isso", "tudo", "aqui", "onde", "tem", "sem", "mas", "estou",
}
EN_STOPWORDS = {
    "the", "and", "you", "that", "with", "for", "this", "have", "from", "love",
    "your", "when", "what", "will", "just", "know", "like", "never", "been",
}


def parse_lrc_lines(synced_lyrics: str) -> list[dict[str, Any]]:
    """Parse [mm:ss.xx] LRC lines into sorted list of {time, text}."""
    lines: list[dict[str, Any]] = []
    for raw in (synced_lyrics or "").splitlines():
        matches = list(LRC_LINE_RE.finditer(raw))
        if not matches:
            continue
        text = LRC_LINE_RE.sub("", raw).strip()
        if not text:
            continue
        for m in matches:
            mins = int(m.group(1))
            secs = float(m.group(2))
            lines.append({"time": mins * 60.0 + secs, "text": text})
    lines.sort(key=lambda x: x["time"])
    return lines


def infer_lyrics_language(text: str) -> str:
    """Infer 'pt' or 'en' from lyrics vocabulary for Whisper transcription."""
    tokens = set(re.findall(r"[a-zà-ú]+", (text or "").lower()))
    pt_hits = len(tokens & PT_STOPWORDS)
    en_hits = len(tokens & EN_STOPWORDS)
    if en_hits > pt_hits + 1:
        return "en"
    return "pt"


def normalize_words(text: str) -> list[str]:
    """Strip accents/punctuation and split into normalized lowercase words."""
    clean = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode("ascii")
    clean = re.sub(r"[^a-zA-Z0-9\s]", " ", clean.lower())
    return [w for w in clean.split() if w]


def _char_trigrams(text: str) -> set[str]:
    s = f" {re.sub(r'[^a-z0-9]', '', text)} "
    if len(s) < 3:
        return {s}
    return {s[i : i + 3] for i in range(len(s) - 2)}


def compare_lyrics(expected_text: str, transcript_text: str) -> dict[str, Any]:
    """Compare recognized Whisper transcript against expected lyrics."""
    exp_words = normalize_words(expected_text)
    got_words = normalize_words(transcript_text)

    if not exp_words:
        # Instrumental / no lyrics provided: judge by vocal articulation presence
        has_speech = len(got_words) > 0
        return {
            "word_recall": 0.78 if has_speech else 0.40,
            "sequence_sim": 0.75 if has_speech else 0.40,
            "char_ngrams_f1": 0.78 if has_speech else 0.40,
            "word_diff": [],
        }

    if not got_words:
        return {
            "word_recall": 0.0,
            "sequence_sim": 0.0,
            "char_ngrams_f1": 0.0,
            "word_diff": [{"word": w, "matched": False} for w in expected_text.split() if w.strip()],
        }

    # Order-aware greedy window + fuzzy match so slight singing elongations still count
    used_indices: set[int] = set()
    matched_count = 0
    word_diff: list[dict[str, Any]] = []
    raw_display_words = [w for w in expected_text.split() if w.strip()]

    for idx_disp, disp_w in enumerate(raw_display_words):
        norm_list = normalize_words(disp_w)
        if not norm_list:
            continue
        target = norm_list[0]
        best_j = -1
        best_sim = 0.0
        for j, gw in enumerate(got_words):
            if j in used_indices:
                continue
            if gw == target:
                best_j = j
                best_sim = 1.0
                break
            sim = SequenceMatcher(None, target, gw).ratio()
            if sim > best_sim:
                best_sim = sim
                best_j = j
        is_hit = best_sim >= 0.75 and best_j >= 0
        if is_hit:
            used_indices.add(best_j)
            matched_count += 1
        word_diff.append({"word": disp_w, "matched": is_hit})

    total_exp = max(1, len(word_diff))
    word_recall = float(matched_count / total_exp)
    sequence_sim = float(SequenceMatcher(None, exp_words, got_words).ratio())

    exp_tri = _char_trigrams(" ".join(exp_words))
    got_tri = _char_trigrams(" ".join(got_words))
    inter = len(exp_tri & got_tri)
    char_f1 = (2.0 * inter / max(1, len(exp_tri) + len(got_tri)))

    return {
        "word_recall": float(np.clip(word_recall, 0.0, 1.0)),
        "sequence_sim": float(np.clip(sequence_sim, 0.0, 1.0)),
        "char_ngrams_f1": float(np.clip(char_f1, 0.0, 1.0)),
        "word_diff": word_diff[:120],
    }


def _convert_mic_recording(raw_path: Path, out_22k: Path, out_16k: Path, out_44k_clean: Path) -> np.ndarray:
    """Convert uploaded mic recording to 22kHz float32, 16kHz Whisper WAV, and cleaned 44.1kHz WAV."""
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(raw_path),
            "-af", "highpass=f=75,lowpass=f=11000",
            "-ac", "1", "-ar", "16000", str(out_16k),
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(raw_path),
            "-af", "highpass=f=75,acompressor=threshold=-20dB:ratio=3:attack=10:release=100,aecho=0.8:0.88:38:0.16",
            "-ac", "2", "-ar", "44100", str(out_44k_clean),
        ],
        check=True,
        capture_output=True,
    )
    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-i", str(raw_path),
            "-af", "highpass=f=75",
            "-f", "f32le", "-ac", "1", "-ar", "22050", "-",
        ],
        check=True,
        capture_output=True,
    )
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _create_performance_mix(
    instrumental_path: Path,
    vocal_clean_44k: Path,
    start_sec: float,
    end_sec: float,
    output_mix_mp3: Path,
) -> bool:
    """Mix cleaned user vocal onto the corresponding instrumental slice."""
    try:
        clip_start = max(0.0, float(start_sec))
        clip_dur = max(4.0, float(end_sec - start_sec) + 1.5)
        subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-ss", f"{clip_start:.3f}", "-t", f"{clip_dur:.3f}", "-i", str(instrumental_path),
                "-i", str(vocal_clean_44k),
                "-filter_complex",
                "[0:a]volume=0.72[inst];[1:a]volume=1.15[voc];[inst][voc]amix=inputs=2:duration=longest:normalize=0,alimiter=limit=0.95[out]",
                "-map", "[out]",
                "-c:a", "libmp3lame", "-b:a", "192k",
                str(output_mix_mp3),
            ],
            check=True,
            capture_output=True,
        )
        return output_mix_mp3.exists() and output_mix_mp3.stat().st_size > 1024
    except Exception as exc:
        logger.warning("Could not create mix MP3: %s", exc)
        return False


def _generate_coaching_tips(
    scores: dict[str, Any],
    metrics: dict[str, Any],
    missed_words: list[str],
    user_prev_avg: Optional[dict[str, float]],
) -> list[str]:
    """Produce specific, actionable Portuguese vocal coaching tips."""
    tips: list[str] = []

    if scores["pitch_score"] < 7.5:
        bias = metrics.get("median_signed_cents", 0.0)
        if bias > 35:
            tips.append(
                f"Afinação: sua voz ficou em média +{bias:.0f} cents acima da melodia. "
                "Relaxe a laringe e mire um pouco mais grave nas notas sustentadas."
            )
        elif bias < -35:
            tips.append(
                f"Afinação: sua voz ficou em média {bias:.0f} cents abaixo do tom. "
                "Aumente o apoio diafragmático para sustentar o brilho das notas."
            )
        else:
            tips.append(
                "Afinação: pratique no Treinador de Afinação na aba 'IA & Evolução' "
                "com a guia vocal em 20% antes de cantar no instrumental puro."
            )
    else:
        tips.append("Ótima afinação! Sua voz acompanhou os intervalos da melodia com firmeza.")

    if scores["rhythm_score"] < 7.5:
        lag_ms = metrics.get("lag_ms", 0)
        tips.append(
            f"Ritmo: houve pequena oscilação nas entradas dos versos (ajuste de {lag_ms:+d} ms). "
            "Observe a barra de contagem antes de cada frase na tela."
        )
    else:
        tips.append("Excelente pulso rítmico! Você entrou e encerrou as frases no tempo certo.")

    if scores["energy_score"] < 7.2:
        tips.append(
            "Empolgação: tente variar mais a dinâmica entre versos suaves e refrões intensos, "
            "projetando a voz a cerca de 15 cm do microfone."
        )
    else:
        tips.append("Presença vocal marcante! Boa projeção e variação dinâmica na interpretação.")

    if scores["lyrics_score"] < 7.5 and missed_words:
        sample = ", ".join(f"'{w}'" for w in missed_words[:4])
        tips.append(
            f"Dicção e Letra: articule melhor as consoantes finais — palavras como {sample} "
            "não ficaram claras para a IA."
        )

    if user_prev_avg and user_prev_avg.get("count", 0) >= 1:
        delta = scores["overall_score"] - user_prev_avg["overall"]
        if delta >= 0.3:
            tips.append(
                f"Evolução: você subiu +{delta:.1f} ponto(s) em relação à sua média anterior ({user_prev_avg['overall']:.1f})!"
            )
        elif delta <= -0.3:
            tips.append(
                f"Comparação: sua média histórica é {user_prev_avg['overall']:.1f}. "
                "Aqueça a voz por 2 minutos na aba IA & Evolução para bater seu recorde."
            )

    return tips[:5]


def evaluate_singing_performance(
    user_id: int,
    song_id: int,
    audio_bytes: bytes,
    filename: str,
    start_sec: float = 0.0,
    end_sec: Optional[float] = None,
    is_public: bool = True,
) -> dict[str, Any]:
    """Analyze mic recording against reference song vocals & lyrics and persist performance."""
    with db_session() as conn:
        song_row = conn.execute("SELECT * FROM songs WHERE id = ?", (song_id,)).fetchone()
        if not song_row:
            raise ValueError("Música não encontrada.")
        song = dict(song_row)
        if song["status"] != "ready":
            raise ValueError("Esta música ainda não teve o instrumental preparado pela IA.")

        prev_row = conn.execute(
            "SELECT COUNT(*) AS cnt, AVG(overall_score) AS avg_o, AVG(pitch_score) AS avg_p, "
            "AVG(rhythm_score) AS avg_r, AVG(energy_score) AS avg_e, AVG(lyrics_score) AS avg_l "
            "FROM performances WHERE user_id = ?",
            (user_id,),
        ).fetchone()
        user_prev_avg = (
            {
                "count": int(prev_row["cnt"]),
                "overall": float(prev_row["avg_o"] or 0),
            }
            if prev_row and prev_row["cnt"] > 0
            else None
        )

    # Create temporary performance id after saving files into recording dir
    with db_session() as conn:
        cur = conn.execute(
            "INSERT INTO performances (user_id, song_id, overall_score, pitch_score, rhythm_score, energy_score, lyrics_score, start_sec, end_sec, is_public, created_at) "
            "VALUES (?, ?, 0, 0, 0, 0, 0, ?, ?, ?, ?)",
            (user_id, song_id, float(start_sec), float(end_sec or start_sec), 1 if is_public else 0, utc_now_iso()),
        )
        perf_id = int(cur.lastrowid)

    rec_dir = RECORDINGS_DIR / str(perf_id)
    rec_dir.mkdir(parents=True, exist_ok=True)
    ext = Path(filename or "mic.webm").suffix or ".webm"
    raw_path = rec_dir / f"vocal_raw{ext}"
    raw_path.write_bytes(audio_bytes)

    wav_16k = rec_dir / "vocal_16k.wav"
    wav_44k = rec_dir / "vocal_clean.wav"
    mix_mp3 = rec_dir / "mix.mp3"

    try:
        user_mono_22k = _convert_mic_recording(raw_path, rec_dir / "vocal_22k.wav", wav_16k, wav_44k)
    except Exception as exc:
        raise RuntimeError(f"Falha ao decodificar gravação do microfone: {exc}") from exc

    rec_duration = len(user_mono_22k) / 22050.0
    if rec_duration < 2.0:
        raise ValueError("Gravação muito curta. Cante por pelo menos alguns segundos antes de finalizar.")

    actual_start = max(0.0, float(start_sec))
    actual_end = float(end_sec) if (end_sec is not None and end_sec > actual_start + 1.0) else (actual_start + rec_duration)

    # Extract user acoustic features at 50 Hz (hop 20 ms)
    user_feats = extract_pitch_and_onsets(user_mono_22k, sr=22050, hop_sec=0.02)

    # Load song reference features
    ref_path = Path(song["ref_features_path"])
    ref_data = json.loads(ref_path.read_text(encoding="utf-8"))
    ref_mode = ref_data.get("mode", "vocal_f0")
    hop = float(ref_data.get("hop_sec", 0.02))
    ref_f0_full = np.asarray(ref_data.get("f0_hz") or [], dtype=np.float32)
    ref_rms_full = np.asarray(ref_data["rms_norm"], dtype=np.float32)
    ref_onset_full = np.asarray(ref_data["onset_env"], dtype=np.float32)

    n_ref_total = len(ref_rms_full)
    s_idx = max(0, int(round(actual_start / hop)))
    n_u = len(user_feats["f0_hz"])
    e_idx = min(n_ref_total, s_idx + n_u)
    if e_idx <= s_idx + 10:
        # Wrap/repeat if recording extended slightly past song duration
        s_idx = 0
        e_idx = min(n_ref_total, n_u)

    n_cmp = min(n_u, e_idx - s_idx)
    u_f0 = user_feats["f0_hz"][:n_cmp]
    u_voiced = user_feats["voiced"][:n_cmp]
    u_clarity = user_feats["clarity"][:n_cmp]
    u_rms = user_feats["rms"][:n_cmp]
    u_rms_norm = user_feats["rms_norm"][:n_cmp]
    u_onset = user_feats["onset_env"][:n_cmp]

    has_ref_f0 = ref_mode == "vocal_f0" and len(ref_f0_full) >= s_idx + n_cmp
    r_f0 = ref_f0_full[s_idx : s_idx + n_cmp] if has_ref_f0 else np.zeros(n_cmp, dtype=np.float32)
    r_voiced = (r_f0 > 40.0) if has_ref_f0 else (ref_rms_full[s_idx : s_idx + n_cmp] > 0.12)
    r_rms_norm = ref_rms_full[s_idx : s_idx + n_cmp]
    r_onset = ref_onset_full[s_idx : s_idx + n_cmp]

    # Estimate optimal latency offset in [-15, +15] frames (+/- 300 ms) using onset + RMS xcorr
    best_lag = 0
    best_corr = -1.0
    if n_cmp > 40:
        u_sig = 0.6 * u_onset + 0.4 * u_rms_norm
        r_sig = 0.6 * r_onset + 0.4 * r_rms_norm
        u_z = u_sig - np.mean(u_sig)
        r_z = r_sig - np.mean(r_sig)
        denom_base = float(np.linalg.norm(u_z) * np.linalg.norm(r_z))
        if denom_base > 1e-6:
            for lag in range(-15, 16):
                if lag < 0:
                    ua, ra = u_z[-lag:], r_z[: n_cmp + lag]
                elif lag > 0:
                    ua, ra = u_z[: n_cmp - lag], r_z[lag:]
                else:
                    ua, ra = u_z, r_z
                c = float(np.dot(ua, ra)) / max(1e-6, float(np.linalg.norm(ua) * np.linalg.norm(ra)))
                if c > best_corr:
                    best_corr = c
                    best_lag = lag

    # Shift user arrays by best_lag to align with reference timeline
    if best_lag < 0:
        sh = -best_lag
        u_f0, u_voiced, u_clarity, u_rms, u_rms_norm, u_onset = (
            u_f0[sh:], u_voiced[sh:], u_clarity[sh:], u_rms[sh:], u_rms_norm[sh:], u_onset[sh:]
        )
        r_f0, r_voiced, r_rms_norm, r_onset = (
            r_f0[:-sh], r_voiced[:-sh], r_rms_norm[:-sh], r_onset[:-sh]
        )
    elif best_lag > 0:
        sh = best_lag
        u_f0, u_voiced, u_clarity, u_rms, u_rms_norm, u_onset = (
            u_f0[:-sh], u_voiced[:-sh], u_clarity[:-sh], u_rms[:-sh], u_rms_norm[:-sh], u_onset[:-sh]
        )
        r_f0, r_voiced, r_rms_norm, r_onset = (
            r_f0[sh:], r_voiced[sh:], r_rms_norm[sh:], r_onset[sh:]
        )

    n_al = len(u_f0)
    active_voiced_ratio = float(np.mean(u_voiced)) if n_al > 0 else 0.0

    # --- 1. PITCH FEATURES ---
    # Pitch stability on contiguous user voiced frames
    pitch_stability = 0.4
    if np.sum(u_voiced) >= 6:
        u_m = np.where(u_voiced, 69.0 + 12.0 * np.log2(np.maximum(u_f0, 40.0) / 440.0), np.nan)
        diffs = np.abs(np.diff(u_m))
        valid_d = diffs[~np.isnan(diffs)]
        if len(valid_d) >= 4:
            pitch_stability = float(np.mean(valid_d <= 0.55))  # <= 55 cents frame-to-frame jump

    co_voiced = u_voiced & r_voiced
    contour_corr = 0.4
    if has_ref_f0 and np.sum(co_voiced) >= 5:
        cents_raw = 1200.0 * np.log2(u_f0[co_voiced] / r_f0[co_voiced])
        # Octave-folded cent error in [-600, +600]
        cents_folded = ((cents_raw + 600.0) % 1200.0) - 600.0
        abs_cents = np.abs(cents_folded)
        in_tune_50c = float(np.mean(abs_cents <= 50.0))
        in_tune_100c = float(np.mean(abs_cents <= 100.0))
        in_tune_150c = float(np.mean(abs_cents <= 150.0))
        median_signed_cents = float(np.median(cents_folded))
        pitch_bias_norm = float(np.clip(1.0 - abs(median_signed_cents) / 250.0, 0.0, 1.0))

        # Melodic contour correlation (key-invariant)
        if np.sum(co_voiced) >= 8:
            u_midi_cv = 69.0 + 12.0 * np.log2(np.maximum(u_f0[co_voiced], 40.0) / 440.0)
            r_midi_cv = 69.0 + 12.0 * np.log2(np.maximum(r_f0[co_voiced], 40.0) / 440.0)
            du = np.diff(u_midi_cv)
            dr = np.diff(r_midi_cv)
            mask_d = (np.abs(du) < 7.0) & (np.abs(dr) < 7.0)
            if np.sum(mask_d) >= 5 and np.std(du[mask_d]) > 1e-4 and np.std(dr[mask_d]) > 1e-4:
                corr_val = float(np.corrcoef(du[mask_d], dr[mask_d])[0, 1])
                contour_corr = float(np.clip((corr_val + 0.2) / 1.1, 0.0, 1.0))
    elif not has_ref_f0 and np.sum(u_voiced) >= 5:
        # Chroma-scale mode (for studio karaoke tracks without isolated vocal guide)
        scale_pitches = np.asarray(ref_data.get("scale_pitches") or [0, 2, 4, 5, 7, 9, 11], dtype=np.float32)
        u_midi_v = 69.0 + 12.0 * np.log2(np.maximum(u_f0[u_voiced], 40.0) / 440.0)
        pc_cont = np.mod(u_midi_v, 12.0)
        raw_d = pc_cont[:, None] - scale_pitches[None, :]
        wrapped_d = ((raw_d + 6.0) % 12.0) - 6.0  # signed distance in [-6, +6] semitones
        nearest_idx = np.argmin(np.abs(wrapped_d), axis=1)
        signed_cents = wrapped_d[np.arange(len(pc_cont)), nearest_idx] * 100.0
        abs_scale_cents = np.abs(signed_cents)
        in_tune_50c = float(np.mean(abs_scale_cents <= 35.0))
        in_tune_100c = float(np.mean(abs_scale_cents <= 60.0))
        in_tune_150c = float(np.mean(abs_scale_cents <= 90.0))
        median_signed_cents = float(np.median(signed_cents))
        pitch_bias_norm = float(np.clip(1.0 - abs(median_signed_cents) / 70.0, 0.0, 1.0))
        mean_cl = float(np.mean(u_clarity[u_voiced]))
        contour_corr = float(np.clip(0.55 * pitch_stability + 0.45 * mean_cl, 0.0, 1.0))
    else:
        in_tune_50c = 0.25 if active_voiced_ratio > 0.12 else 0.05
        in_tune_100c = 0.35 if active_voiced_ratio > 0.12 else 0.08
        in_tune_150c = 0.45 if active_voiced_ratio > 0.12 else 0.10
        median_signed_cents = 0.0
        pitch_bias_norm = 0.5

    # --- 2. RHYTHM FEATURES ---
    onset_xcorr = float(np.clip((best_corr + 0.15) / 0.85, 0.0, 1.0)) if best_corr > -0.5 else 0.2
    tp = float(np.sum(u_voiced & r_voiced))
    fp = float(np.sum(u_voiced & (~r_voiced)))
    fn = float(np.sum((~u_voiced) & r_voiced))
    voiced_f1 = (2.0 * tp / max(1.0, 2.0 * tp + fp + fn)) if (tp + fp + fn) > 0 else 0.3

    # Phrase entry timing relative to LRC line timestamps in [actual_start, actual_end]
    lrc_lines = parse_lrc_lines(song.get("synced_lyrics") or "")
    seg_lines = [
        ln for ln in lrc_lines
        if (actual_start - 0.8) <= ln["time"] <= (actual_end - 0.8)
    ]
    phrase_errors = []
    for ln in seg_lines:
        rel_t = max(0.0, ln["time"] - actual_start)
        center_idx = int(round(rel_t / hop))
        lo = max(0, center_idx - 25)
        hi = min(n_al, center_idx + 35)
        if hi > lo and np.any(u_voiced[lo:hi]):
            first_v = lo + int(np.argmax(u_voiced[lo:hi]))
            err_sec = abs((first_v - center_idx) * hop)
            phrase_errors.append(err_sec)
        elif hi > lo:
            phrase_errors.append(0.8)
    if phrase_errors:
        med_err = float(np.median(phrase_errors))
        phrase_entry_acc = float(np.clip(1.0 - med_err / 0.9, 0.0, 1.0))
    else:
        phrase_entry_acc = float(np.clip(0.5 * onset_xcorr + 0.5 * voiced_f1, 0.0, 1.0))

    u_peaks = int(np.sum((u_onset[1:-1] > 0.22) & (u_onset[1:-1] >= u_onset[:-2]) & (u_onset[1:-1] >= u_onset[2:])))
    r_peaks = int(np.sum((r_onset[1:-1] > 0.22) & (r_onset[1:-1] >= r_onset[:-2]) & (r_onset[1:-1] >= r_onset[2:])))
    if r_peaks > 0 or u_peaks > 0:
        syllable_rate_match = float(min(u_peaks, r_peaks) / max(1, max(u_peaks, r_peaks)))
    else:
        syllable_rate_match = 0.5

    # --- 3. EXCITEMENT / ENERGY FEATURES ---
    if np.any(u_voiced):
        active_rms = u_rms[u_voiced]
        noise_floor = min(0.015, float(np.percentile(u_rms, 5)) + 1e-5)
        med_active = float(np.median(active_rms))
        snr_db = float(20.0 * np.log10(max(med_active, 1e-5) / noise_floor))
        abs_db = float(20.0 * np.log10(max(med_active, 1e-5)))
        snr_proj = float(np.clip((snr_db - 4.0) / 22.0, 0.0, 1.0))
        abs_proj = float(np.clip((abs_db + 34.0) / 20.0, 0.0, 1.0))
        rms_projection_norm = max(snr_proj, 0.65 * abs_proj + 0.35 * snr_proj)

        db_vals = 20.0 * np.log10(np.maximum(active_rms, 1e-5))
        dyn_range_db = float(np.percentile(db_vals, 95) - np.percentile(db_vals, 15))
        dynamic_range_norm = float(np.clip(dyn_range_db / 14.0, 0.0, 1.0))

        mean_hnr_norm = float(np.clip(np.mean(u_clarity[u_voiced]), 0.0, 1.0))
        rms_cv = float(np.std(active_rms) / max(np.mean(active_rms), 1e-5))
        expressiveness = float(np.clip(rms_cv / 0.75, 0.0, 1.0))
    else:
        rms_projection_norm = 0.05
        dynamic_range_norm = 0.05
        mean_hnr_norm = 0.1
        expressiveness = 0.05

    dynamic_corr = 0.45
    if n_al > 20 and np.std(u_rms_norm) > 1e-4 and np.std(r_rms_norm) > 1e-4:
        dc = float(np.corrcoef(u_rms_norm, r_rms_norm)[0, 1])
        dynamic_corr = float(np.clip((dc + 0.25) / 1.15, 0.0, 1.0))

    # --- 4. LYRICS / DICTION FEATURES ("Se está falando o que está escrito") ---
    expected_lines = [
        ln["text"] for ln in lrc_lines
        if (actual_start - 1.0) <= ln["time"] <= (actual_end + 1.2)
    ]
    if expected_lines:
        expected_text = " ".join(expected_lines)
    else:
        expected_text = (song.get("plain_lyrics") or "").strip()

    lang = infer_lyrics_language(expected_text)
    transcript_text = ""
    try:
        whisper = get_whisper_model()
        segments, _ = whisper.transcribe(
            str(wav_16k),
            language=lang,
            vad_filter=False,
            beam_size=2,
        )
        transcript_text = " ".join((s.text or "").strip() for s in segments).strip()
    except Exception as exc:
        logger.warning("Whisper transcription failed: %s", exc)

    lyr_cmp = compare_lyrics(expected_text, transcript_text)

    feature_vector = [
        round(in_tune_50c, 4),
        round(in_tune_100c, 4),
        round(in_tune_150c, 4),
        round(contour_corr, 4),
        round(pitch_stability, 4),
        round(pitch_bias_norm, 4),
        round(onset_xcorr, 4),
        round(voiced_f1, 4),
        round(phrase_entry_acc, 4),
        round(syllable_rate_match, 4),
        round(rms_projection_norm, 4),
        round(dynamic_range_norm, 4),
        round(dynamic_corr, 4),
        round(mean_hnr_norm, 4),
        round(expressiveness, 4),
        round(lyr_cmp["word_recall"], 4),
        round(lyr_cmp["sequence_sim"], 4),
        round(lyr_cmp["char_ngrams_f1"], 4),
    ]

    scores = predict_scores(feature_vector, active_voiced_ratio=active_voiced_ratio)

    raw_metrics = {
        "feature_names": FEATURE_NAMES,
        "in_tune_pct": round(in_tune_100c * 100.0, 1),
        "exact_tune_pct": round(in_tune_50c * 100.0, 1),
        "median_signed_cents": round(median_signed_cents, 1),
        "lag_ms": int(best_lag * hop * 1000),
        "active_voiced_pct": round(active_voiced_ratio * 100.0, 1),
        "word_recall_pct": round(lyr_cmp["word_recall"] * 100.0, 1),
        "word_diff": lyr_cmp["word_diff"],
    }

    missed_words = [w["word"] for w in lyr_cmp["word_diff"] if not w["matched"]]
    tips = _generate_coaching_tips(scores, raw_metrics, missed_words, user_prev_avg)

    has_mix = False
    inst_path = Path(song.get("instrumental_path") or "")
    if inst_path.exists():
        has_mix = _create_performance_mix(inst_path, wav_44k, actual_start, actual_end, mix_mp3)

    xp_gain = int(round(15 + scores["overall_score"] * 5))
    with db_session() as conn:
        conn.execute(
            "UPDATE performances SET overall_score = ?, pitch_score = ?, rhythm_score = ?, "
            "energy_score = ?, lyrics_score = ?, start_sec = ?, end_sec = ?, "
            "transcript_text = ?, expected_lyrics_text = ?, raw_metrics_json = ?, "
            "feature_vector_json = ?, coaching_tips_json = ?, recording_path = ?, "
            "mix_path = ?, model_version = ? WHERE id = ?",
            (
                scores["overall_score"],
                scores["pitch_score"],
                scores["rhythm_score"],
                scores["energy_score"],
                scores["lyrics_score"],
                actual_start,
                actual_end,
                transcript_text,
                expected_text[:1500],
                json.dumps(raw_metrics, ensure_ascii=False),
                json.dumps(feature_vector),
                json.dumps(tips, ensure_ascii=False),
                str(wav_44k),
                str(mix_mp3) if has_mix else "",
                scores["model_version"],
                perf_id,
            ),
        )
        conn.execute("UPDATE songs SET play_count = play_count + 1 WHERE id = ?", (song_id,))
        conn.execute("UPDATE users SET xp = xp + ? WHERE id = ?", (xp_gain, user_id))

    return {
        "id": perf_id,
        "user_id": user_id,
        "song_id": song_id,
        "song_title": song["title"],
        "song_artist": song["artist"],
        "cover_url": song.get("cover_url") or "",
        "overall_score": scores["overall_score"],
        "pitch_score": scores["pitch_score"],
        "rhythm_score": scores["rhythm_score"],
        "energy_score": scores["energy_score"],
        "lyrics_score": scores["lyrics_score"],
        "start_sec": round(actual_start, 2),
        "end_sec": round(actual_end, 2),
        "transcript_text": transcript_text,
        "expected_lyrics_text": expected_text[:1500],
        "raw_metrics": raw_metrics,
        "coaching_tips": tips,
        "model_version": scores["model_version"],
        "xp_gained": xp_gain,
        "mix_url": f"/media/performances/{perf_id}/mix" if has_mix else f"/media/performances/{perf_id}/vocal",
        "is_public": bool(is_public),
    }
