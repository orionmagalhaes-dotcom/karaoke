"""Adaptive Scikit-Learn singing judge with bootstrap prior, incremental feedback retraining, and metrics."""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.config import ML_DIR
from backend.database import db_session, utc_now_iso

logger = logging.getLogger("vozativa.ml")

FEATURE_NAMES = [
    "in_tune_50c",
    "in_tune_100c",
    "in_tune_150c",
    "contour_corr",
    "pitch_stability",
    "pitch_bias_norm",
    "onset_xcorr",
    "voiced_f1",
    "phrase_entry_acc",
    "syllable_rate_match",
    "rms_projection_norm",
    "dynamic_range_norm",
    "dynamic_corr",
    "mean_hnr_norm",
    "expressiveness",
    "word_recall",
    "sequence_sim",
    "char_ngrams_f1",
]

FEATURE_LABELS_PT = {
    "in_tune_50c": "Precisão de Afinação (±50 cents)",
    "in_tune_100c": "Tolerância Melódica (±100 cents)",
    "in_tune_150c": "Proximidade Tonal (±150 cents)",
    "contour_corr": "Direção da Melodia",
    "pitch_stability": "Estabilidade das Notas",
    "pitch_bias_norm": "Centro de Afinação",
    "onset_xcorr": "Sincronia Rítmica (Ataques)",
    "voiced_f1": "Entrada e Saída nas Frases",
    "phrase_entry_acc": "Pontualidade nos Versos",
    "syllable_rate_match": "Cadência / Andamento",
    "rms_projection_norm": "Projeção Vocal",
    "dynamic_range_norm": "Variação Dinâmica",
    "dynamic_corr": "Interpretação com a Música",
    "mean_hnr_norm": "Clareza Harmônica da Voz",
    "expressiveness": "Expressividade / Vibrato",
    "word_recall": "Palavras Cantadas Corretamente",
    "sequence_sim": "Fidelidade à Ordem da Letra",
    "char_ngrams_f1": "Dicção e Pronúncia",
}

TARGET_NAMES = ["pitch", "rhythm", "energy", "lyrics", "overall"]

MODEL_PATH = ML_DIR / "singing_judge.joblib"
META_PATH = ML_DIR / "metadata.json"

_ML_LOCK = threading.Lock()
_MODEL_PIPELINE: Pipeline | None = None
_MODEL_META: dict[str, Any] | None = None


def _generate_bootstrap_dataset(n_samples: int = 750, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Generate realistic domain-calibrated feature/target pairs covering poor to studio singing."""
    rng = np.random.default_rng(seed)
    X_list = []
    y_list = []

    for i in range(n_samples):
        # Mix skill regimes: poor (20%), average (35%), good (30%), edge cases (15%)
        regime = i % 20
        if regime < 4:
            # Weak / off-key / quiet / wrong words
            base_p = rng.uniform(0.05, 0.42)
            base_r = rng.uniform(0.10, 0.48)
            base_e = rng.uniform(0.10, 0.48)
            base_l = rng.uniform(0.05, 0.42)
        elif regime < 11:
            # Average karaoke singer
            base_p = rng.uniform(0.40, 0.72)
            base_r = rng.uniform(0.45, 0.78)
            base_e = rng.uniform(0.42, 0.78)
            base_l = rng.uniform(0.40, 0.78)
        elif regime < 17:
            # Strong singer
            base_p = rng.uniform(0.70, 0.98)
            base_r = rng.uniform(0.72, 0.98)
            base_e = rng.uniform(0.68, 0.98)
            base_l = rng.uniform(0.68, 0.98)
        else:
            # Edge cases (e.g., energetic but off-key, or in-tune but wrong lyrics)
            base_p = rng.uniform(0.15, 0.95)
            base_r = rng.uniform(0.15, 0.95)
            base_e = rng.uniform(0.15, 0.95)
            base_l = rng.uniform(0.15, 0.95)

        def j(val: float, scale: float = 0.08) -> float:
            return float(np.clip(val + rng.normal(0.0, scale), 0.0, 1.0))

        in_50 = j(base_p * 0.92, 0.06)
        in_100 = float(np.clip(max(in_50, base_p * 1.05 + rng.normal(0, 0.04)), 0.0, 1.0))
        in_150 = float(np.clip(max(in_100, base_p * 1.12 + rng.normal(0, 0.03)), 0.0, 1.0))
        contour = j(base_p * 0.90 + 0.06, 0.07)
        stab = j(base_p * 0.88 + 0.08, 0.07)
        bias = j(base_p * 0.95 + 0.03, 0.07)

        onset_x = j(base_r * 0.95, 0.06)
        voiced_f1 = j(base_r * 0.92 + 0.04, 0.06)
        phrase_acc = j(base_r * 0.90 + 0.05, 0.07)
        syl_match = j(base_r * 0.88 + 0.08, 0.07)

        proj = j(base_e * 0.94, 0.06)
        dyn_rng = j(base_e * 0.86 + 0.05, 0.08)
        dyn_corr = j(base_e * 0.88 + 0.04, 0.08)
        hnr = j(0.45 * base_p + 0.55 * base_e, 0.07)
        expr = j(base_e * 0.85 + 0.06, 0.08)

        w_rec = j(base_l * 0.96, 0.05)
        seq_sim = j(base_l * 0.90, 0.06)
        char_f1 = j(base_l * 0.98 + 0.02, 0.05)

        feats = [
            in_50, in_100, in_150, contour, stab, bias,
            onset_x, voiced_f1, phrase_acc, syl_match,
            proj, dyn_rng, dyn_corr, hnr, expr,
            w_rec, seq_sim, char_f1,
        ]

        pitch_score = 10.0 * (
            0.34 * in_50 + 0.20 * in_100 + 0.10 * in_150 + 0.16 * contour + 0.10 * stab + 0.10 * bias
        )
        rhythm_score = 10.0 * (
            0.35 * onset_x + 0.28 * voiced_f1 + 0.22 * phrase_acc + 0.15 * syl_match
        )
        energy_score = 10.0 * (
            0.30 * proj + 0.20 * dyn_rng + 0.18 * dyn_corr + 0.18 * hnr + 0.14 * expr
        )
        lyrics_score = 10.0 * (
            0.42 * w_rec + 0.26 * seq_sim + 0.32 * char_f1
        )
        # Slight boost for clean harmonicity & clarity
        pitch_score = float(np.clip(pitch_score + rng.normal(0, 0.12), 0.2, 9.95))
        rhythm_score = float(np.clip(rhythm_score + rng.normal(0, 0.12), 0.2, 9.95))
        energy_score = float(np.clip(energy_score + rng.normal(0, 0.12), 0.2, 9.95))
        lyrics_score = float(np.clip(lyrics_score + rng.normal(0, 0.12), 0.2, 9.95))
        overall_score = float(
            np.clip(
                0.35 * pitch_score + 0.25 * rhythm_score + 0.20 * energy_score + 0.20 * lyrics_score,
                0.2,
                9.95,
            )
        )

        X_list.append(feats)
        y_list.append([pitch_score, rhythm_score, energy_score, lyrics_score, overall_score])

    return np.asarray(X_list, dtype=np.float32), np.asarray(y_list, dtype=np.float32)


def _build_pipeline() -> Pipeline:
    base_reg = GradientBoostingRegressor(
        n_estimators=140,
        max_depth=4,
        learning_rate=0.06,
        subsample=0.9,
        random_state=42,
    )
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("reg", MultiOutputRegressor(base_reg)),
        ]
    )


def _load_feedback_rows() -> tuple[np.ndarray, np.ndarray]:
    with db_session() as conn:
        rows = conn.execute(
            "SELECT feature_vector_json, target_pitch, target_rhythm, target_energy, target_lyrics, target_overall "
            "FROM ml_feedback ORDER BY id ASC"
        ).fetchall()

    if not rows:
        return np.empty((0, len(FEATURE_NAMES)), dtype=np.float32), np.empty((0, 5), dtype=np.float32)

    X_fb = []
    y_fb = []
    for r in rows:
        vec = json.loads(r["feature_vector_json"])
        if len(vec) == len(FEATURE_NAMES):
            X_fb.append(vec)
            y_fb.append(
                [
                    float(r["target_pitch"]),
                    float(r["target_rhythm"]),
                    float(r["target_energy"]),
                    float(r["target_lyrics"]),
                    float(r["target_overall"]),
                ]
            )
    if not X_fb:
        return np.empty((0, len(FEATURE_NAMES)), dtype=np.float32), np.empty((0, 5), dtype=np.float32)
    return np.asarray(X_fb, dtype=np.float32), np.asarray(y_fb, dtype=np.float32)


def train_and_persist_model(increment_version: bool = False) -> dict[str, Any]:
    """Train (or retrain) the adaptive Scikit-Learn model with bootstrap + real human feedback."""
    global _MODEL_PIPELINE, _MODEL_META
    with _ML_LOCK:
        ML_DIR.mkdir(parents=True, exist_ok=True)
        prev_version = 0
        if META_PATH.exists():
            try:
                prev_version = int(json.loads(META_PATH.read_text(encoding="utf-8")).get("version", 1))
            except Exception:
                prev_version = 1

        X_boot, y_boot = _generate_bootstrap_dataset()
        X_fb, y_fb = _load_feedback_rows()
        n_feedback = int(len(X_fb))

        if n_feedback > 0:
            X_all = np.vstack([X_boot, X_fb])
            y_all = np.vstack([y_boot, y_fb])
            weights = np.concatenate(
                [
                    np.ones(len(X_boot), dtype=np.float32),
                    np.full(n_feedback, 10.0, dtype=np.float32),
                ]
            )
        else:
            X_all = X_boot
            y_all = y_boot
            weights = np.ones(len(X_boot), dtype=np.float32)

        # Compute 3-fold CV metrics on combined data
        kf = KFold(n_splits=3, shuffle=True, random_state=42)
        preds_cv = np.zeros_like(y_all)
        for tr_idx, va_idx in kf.split(X_all):
            cv_pipe = _build_pipeline()
            cv_pipe.fit(X_all[tr_idx], y_all[tr_idx], reg__sample_weight=weights[tr_idx])
            preds_cv[va_idx] = cv_pipe.predict(X_all[va_idx])

        cv_mae = float(mean_absolute_error(y_all, np.clip(preds_cv, 0.0, 10.0)))
        cv_r2 = float(r2_score(y_all, np.clip(preds_cv, 0.0, 10.0)))

        # Fit final model on all samples
        pipe = _build_pipeline()
        pipe.fit(X_all, y_all, reg__sample_weight=weights)

        # Extract averaged feature importances across the 5 regressors
        estimators = pipe.named_steps["reg"].estimators_
        avg_imp = np.mean([est.feature_importances_ for est in estimators], axis=0)
        top_indices = np.argsort(avg_imp)[::-1][:8]
        top_features = [
            {
                "name": FEATURE_NAMES[idx],
                "label": FEATURE_LABELS_PT[FEATURE_NAMES[idx]],
                "importance": round(float(avg_imp[idx]) * 100.0, 1),
            }
            for idx in top_indices
        ]

        new_version = (prev_version + 1) if increment_version and prev_version >= 1 else max(1, prev_version)
        meta = {
            "version": new_version,
            "algorithm": "MultiOutput GradientBoostingRegressor + StandardScaler (Scikit-Learn)",
            "bootstrap_samples": int(len(X_boot)),
            "feedback_samples": n_feedback,
            "total_samples": int(len(X_all)),
            "cv_mae": round(cv_mae, 3),
            "cv_r2": round(cv_r2, 4),
            "top_features": top_features,
            "updated_at": utc_now_iso(),
        }

        joblib.dump(pipe, MODEL_PATH)
        META_PATH.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

        _MODEL_PIPELINE = pipe
        _MODEL_META = meta
        return meta


def ensure_model_loaded() -> tuple[Pipeline, dict[str, Any]]:
    """Load persisted model from disk or bootstrap-train it on first launch."""
    global _MODEL_PIPELINE, _MODEL_META
    with _ML_LOCK:
        if _MODEL_PIPELINE is not None and _MODEL_META is not None:
            return _MODEL_PIPELINE, _MODEL_META

    if MODEL_PATH.exists() and META_PATH.exists():
        try:
            pipe = joblib.load(MODEL_PATH)
            meta = json.loads(META_PATH.read_text(encoding="utf-8"))
            with _ML_LOCK:
                _MODEL_PIPELINE = pipe
                _MODEL_META = meta
            return pipe, meta
        except Exception as exc:
            logger.warning("Could not load existing ML model (%s), retraining...", exc)

    meta = train_and_persist_model(increment_version=False)
    with _ML_LOCK:
        return _MODEL_PIPELINE, meta  # type: ignore[return-value]


def get_model_status() -> dict[str, Any]:
    """Return current ML model status and accuracy telemetry."""
    _, meta = ensure_model_loaded()
    return dict(meta)


def predict_scores(feature_vector: list[float], active_voiced_ratio: float = 1.0) -> dict[str, Any]:
    """Predict [pitch, rhythm, energy, lyrics, overall] scores in [0.0, 10.0]."""
    pipe, meta = ensure_model_loaded()
    vec = np.asarray(feature_vector, dtype=np.float32).reshape(1, -1)
    raw_pred = pipe.predict(vec)[0]

    # Guard against silence / mic muted submissions
    if active_voiced_ratio < 0.04:
        scale = max(0.05, active_voiced_ratio / 0.04)
        raw_pred = raw_pred * scale

    pitch = round(float(np.clip(raw_pred[0], 0.0, 10.0)), 1)
    rhythm = round(float(np.clip(raw_pred[1], 0.0, 10.0)), 1)
    energy = round(float(np.clip(raw_pred[2], 0.0, 10.0)), 1)
    lyrics = round(float(np.clip(raw_pred[3], 0.0, 10.0)), 1)
    overall = round(float(np.clip(raw_pred[4], 0.0, 10.0)), 1)

    return {
        "pitch_score": pitch,
        "rhythm_score": rhythm,
        "energy_score": energy,
        "lyrics_score": lyrics,
        "overall_score": overall,
        "model_version": int(meta["version"]),
    }


def submit_feedback_and_retrain(
    performance_id: int,
    user_id: int,
    target_pitch: float,
    target_rhythm: float,
    target_energy: float,
    target_lyrics: float,
    target_overall: float | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Persist human calibration targets and retrain the adaptive Scikit-Learn judge."""
    with db_session() as conn:
        perf = conn.execute(
            "SELECT id, feature_vector_json FROM performances WHERE id = ?",
            (performance_id,),
        ).fetchone()
        if not perf:
            raise ValueError("Performance não encontrada.")
        vec = json.loads(perf["feature_vector_json"] or "[]")
        if len(vec) != len(FEATURE_NAMES):
            raise ValueError("Performance sem vetor de características compatível.")

        tp = round(float(np.clip(target_pitch, 0.0, 10.0)), 1)
        tr = round(float(np.clip(target_rhythm, 0.0, 10.0)), 1)
        te = round(float(np.clip(target_energy, 0.0, 10.0)), 1)
        tl = round(float(np.clip(target_lyrics, 0.0, 10.0)), 1)
        to = (
            round(float(np.clip(target_overall, 0.0, 10.0)), 1)
            if target_overall is not None
            else round(0.35 * tp + 0.25 * tr + 0.20 * te + 0.20 * tl, 1)
        )

        conn.execute(
            "INSERT INTO ml_feedback (performance_id, user_id, feature_vector_json, "
            "target_pitch, target_rhythm, target_energy, target_lyrics, target_overall, notes, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                performance_id,
                user_id,
                json.dumps(vec),
                tp,
                tr,
                te,
                tl,
                to,
                (notes or "").strip(),
                utc_now_iso(),
            ),
        )

    new_meta = train_and_persist_model(increment_version=True)
    re_eval = predict_scores(vec, active_voiced_ratio=1.0)
    return {
        "model": new_meta,
        "re_evaluated_scores": re_eval,
    }
