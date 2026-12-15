"""End-to-end verification suite for VozAtiva AI Karaokê."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from backend.audio_separator import ConvTDFNetNumpy, encode_audio_ffmpeg
from backend.catalog import _run_prepare_pipeline
from backend.database import db_session, init_db
from backend.main import app
from backend.ml_model import MODEL_PATH
from backend.seed import seed_initial_data


def test_stft_roundtrip() -> None:
    print("[1/5] Testing pure-NumPy ConvTDFNet STFT/iSTFT round-trip...")
    n_fft = 6144
    n_bins = n_fft // 2 + 1
    net = ConvTDFNetNumpy(dim_f=n_bins, dim_t=8, n_fft=n_fft, hop=1024)
    rng = np.random.default_rng(123)
    x = rng.normal(0.0, 0.25, size=(2, 2, net.chunk_size)).astype(np.float32)
    spec = net.stft(x)
    assert spec.shape == (2, 4, n_bins, 256), f"Unexpected STFT shape: {spec.shape}"
    y = net.istft(spec)
    trim = n_fft
    err = float(np.max(np.abs(x[:, :, trim:-trim] - y[:, :, trim:-trim])))
    print(f"      STFT round-trip max error = {err:.2e}")
    assert err < 1e-5, f"STFT reconstruction error too high: {err}"


def test_real_song_mdx_separation() -> None:
    print("[2/5] Testing real song download + UVR_MDXNET_KARA_2.onnx vocal removal...")
    init_db()
    seed_initial_data()

    with db_session() as conn:
        row = conn.execute(
            "SELECT id, title, artist, status FROM songs WHERE lower(title) LIKE '%trem-bala%' OR lower(title) LIKE '%anna%' ORDER BY id ASC LIMIT 1"
        ).fetchone()
    assert row is not None, "Seeded catalog song not found."
    song_id = int(row["id"])
    print(f"      Preparing song #{song_id}: {row['title']} - {row['artist']} (current status: {row['status']})")
    if row["status"] != "ready":
        _run_prepare_pipeline(song_id)

    with db_session() as conn:
        updated = conn.execute("SELECT * FROM songs WHERE id = ?", (song_id,)).fetchone()
    assert updated["status"] == "ready", f"Song preparation failed: {updated['status_msg']}"
    inst_p = Path(updated["instrumental_path"])
    voc_p = Path(updated["vocals_path"])
    feats_p = Path(updated["ref_features_path"])
    assert inst_p.exists() and inst_p.stat().st_size > 100_000, "instrumental.mp3 missing or too small"
    assert voc_p.exists() and voc_p.stat().st_size > 100_000, "vocals.mp3 missing or too small"
    feats = json.loads(feats_p.read_text(encoding="utf-8"))
    voiced_frames = [f for f in feats["f0_hz"] if f > 0]
    print(f"      MDX-Net separation OK! Instrumental={inst_p.stat().st_size//1024}KB, voiced frames={len(voiced_frames)}")
    assert len(voiced_frames) > 50, "Too few voiced pitch frames extracted from separated vocals"


def _synth_test_vocal(detune_cents: float = 0.0, delay_sec: float = 0.0, amp: float = 0.45) -> bytes:
    """Synthesize a 12-second vocal test WAV matching (or deviating from) the Studio Calibration Track."""
    sr = 22050
    dur = 12.0
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float32) / sr
    sig = np.zeros(n, dtype=np.float32)
    ratio = float(2.0 ** (detune_cents / 1200.0))

    melody = [
        (1.0, 0.85, 261.63), (1.95, 0.85, 293.66), (2.90, 0.85, 329.63), (3.85, 1.45, 392.00),
        (6.5, 0.85, 392.00), (7.45, 0.85, 440.00), (8.40, 0.85, 392.00), (9.35, 1.45, 329.63),
    ]
    for start_n, dur_n, f0 in melody:
        s_t = start_n + delay_sec
        s_i = max(0, int(s_t * sr))
        e_i = min(n, int((s_t + dur_n) * sr))
        if e_i <= s_i + 10:
            continue
        nt = np.arange(e_i - s_i, dtype=np.float32) / sr
        env = np.minimum(1.0, nt / 0.04) * np.minimum(1.0, (dur_n - nt) / 0.06)
        f_inst = f0 * ratio
        # Add mild dynamic expression for good singing vs flat for poor
        dyn = (0.75 + 0.35 * np.sin(2 * np.pi * 0.8 * nt)) if abs(detune_cents) < 30 else 1.0
        tone = (
            0.55 * np.sin(2 * np.pi * f_inst * nt)
            + 0.25 * np.sin(2 * np.pi * 2.0 * f_inst * nt)
            + 0.12 * np.sin(2 * np.pi * 3.0 * f_inst * nt)
        )
        sig[s_i:e_i] += amp * dyn * tone * np.maximum(0.0, env)

    with tempfile.TemporaryDirectory() as tmp:
        out_wav = Path(tmp) / "test_voc.wav"
        encode_audio_ffmpeg(sig, out_wav, sample_rate=sr)
        return out_wav.read_bytes()


def test_scoring_ml_and_social() -> None:
    print("[3/5] Testing 4-Pillar AI scoring discrimination + Faster-Whisper...")
    with TestClient(app) as client:
        # Login as demo user
        r_login = client.post("/api/auth/quick-switch/voce_cantor")
        assert r_login.status_code == 200
        headers = {"Authorization": f"Bearer {r_login.json()['token']}"}

        # Find Studio Calibration Track
        r_feat = client.get("/api/catalog/featured")
        assert r_feat.status_code == 200
        studio = next(s for s in r_feat.json() if "Escala Guiada" in s["title"])

        good_wav = _synth_test_vocal(detune_cents=0.0, delay_sec=0.0, amp=0.50)
        poor_wav = _synth_test_vocal(detune_cents=360.0, delay_sec=0.65, amp=0.08)

        r_good = client.post(
            "/api/performances/evaluate",
            headers=headers,
            data={"song_id": str(studio["id"]), "start_sec": "0", "end_sec": "12", "is_public": "true"},
            files={"audio": ("good.wav", good_wav, "audio/wav")},
        )
        assert r_good.status_code == 200, r_good.text
        g = r_good.json()

        r_poor = client.post(
            "/api/performances/evaluate",
            headers=headers,
            data={"song_id": str(studio["id"]), "start_sec": "0", "end_sec": "12", "is_public": "false"},
            files={"audio": ("poor.wav", poor_wav, "audio/wav")},
        )
        assert r_poor.status_code == 200, r_poor.text
        p = r_poor.json()

        print(
            f"      Good scores: overall={g['overall_score']}, pitch={g['pitch_score']}, "
            f"rhythm={g['rhythm_score']}, energy={g['energy_score']}, lyrics={g['lyrics_score']}"
        )
        print(
            f"      Poor scores: overall={p['overall_score']}, pitch={p['pitch_score']}, "
            f"rhythm={p['rhythm_score']}, energy={p['energy_score']}, lyrics={p['lyrics_score']}"
        )
        for k in ("overall_score", "pitch_score", "rhythm_score", "energy_score", "lyrics_score"):
            assert 0.0 <= g[k] <= 10.0 and 0.0 <= p[k] <= 10.0
        assert (g["pitch_score"] - p["pitch_score"]) >= 3.0, "Pitch discrimination too small"
        assert g["pitch_score"] >= 8.0, f"Expected good pitch >= 8.0, got {g['pitch_score']}"
        assert p["pitch_score"] <= 3.0, f"Expected poor pitch <= 3.0, got {p['pitch_score']}"
        assert (g["overall_score"] - p["overall_score"]) >= 2.5, "Overall discrimination too small"

        # Verify real Portuguese Whisper lyrics + 4-pillar scoring on Anna Júlia vocal stem
        r_anna = next(s for s in r_feat.json() if "Anna" in s["title"])
        r_anna_full = client.get(f"/api/songs/{r_anna['id']}").json()
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            clip_wav = Path(tmp) / "anna_clip.wav"
            subprocess.run(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-ss", "24", "-t", "22",
                    "-i", f"storage/songs/{r_anna['id']}/vocals.mp3",
                    "-ac", "1", "-ar", "22050", str(clip_wav),
                ],
                check=True,
                capture_output=True,
            )
            r_real = client.post(
                "/api/performances/evaluate",
                headers=headers,
                data={"song_id": str(r_anna["id"]), "start_sec": "24", "end_sec": "46", "is_public": "false"},
                files={"audio": ("anna_24_46.wav", clip_wav.read_bytes(), "audio/wav")},
            )
        assert r_real.status_code == 200, r_real.text
        ar = r_real.json()
        print(
            f"      Anna Júlia [24s..46s] scores: overall={ar['overall_score']}, pitch={ar['pitch_score']}, "
            f"rhythm={ar['rhythm_score']}, energy={ar['energy_score']}, lyrics={ar['lyrics_score']}"
        )
        print(f"      Whisper heard: {ar['transcript_text'][:120]!r}")
        assert len(ar["transcript_text"].strip()) >= 15, "Whisper did not transcribe Portuguese lyrics"
        for k in ("overall_score", "pitch_score", "rhythm_score", "energy_score", "lyrics_score"):
            assert ar[k] >= 6.5, f"Expected Anna Julia {k} >= 6.5, got {ar[k]}"

        print("[4/5] Testing Scikit-Learn incremental feedback retraining...")
        prev_ver = g["model_version"]
        r_fb = client.post(
            "/api/ml/feedback",
            headers=headers,
            json={
                "performance_id": g["id"],
                "target_pitch": 9.5,
                "target_rhythm": 9.2,
                "target_energy": 8.9,
                "target_lyrics": 8.0,
                "notes": "Calibration test feedback",
            },
        )
        assert r_fb.status_code == 200, r_fb.text
        fb_res = r_fb.json()
        assert fb_res["model"]["version"] == prev_ver + 1, "Model version did not increment"
        assert MODEL_PATH.exists(), "Persisted joblib model missing"
        print(f"      ML Model retrained cleanly -> v{fb_res['model']['version']} (MAE={fb_res['model']['cv_mae']}, R2={fb_res['model']['cv_r2']})")

        print("[5/5] Testing Social Network (Register, Follow, Like, Comment, DM)...")
        import time
        uname = f"tester_{int(time.time())}"
        r_reg = client.post(
            "/api/auth/register",
            json={
                "username": uname,
                "display_name": "Cantor Teste",
                "password": "secret123",
                "bio": "Testando rede social",
                "avatar_color": "#06b6d4",
            },
        )
        assert r_reg.status_code == 200, r_reg.text
        t_headers = {"Authorization": f"Bearer {r_reg.json()['token']}"}

        # Follow marina_voz
        r_prof = client.get("/api/users/marina_voz", headers=t_headers)
        assert r_prof.status_code == 200
        marina_id = r_prof.json()["user"]["id"]

        r_fol = client.post(f"/api/users/{marina_id}/follow", headers=t_headers)
        assert r_fol.status_code == 200 and r_fol.json()["following"] is True

        r_like = client.post(f"/api/performances/{g['id']}/like", headers=t_headers)
        assert r_like.status_code == 200 and r_like.json()["liked"] is True

        r_comm = client.post(
            f"/api/performances/{g['id']}/comments",
            headers=t_headers,
            json={"content": "Excelente interpretação!"},
        )
        assert r_comm.status_code == 200

        r_dm = client.post(
            f"/api/messages/{marina_id}",
            headers=t_headers,
            json={"content": "Olá Marina, vamos cantar um dueto?", "performance_id": g["id"]},
        )
        assert r_dm.status_code == 200
        print("      Social & DM endpoints all returned HTTP 200 and persisted cleanly!")

        # Clean up temporary verification test rows so seeded feed stays clean
        with db_session() as conn:
            conn.execute("DELETE FROM performances WHERE id IN (?, ?, ?)", (g["id"], p["id"], ar["id"]))
            conn.execute("DELETE FROM users WHERE username LIKE 'tester_%'")

        # Check massive catalog browse, genres & chroma_scale scoring
        r_browse = client.get("/api/catalog/browse?limit=60")
        assert r_browse.status_code == 200
        br = r_browse.json()
        print(f"      Catalog browse: grand_total={br['grand_total']}, ready_total={br['ready_total']}")

        r_genres = client.get("/api/catalog/genres")
        assert r_genres.status_code == 200
        print(f"      Catalog genres count={len(r_genres.json())}")

        # Verify chroma_scale scoring mode on a studio karaoke_yt song if available
        kara_song = next((s for s in br["items"] if s.get("prep_mode") == "karaoke_yt" and s["status"] == "ready"), None)
        if kara_song:
            r_feats = client.get(f"/api/songs/{kara_song['id']}/features").json()
            assert len(r_feats["ui_frames"]) > 50
            r_k_eval = client.post(
                "/api/performances/evaluate",
                headers=headers,
                data={"song_id": str(kara_song["id"]), "start_sec": "0", "end_sec": "12", "is_public": "false"},
                files={"audio": ("chroma_test.wav", good_wav, "audio/wav")},
            )
            assert r_k_eval.status_code == 200, r_k_eval.text
            kr = r_k_eval.json()
            with db_session() as conn:
                conn.execute("DELETE FROM performances WHERE id = ?", (kr["id"],))
            print(
                f"      Verified chroma_scale scoring on karaoke_yt song #{kara_song['id']} ({kara_song['title']}): "
                f"overall={kr['overall_score']}, pitch={kr['pitch_score']}, rhythm={kr['rhythm_score']}"
            )


if __name__ == "__main__":
    test_stft_roundtrip()
    test_real_song_mdx_separation()
    test_scoring_ml_and_social()
    print("\nALL END-TO-END VERIFICATION TESTS PASSED!")
