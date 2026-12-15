"""Neural AI vocal removal (UVR MDX-Net ONNX in pure NumPy) and reference melody extraction."""

from __future__ import annotations

import hashlib
import json
import logging
import subprocess
import threading
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import onnxruntime as ort
import requests
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import butter, sosfiltfilt

from backend.config import CPU_THREADS, MDX_DIR, USER_AGENT

logger = logging.getLogger("vozativa.separator")

MDX_MODEL_FILENAME = "UVR_MDXNET_KARA_2.onnx"
MDX_MODEL_URLS = [
    f"https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/{MDX_MODEL_FILENAME}",
    f"https://huggingface.co/seanghay/uvr_models/resolve/main/{MDX_MODEL_FILENAME}",
]
MDX_CONFIG_URL = "https://raw.githubusercontent.com/TRvlvr/application_data/main/mdx_model_data/model_data_new.json"

# UVR_MDXNET_KARA_2.onnx predicts the Instrumental (karaoke backing) as its primary stem
DEFAULT_KARA2_PARAMS = {
    "compensate": 1.035,
    "mdx_dim_f_set": 2048,
    "mdx_dim_t_set": 8,
    "mdx_n_fft_scale_set": 6144,
    "primary_stem": "Instrumental",
}

_MODEL_LOCK = threading.Lock()
_CACHED_SESSION: Optional[ort.InferenceSession] = None
_CACHED_PARAMS: Optional[dict] = None


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_mdx_model(progress_cb: Optional[Callable[[int, str], None]] = None) -> tuple[Path, dict]:
    """Download UVR_MDXNET_KARA_2.onnx and resolve its exact STFT/compensation config."""
    MDX_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MDX_DIR / MDX_MODEL_FILENAME
    meta_cache_path = MDX_DIR / "model_data_new.json"

    if not model_path.exists() or model_path.stat().st_size < 10_000_000:
        last_err: Optional[Exception] = None
        for url in MDX_MODEL_URLS:
            try:
                if progress_cb:
                    progress_cb(26, "Baixando modelo neural UVR MDX-Net (~53 MB)...")
                tmp_path = model_path.with_suffix(".onnx.part")
                with requests.get(
                    url,
                    stream=True,
                    timeout=30,
                    headers={"User-Agent": USER_AGENT},
                    allow_redirects=True,
                ) as resp:
                    resp.raise_for_status()
                    total = int(resp.headers.get("Content-Length") or 0)
                    downloaded = 0
                    with tmp_path.open("wb") as out:
                        for chunk in resp.iter_content(chunk_size=262144):
                            if chunk:
                                out.write(chunk)
                                downloaded += len(chunk)
                                if progress_cb and total > 0:
                                    pct = 26 + int(10 * downloaded / total)
                                    progress_cb(pct, "Baixando modelo neural UVR MDX-Net...")
                tmp_path.replace(model_path)
                break
            except Exception as exc:
                last_err = exc
                logger.warning("Failed downloading MDX model from %s: %s", url, exc)
        if not model_path.exists():
            raise RuntimeError(f"Falha ao baixar modelo MDX-Net: {last_err}")

    model_data: dict = {}
    if meta_cache_path.exists():
        try:
            model_data = json.loads(meta_cache_path.read_text(encoding="utf-8"))
        except Exception:
            model_data = {}

    if not model_data:
        try:
            resp = requests.get(MDX_CONFIG_URL, timeout=15, headers={"User-Agent": USER_AGENT})
            resp.raise_for_status()
            model_data = resp.json()
            meta_cache_path.write_text(json.dumps(model_data, indent=2), encoding="utf-8")
        except Exception as exc:
            logger.warning("Could not fetch MDX config JSON (%s), using defaults", exc)

    file_hash = _md5_file(model_path)
    params = dict(model_data.get(file_hash) or DEFAULT_KARA2_PARAMS)
    return model_path, params


def _get_ort_session() -> tuple[ort.InferenceSession, dict]:
    """Load or return the singleton ONNX Runtime session and verified model parameters."""
    global _CACHED_SESSION, _CACHED_PARAMS
    with _MODEL_LOCK:
        if _CACHED_SESSION is not None and _CACHED_PARAMS is not None:
            return _CACHED_SESSION, _CACHED_PARAMS

        model_path, params = ensure_mdx_model()
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = max(2, CPU_THREADS - 2)
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )

        # Cross-check tensor shape [B, 4, dim_f, 2**dim_t] against ONNX input metadata
        inp_shape = session.get_inputs()[0].shape
        if len(inp_shape) == 4:
            if isinstance(inp_shape[2], int) and inp_shape[2] > 0:
                params["mdx_dim_f_set"] = int(inp_shape[2])
            if isinstance(inp_shape[3], int) and inp_shape[3] > 0:
                dim_t_pow = int(round(np.log2(inp_shape[3])))
                if 2 ** dim_t_pow == inp_shape[3]:
                    params["mdx_dim_t_set"] = dim_t_pow

        _CACHED_SESSION = session
        _CACHED_PARAMS = params
        return session, params


class ConvTDFNetNumpy:
    """Pure-NumPy exact ConvTDFNet STFT/iSTFT transform matching PyTorch's center=True STFT."""

    def __init__(self, dim_f: int, dim_t: int, n_fft: int, hop: int = 1024):
        self.dim_c = 4
        self.dim_f = int(dim_f)
        self.dim_t = int(2 ** dim_t)
        self.n_fft = int(n_fft)
        self.hop = int(hop)
        self.n_bins = self.n_fft // 2 + 1
        self.chunk_size = self.hop * (self.dim_t - 1)
        # Periodic Hann window matching torch.hann_window(n_fft, periodic=True)
        self.window = (
            0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(self.n_fft, dtype=np.float64) / self.n_fft)
        ).astype(np.float32)
        self.window_sq = (self.window ** 2).astype(np.float32)

    def stft(self, x: np.ndarray) -> np.ndarray:
        """
        Compute forward STFT for a stereo chunk batch.
        Args:
            x: float32 array of shape (B, 2, chunk_size)
        Returns:
            float32 array of shape (B, 4, dim_f, dim_t)
        """
        batch_size = x.shape[0]
        x_flat = x.reshape(batch_size * 2, self.chunk_size).astype(np.float32, copy=False)
        pad = self.n_fft // 2
        x_pad = np.pad(x_flat, ((0, 0), (pad, pad)), mode="reflect")
        # Windows: shape (B*2, dim_t, n_fft)
        frames = sliding_window_view(x_pad, self.n_fft, axis=-1)[:, :: self.hop, :]
        windowed = frames * self.window[None, None, :]
        # Complex rfft: shape (B*2, dim_t, n_bins) -> transpose to (B*2, n_bins, dim_t)
        spec = np.fft.rfft(windowed, n=self.n_fft, axis=-1).transpose(0, 2, 1)
        # Split real & imag -> (B*2, 2, n_bins, dim_t) -> (B, 4, n_bins, dim_t)
        ri = np.stack([spec.real.astype(np.float32), spec.imag.astype(np.float32)], axis=1)
        ri = ri.reshape(batch_size, 4, self.n_bins, self.dim_t)
        return ri[:, :, : self.dim_f, :].copy()

    def istft(self, x: np.ndarray) -> np.ndarray:
        """
        Compute inverse STFT with squared-Hann overlap-add normalization.
        Args:
            x: float32 array of shape (B, 4, dim_f, dim_t)
        Returns:
            float32 array of shape (B, 2, chunk_size)
        """
        batch_size = x.shape[0]
        pad_bins = self.n_bins - self.dim_f
        if pad_bins > 0:
            freq_pad = np.zeros((batch_size, 4, pad_bins, self.dim_t), dtype=np.float32)
            full_spec = np.concatenate([x, freq_pad], axis=2)
        else:
            full_spec = x[:, :, : self.n_bins, :]

        # (B, 4, n_bins, dim_t) -> (B*2, 2, n_bins, dim_t)
        ri = full_spec.reshape(batch_size * 2, 2, self.n_bins, self.dim_t)
        c_spec = ri[:, 0, :, :] + 1j * ri[:, 1, :, :]
        # irfft along frequency axis -> (B*2, n_fft, dim_t)
        time_frames = np.fft.irfft(c_spec, n=self.n_fft, axis=1).astype(np.float32)
        time_frames *= self.window[None, :, None]

        padded_len = self.chunk_size + self.n_fft
        out = np.zeros((batch_size * 2, padded_len), dtype=np.float32)
        denom = np.zeros(padded_len, dtype=np.float32)

        for t in range(self.dim_t):
            start = t * self.hop
            end = start + self.n_fft
            out[:, start:end] += time_frames[:, :, t]
            denom[start:end] += self.window_sq

        denom = np.maximum(denom, 1e-8)
        out /= denom[None, :]
        trim = self.n_fft // 2
        return out[:, trim:-trim].reshape(batch_size, 2, self.chunk_size)


def decode_audio_ffmpeg(input_path: Path, sample_rate: int = 44100, channels: int = 2) -> np.ndarray:
    """Decode any audio/video file to float32 numpy array of shape (channels, N) or (N,) if mono."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-f",
        "f32le",
        "-ac",
        str(channels),
        "-ar",
        str(sample_rate),
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    raw = np.frombuffer(proc.stdout, dtype=np.float32)
    if channels == 1:
        return raw.copy()
    n_frames = len(raw) // channels
    return raw[: n_frames * channels].reshape(n_frames, channels).T.copy()


def encode_audio_ffmpeg(
    audio: np.ndarray,
    output_path: Path,
    sample_rate: int = 44100,
    bitrate: str = "192k",
) -> None:
    """Encode float32 array (channels, N) or (N,) to MP3 or WAV via ffmpeg."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if audio.ndim == 1:
        channels = 1
        interleaved = np.clip(audio, -0.99, 0.99).astype(np.float32)
    else:
        channels = audio.shape[0]
        interleaved = np.clip(audio.T, -0.99, 0.99).astype(np.float32).reshape(-1)

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "f32le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        "-i",
        "-",
    ]
    if output_path.suffix.lower() == ".mp3":
        cmd.extend(["-c:a", "libmp3lame", "-b:a", bitrate])
    cmd.append(str(output_path))
    subprocess.run(cmd, input=interleaved.tobytes(), capture_output=True, check=True)


def _demix_mdx(
    mix: np.ndarray,
    session: ort.InferenceSession,
    params: dict,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run chunked MDX-Net ONNX separation on stereo 44.1 kHz audio (2, N)."""
    net = ConvTDFNetNumpy(
        dim_f=int(params["mdx_dim_f_set"]),
        dim_t=int(params["mdx_dim_t_set"]),
        n_fft=int(params["mdx_n_fft_scale_set"]),
        hop=1024,
    )
    input_name = session.get_inputs()[0].name
    n_samples = mix.shape[1]
    trim = net.n_fft // 2
    gen_size = net.chunk_size - 2 * trim
    rem = n_samples % gen_size
    pad = (gen_size - rem) if rem != 0 else 0

    mix_padded = np.concatenate(
        [
            np.zeros((2, trim), dtype=np.float32),
            mix.astype(np.float32, copy=False),
            np.zeros((2, pad + trim), dtype=np.float32),
        ],
        axis=1,
    )

    chunks = []
    pos = 0
    total_target = n_samples + pad
    while pos < total_target:
        chunks.append(mix_padded[:, pos : pos + net.chunk_size])
        pos += gen_size

    mix_waves = np.stack(chunks, axis=0)  # (N_chunks, 2, chunk_size)
    n_chunks = mix_waves.shape[0]
    batch_size = 2  # Optimal memory/latency balance on Ryzen 5 3500U CPU
    out_segments = []

    for start_idx in range(0, n_chunks, batch_size):
        batch = mix_waves[start_idx : start_idx + batch_size]
        spek = net.stft(batch)
        pred_spec = session.run(None, {input_name: spek})[0]
        pred_waves = net.istft(pred_spec.astype(np.float32))
        # Keep only valid center region [trim:-trim] = gen_size samples per chunk
        valid = pred_waves[:, :, trim:-trim]  # (B, 2, gen_size)
        for j in range(valid.shape[0]):
            out_segments.append(valid[j])
        if progress_cb:
            done_chunks = min(start_idx + batch.shape[0], n_chunks)
            pct = 38 + int(48 * done_chunks / max(1, n_chunks))
            progress_cb(pct, f"Removendo voz com IA neural ({done_chunks}/{n_chunks} blocos)...")

    pred_full = np.concatenate(out_segments, axis=1)[:, :n_samples]
    compensate = float(params.get("compensate", 1.035))
    primary_stem = str(params.get("primary_stem", "Vocals")).lower()

    if primary_stem.startswith("inst") or "no_vocal" in primary_stem:
        instrumental = pred_full
        vocals = mix - pred_full * compensate
    else:
        vocals = pred_full
        instrumental = mix - pred_full * compensate

    return instrumental.astype(np.float32), vocals.astype(np.float32)


def _fallback_mid_side_separate(mix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fallback center-channel vocal attenuation if ONNX fails unexpectedly."""
    left, right = mix[0], mix[1]
    side = (left - right) * 0.5
    mid = (left + right) * 0.5
    sos_low = butter(4, 240.0, btype="lowpass", fs=44100, output="sos")
    sos_high = butter(4, 5200.0, btype="highpass", fs=44100, output="sos")
    mid_kept = sosfiltfilt(sos_low, mid) + sosfiltfilt(sos_high, mid)
    inst_l = side + mid_kept
    inst_r = -side + mid_kept
    instrumental = np.stack([inst_l, inst_r], axis=0).astype(np.float32)
    vocals = (mix - instrumental).astype(np.float32)
    return instrumental, vocals


def extract_pitch_and_onsets(mono: np.ndarray, sr: int = 22050, hop_sec: float = 0.02) -> dict:
    """
    Extract McLeod NSDF pitch contour, harmonicity, RMS envelope, and spectral flux onsets.
    Returns dense frame arrays at 50 Hz (20 ms hop).
    """
    hop = int(round(sr * hop_sec))
    win_len = 2048
    n_samples = len(mono)

    # Bandpass 70 - 950 Hz for robust human singing fundamental detection
    if n_samples > 64:
        sos = butter(4, [70.0, 950.0], btype="bandpass", fs=sr, output="sos")
        bp = sosfiltfilt(sos, mono.astype(np.float64)).astype(np.float32)
    else:
        bp = mono.astype(np.float32)

    n_frames = max(1, (n_samples - win_len) // hop + 1) if n_samples >= win_len else 1
    if n_samples < win_len:
        mono = np.pad(mono, (0, win_len - n_samples))
        bp = np.pad(bp, (0, win_len - n_samples))

    min_lag = max(16, int(sr / 880.0))  # ~880 Hz max singing F0
    max_lag = min(win_len // 2 - 4, int(sr / 75.0))  # ~75 Hz min singing F0

    # Raw RMS per frame from original mono signal
    frames_raw = sliding_window_view(mono, win_len)[::hop][:n_frames]
    rms = np.sqrt(np.mean(frames_raw ** 2, axis=1) + 1e-12).astype(np.float32)
    peak_rms = float(np.percentile(rms, 95)) if len(rms) else 1e-4
    rms_norm = np.clip(rms / max(peak_rms, 1e-5), 0.0, 1.5).astype(np.float32)
    active_thresh = max(0.004, peak_rms * 0.08)

    # Spectral flux onset envelope via FFT magnitude difference
    hann = np.hanning(win_len).astype(np.float32)
    mag = np.abs(np.fft.rfft(frames_raw * hann[None, :], axis=1))
    diff = np.maximum(0.0, np.diff(mag, axis=0, prepend=mag[:1]))
    onset_raw = np.sum(diff, axis=1).astype(np.float32)
    onset_peak = float(np.percentile(onset_raw, 98)) if len(onset_raw) else 1.0
    onset_env = np.clip(onset_raw / max(onset_peak, 1e-5), 0.0, 1.5).astype(np.float32)

    # Vectorized autocorrelation via FFT on bandpass frames for McLeod NSDF
    frames_bp = sliding_window_view(bp, win_len)[::hop][:n_frames]
    frames_bp = frames_bp - np.mean(frames_bp, axis=1, keepdims=True)
    fft_len = 2 * win_len
    spec_bp = np.fft.rfft(frames_bp, n=fft_len, axis=1)
    acf = np.fft.irfft(spec_bp * np.conj(spec_bp), n=fft_len, axis=1)[:, :win_len]

    # Cumulative squared energy for NSDF denominator m(tau)
    sq = frames_bp ** 2
    csum = np.cumsum(sq, axis=1)
    total_e = csum[:, -1:]
    # m(tau) = sum_{i=0}^{W-1-tau} x_i^2 + sum_{i=tau}^{W-1} x_i^2
    # Wait: term1 = csum[:, W-1-tau], term2 = total_e - csum[:, tau-1]
    taus = np.arange(min_lag, max_lag + 1)
    term1 = csum[:, win_len - 1 - taus]
    term2 = total_e - csum[:, taus - 1]
    denom = np.maximum(term1 + term2, 1e-10)
    nsdf = (2.0 * acf[:, taus]) / denom  # shape (n_frames, len(taus))

    f0_hz = np.zeros(n_frames, dtype=np.float32)
    midi = np.zeros(n_frames, dtype=np.float32)
    clarity = np.zeros(n_frames, dtype=np.float32)
    voiced = np.zeros(n_frames, dtype=bool)

    for idx in range(n_frames):
        if rms[idx] < active_thresh:
            continue
        curve = nsdf[idx]
        # Find first zero-crossing to positive region so we pick fundamental rather than sub-harmonics
        start_pos = 0
        while start_pos < len(curve) and curve[start_pos] > 0:
            start_pos += 1
        while start_pos < len(curve) and curve[start_pos] <= 0:
            start_pos += 1
        if start_pos >= len(curve) - 2:
            continue

        # Identify local maxima in positive lobes
        segment = curve[start_pos:]
        global_max = float(np.max(segment))
        if global_max < 0.42:
            continue

        # Pick the first peak above 0.82 * global_max (key McLeod heuristic avoiding octave errors)
        thresh = 0.82 * global_max
        chosen = None
        for k in range(1, len(segment) - 1):
            if segment[k] >= thresh and segment[k] >= segment[k - 1] and segment[k] >= segment[k + 1]:
                chosen = start_pos + k
                break
        if chosen is None:
            chosen = start_pos + int(np.argmax(segment))

        # Parabolic interpolation for sub-sample cent precision
        if 0 < chosen < len(curve) - 1:
            alpha = curve[chosen - 1]
            beta = curve[chosen]
            gamma = curve[chosen + 1]
            denom_p = alpha - 2.0 * beta + gamma
            shift = 0.5 * (alpha - gamma) / denom_p if abs(denom_p) > 1e-9 else 0.0
            shift = float(np.clip(shift, -0.5, 0.5))
        else:
            shift = 0.0

        lag = float(taus[chosen]) + shift
        if lag > 0:
            freq = float(sr / lag)
            if 70.0 <= freq <= 950.0:
                f0_hz[idx] = freq
                midi[idx] = float(69.0 + 12.0 * np.log2(freq / 440.0))
                clarity[idx] = float(np.clip(global_max, 0.0, 1.0))
                voiced[idx] = True

    times = (np.arange(n_frames, dtype=np.float32) * hop_sec + (win_len / (2.0 * sr))).astype(np.float32)
    return {
        "hop_sec": hop_sec,
        "duration_sec": float(n_samples / sr),
        "times": times,
        "f0_hz": f0_hz,
        "midi": midi,
        "clarity": clarity,
        "voiced": voiced,
        "rms": rms,
        "rms_norm": rms_norm,
        "onset_env": onset_env,
    }


def extract_reference_features(vocals_audio_44k: np.ndarray, output_json: Path) -> dict:
    """Compute reference pitch/rhythm/energy profile from separated vocals and save compact JSON."""
    # Downsample 44100 Hz stereo -> 22050 Hz mono via simple 2x decimation after mono mix
    mono_44k = np.mean(vocals_audio_44k, axis=0) if vocals_audio_44k.ndim == 2 else vocals_audio_44k
    mono_22k = mono_44k[::2].astype(np.float32)
    feats = extract_pitch_and_onsets(mono_22k, sr=22050, hop_sec=0.02)

    # Compact UI frames at 50ms resolution (every 2.5 frames -> step 2 or 3; use step=2 = 40ms)
    ui_frames = []
    for i in range(0, len(feats["times"]), 2):
        ui_frames.append(
            [
                round(float(feats["times"][i]), 3),
                round(float(feats["f0_hz"][i]), 1) if feats["voiced"][i] else 0.0,
                round(float(feats["midi"][i]), 2) if feats["voiced"][i] else 0.0,
                round(float(feats["rms_norm"][i]), 3),
            ]
        )

    payload = {
        "mode": "vocal_f0",
        "hop_sec": feats["hop_sec"],
        "duration_sec": round(feats["duration_sec"], 3),
        "f0_hz": [round(float(v), 2) if feats["voiced"][i] else 0.0 for i, v in enumerate(feats["f0_hz"])],
        "rms_norm": [round(float(v), 4) for v in feats["rms_norm"]],
        "onset_env": [round(float(v), 4) for v in feats["onset_env"]],
        "ui_frames": ui_frames,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload), encoding="utf-8")
    return payload


_NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_KRUMHANSL_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float32)
_KRUMHANSL_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float32)


def extract_instrumental_karaoke_features(inst_mp3_path: Path, output_json: Path) -> dict:
    """
    Fast (<0.5s) musical key, 7-note diatonic scale, RMS energy, and spectral flux onset
    extraction from a studio karaoke instrumental MP3.
    """
    mono = decode_audio_ffmpeg(inst_mp3_path, sample_rate=22050, channels=1)
    sr = 22050
    hop_sec = 0.02
    hop = int(round(sr * hop_sec))
    win_len = 2048
    n_samples = len(mono)
    if n_samples < win_len:
        mono = np.pad(mono, (0, win_len - n_samples))

    n_frames = max(1, (len(mono) - win_len) // hop + 1)
    frames = sliding_window_view(mono, win_len)[::hop][:n_frames]
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12).astype(np.float32)
    peak_rms = float(np.percentile(rms, 95)) if len(rms) else 1e-4
    rms_norm = np.clip(rms / max(peak_rms, 1e-5), 0.0, 1.5).astype(np.float32)

    hann = np.hanning(win_len).astype(np.float32)
    mag = np.abs(np.fft.rfft(frames * hann[None, :], axis=1)).astype(np.float32)
    diff = np.maximum(0.0, np.diff(mag, axis=0, prepend=mag[:1]))
    onset_raw = np.sum(diff, axis=1).astype(np.float32)
    onset_peak = float(np.percentile(onset_raw, 98)) if len(onset_raw) else 1.0
    onset_env = np.clip(onset_raw / max(onset_peak, 1e-5), 0.0, 1.5).astype(np.float32)

    # 12-bin Pitch-Class Chromagram across 85 Hz - 1200 Hz
    freqs = np.fft.rfftfreq(win_len, d=1.0 / sr)
    band_mask = (freqs >= 85.0) & (freqs <= 1200.0)
    band_freqs = freqs[band_mask]
    band_bins = np.round(69.0 + 12.0 * np.log2(band_freqs / 440.0)).astype(np.int32) % 12
    band_mag = mag[:, band_mask]

    chroma = np.zeros((n_frames, 12), dtype=np.float32)
    for pc in range(12):
        pc_cols = band_mag[:, band_bins == pc]
        if pc_cols.shape[1] > 0:
            chroma[:, pc] = np.sum(pc_cols, axis=1)

    global_chroma = np.sum(chroma, axis=0)
    best_corr = -2.0
    best_root = 0
    best_mode = "major"
    for root in range(12):
        maj_prof = np.roll(_KRUMHANSL_MAJOR, root)
        min_prof = np.roll(_KRUMHANSL_MINOR, root)
        cmaj = float(np.corrcoef(global_chroma, maj_prof)[0, 1]) if np.std(global_chroma) > 1e-6 else 0.0
        cmin = float(np.corrcoef(global_chroma, min_prof)[0, 1]) if np.std(global_chroma) > 1e-6 else 0.0
        if cmaj > best_corr:
            best_corr, best_root, best_mode = cmaj, root, "major"
        if cmin > best_corr:
            best_corr, best_root, best_mode = cmin, root, "minor"

    intervals = [0, 2, 4, 5, 7, 9, 11] if best_mode == "major" else [0, 2, 3, 5, 7, 8, 10]
    scale_pitches = sorted([(best_root + iv) % 12 for iv in intervals])
    key_name = f"{_NOTE_NAMES[best_root]} {'Maior' if best_mode == 'major' else 'Menor'}"

    # Build smooth 40ms UI guide track following dominant chord pitch in C4..B4 (MIDI 60..71)
    times = (np.arange(n_frames, dtype=np.float32) * hop_sec + (win_len / (2.0 * sr))).astype(np.float32)
    ui_frames = []
    for i in range(0, n_frames, 2):
        if rms_norm[i] > 0.08:
            dom_pc = int(np.argmax(chroma[i]))
            guide_midi = 60 + dom_pc
            guide_hz = float(440.0 * (2.0 ** ((guide_midi - 69.0) / 12.0)))
        else:
            guide_midi = 0.0
            guide_hz = 0.0
        ui_frames.append(
            [
                round(float(times[i]), 3),
                round(guide_hz, 1),
                round(float(guide_midi), 2),
                round(float(rms_norm[i]), 3),
            ]
        )

    payload = {
        "mode": "chroma_scale",
        "key_name": key_name,
        "scale_pitches": scale_pitches,
        "hop_sec": hop_sec,
        "duration_sec": round(float(n_samples / sr), 3),
        "f0_hz": [],
        "rms_norm": [round(float(v), 4) for v in rms_norm],
        "onset_env": [round(float(v), 4) for v in onset_env],
        "ui_frames": ui_frames,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def separate_song_audio(
    input_path: Path,
    song_dir: Path,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> dict:
    """
    Separate a song into instrumental.mp3 and vocals.mp3 using UVR_MDXNET_KARA_2.onnx,
    and extract reference vocal features to ref_features.json.
    """
    song_dir.mkdir(parents=True, exist_ok=True)
    if progress_cb:
        progress_cb(28, "Decodificando áudio estéreo 44.1 kHz...")
    mix = decode_audio_ffmpeg(input_path, sample_rate=44100, channels=2)
    duration_sec = float(mix.shape[1] / 44100.0)

    engine = "mdx_net_kara_2"
    try:
        session, params = _get_ort_session()
        if progress_cb:
            progress_cb(36, "Iniciando separação neural MDX-Net...")
        instrumental, vocals = _demix_mdx(mix, session, params, progress_cb=progress_cb)
    except Exception as exc:
        logger.exception("MDX-Net failed, falling back to spectral mid-side: %s", exc)
        engine = "fallback_mid_side"
        if progress_cb:
            progress_cb(55, "Usando separador de respaldo...")
        instrumental, vocals = _fallback_mid_side_separate(mix)

    inst_path = song_dir / "instrumental.mp3"
    voc_path = song_dir / "vocals.mp3"
    feats_path = song_dir / "ref_features.json"

    if progress_cb:
        progress_cb(88, "Codificando faixa instrumental limpa (MP3)...")
    encode_audio_ffmpeg(instrumental, inst_path, sample_rate=44100, bitrate="192k")

    if progress_cb:
        progress_cb(92, "Codificando faixa guia vocal e extraindo melodia...")
    encode_audio_ffmpeg(vocals, voc_path, sample_rate=44100, bitrate="128k")

    extract_reference_features(vocals, feats_path)
    return {
        "engine": engine,
        "duration_sec": duration_sec,
        "instrumental_path": str(inst_path),
        "vocals_path": str(voc_path),
        "ref_features_path": str(feats_path),
    }
