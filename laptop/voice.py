"""Shared voice code: the voiceprint model, the Hann-FFT baseline, and scoring.

Both signatures are unit-length vectors, so comparing two of them is one dot
product (cosine similarity): 1 = same direction, 0 = unrelated.
"""
from pathlib import Path

import numpy as np

SR = 16000  # samples per second; the voiceprint model was trained at 16 kHz
HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "models" / "ecapa"

_model = None


def load_model():
    """Load the pretrained ECAPA voiceprint network once (about 80 MB, cached in models/)."""
    global _model
    if _model is None:
        from speechbrain.inference.speaker import EncoderClassifier

        _model = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=str(MODEL_DIR),
            run_opts={"device": "cpu"},
        )
        _model.eval()
    return _model


def unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-12)


def embed(audio: np.ndarray) -> np.ndarray:
    """Audio (1-D float32, 16 kHz) -> the 192-number voiceprint, unit length."""
    import torch

    wav = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).unsqueeze(0)
    with torch.no_grad():
        e = load_model().encode_batch(wav).squeeze().cpu().numpy()
    return unit(e)


def fft_signature(audio: np.ndarray) -> np.ndarray:
    """Baseline: the average log spectrum (Hann window + FFT), unit length.

    25 ms frames every 10 ms. Only the louder half of the frames is kept, so
    silence does not dilute the average. Subtracting the mean of the log
    spectrum removes overall loudness: a quiet clip and a loud clip of the
    same voice give the same signature.
    """
    n, hop = 400, 160  # 25 ms and 10 ms at 16 kHz
    if len(audio) < n:
        raise ValueError("clip shorter than one frame")
    count = 1 + (len(audio) - n) // hop
    idx = np.arange(n)[None, :] + hop * np.arange(count)[:, None]
    frames = audio[idx] * np.hanning(n)
    power = np.abs(np.fft.rfft(frames, n=512, axis=1)) ** 2  # 257 bins, 0-8 kHz
    energy = power.sum(axis=1)
    loud = power[energy >= np.median(energy)]
    logspec = np.log(loud + 1e-10).mean(axis=0)
    return unit(logspec - logspec.mean())


def score(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two unit vectors."""
    return float(np.dot(a, b))


def rms_db(audio: np.ndarray) -> float:
    """Loudness in dB relative to full scale (0 dB = the loudest possible)."""
    return 20 * np.log10(np.sqrt(np.mean(audio**2)) + 1e-12)


def chunks(audio: np.ndarray, seconds: float, min_db: float = -45.0):
    """Cut audio into back-to-back pieces of `seconds`; drop the quiet ones."""
    step = int(seconds * SR)
    out = []
    for start in range(0, len(audio) - step + 1, step):
        piece = audio[start : start + step]
        if rms_db(piece) > min_db:
            out.append(piece)
    return out
