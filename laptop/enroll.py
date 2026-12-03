"""Enroll the wearer: record about 60 s of your voice and save your voiceprint.

    .venv/bin/python enroll.py                # record from the mic
    .venv/bin/python enroll.py --wav me.wav   # use a recording instead

Saves to profile/ (kept out of git: a voiceprint is biometric data):
    voiceprint.npy   mean of the 192-number voiceprints of each 3 s chunk
    fft_print.npy    the Hann-FFT baseline signature, built the same way
    enroll.wav       the enrollment audio, so we can rebuild prints later
    enroll.json      how tightly your own chunks agree (used to pick the threshold)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from voice import HERE, SR, chunks, embed, fft_signature, rms_db, score, unit

PASSAGE = """Read this aloud at your normal speed and volume, then keep talking
about anything (your day, a project) until the timer ends:

  "The Who Is Talking project listens only to the person wearing it. When
  someone else speaks, the audio is thrown away and never saved. I am
  recording this so the system can learn what my voice sounds like, in a
  quiet room, at the distance I normally sit from my laptop."
"""

CHUNK_S = 3.0  # each chunk gives one voiceprint; 3 s is long enough to be stable
MIN_CHUNKS = 10


def record(seconds: float) -> np.ndarray:
    import sounddevice as sd

    print(PASSAGE)
    input("Press Enter to start recording...")
    print(f"Recording {seconds:.0f} s. Talk now.")
    audio = sd.rec(int(seconds * SR), samplerate=SR, channels=1, dtype="float32")
    sd.wait()
    print("Done.")
    return audio[:, 0]


def load_wav(path: str) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != SR:
        raise SystemExit(f"{path} is {sr} Hz; convert it to {SR} Hz first (ffmpeg -ar 16000 -ac 1)")
    return audio.mean(axis=1)


def consistency(sigs: list) -> dict:
    """Score each chunk against the print built from all the OTHER chunks.

    A chunk scored against a print that includes itself looks better than it
    is, so each one is left out of its own reference.
    """
    total = np.sum(sigs, axis=0)
    s = [score(sig, unit(total - sig)) for sig in sigs]
    return {"min": round(min(s), 3), "median": round(float(np.median(s)), 3), "max": round(max(s), 3)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wav", help="16 kHz recording to enroll from, instead of the mic")
    ap.add_argument("--seconds", type=float, default=60.0, help="mic recording length (default 60)")
    ap.add_argument("--out", default=str(HERE / "profile"), help="where to save the profile")
    args = ap.parse_args()

    audio = load_wav(args.wav) if args.wav else record(args.seconds)
    print(f"Level: {rms_db(audio):.1f} dBFS (speech is usually -35 to -15)")

    pieces = chunks(audio, CHUNK_S)
    if len(pieces) < MIN_CHUNKS:
        raise SystemExit(
            f"Only {len(pieces)} chunks of {CHUNK_S:.0f} s with speech; need {MIN_CHUNKS}. "
            "Talk for longer, or move closer to the mic."
        )

    print(f"Building voiceprints from {len(pieces)} chunks of {CHUNK_S:.0f} s...")
    voice = [embed(p) for p in pieces]
    fft = [fft_signature(p) for p in pieces]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "voiceprint.npy", unit(np.mean(voice, axis=0)))
    np.save(out / "fft_print.npy", unit(np.mean(fft, axis=0)))
    sf.write(out / "enroll.wav", audio, SR)
    stats = {
        "chunks": len(pieces),
        "chunk_seconds": CHUNK_S,
        "voiceprint_self_score": consistency(voice),
        "fft_self_score": consistency(fft),
    }
    (out / "enroll.json").write_text(json.dumps(stats, indent=2))

    print(f"Saved profile to {out}/")
    print(f"  your chunks vs your voiceprint: {stats['voiceprint_self_score']}")
    print(f"  your chunks vs your FFT print:  {stats['fft_self_score']}")


if __name__ == "__main__":
    main()
