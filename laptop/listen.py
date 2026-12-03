"""Listen on the mic and transcribe only the enrolled speaker. No wake word.

    .venv/bin/python listen.py                 # live mic
    .venv/bin/python listen.py --wav test.wav  # run a recording through the same loop

How it decides (every STEP_S = 0.5 s):
    1. Add the newest 0.5 s of audio to a rolling window of the last 1.5 s.
    2. Loudness gate: if the window is quieter than --min-db, it is not you.
    3. Voiceprint: score the window against profile/voiceprint.npy.
       Score >= --threshold means "you are talking".
    4. You start talking: open a segment with the whole 1.5 s window, so your
       first words are kept. While you keep talking: add each new 0.5 s.
    5. The first check that fails closes the segment and sends it to Whisper.

Audio that is not yours only ever sits in the 1.5 s window; it is overwritten
and never saved. Transcripts (text only, no audio) go to transcripts/DATE.jsonl.
"""
import argparse
import collections
import datetime as dt
import json
import queue
import sys
import threading
import time

import numpy as np

from voice import HERE, SR, embed, rms_db, score

WINDOW_S = 1.5  # audio per voiceprint check: shorter gets noisy
STEP_S = 0.5  # time between checks: sets how fast it reacts
STEP = int(STEP_S * SR)
STEPS_PER_WINDOW = int(WINDOW_S / STEP_S)  # 3
MAX_SEGMENT_S = 30.0  # close long segments so transcripts keep flowing
WHISPER_MODEL = "mlx-community/whisper-small-mlx"


def mic_steps(stop: threading.Event):
    """Yield the mic audio in 0.5 s pieces."""
    import sounddevice as sd

    q = queue.Queue()

    def callback(indata, frames, t, status):
        if status:
            print(f"\n[mic] {status}", file=sys.stderr)
        q.put(indata[:, 0].copy())

    with sd.InputStream(samplerate=SR, channels=1, dtype="float32", blocksize=STEP, callback=callback):
        print("Listening. Ctrl+C to stop.")
        while not stop.is_set():
            yield q.get()


def wav_steps(path: str):
    """Yield a recording in 0.5 s pieces, as if it came from the mic."""
    import soundfile as sf

    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != SR:
        raise SystemExit(f"{path} is {sr} Hz; convert it to {SR} Hz first")
    audio = audio.mean(axis=1)
    for start in range(0, len(audio) - STEP + 1, STEP):
        yield audio[start : start + STEP]


class Transcriber:
    """Runs Whisper on a background thread so the mic loop never waits for it."""

    def __init__(self, out_path, model):
        self.q = queue.Queue()
        self.out_path = out_path
        self.model = model
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def submit(self, audio, t_start, t_end, scores):
        self.q.put((audio, t_start, t_end, scores))

    def close(self):
        self.q.put(None)
        self.thread.join()

    def _run(self):
        import mlx_whisper

        while (job := self.q.get()) is not None:
            audio, t_start, t_end, scores = job
            result = mlx_whisper.transcribe(audio, path_or_hf_repo=self.model, language="en")
            text = result["text"].strip()
            if not text:
                continue
            record = {
                "start": t_start,
                "end": t_end,
                "seconds": round(len(audio) / SR, 1),
                "mean_score": round(float(np.mean(scores)), 3),
                "text": text,
            }
            with open(self.out_path, "a") as f:
                f.write(json.dumps(record) + "\n")
            print(f"\n[{t_start}] YOU: {text}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wav", help="run a 16 kHz recording through the loop instead of the mic")
    ap.add_argument("--profile", default=str(HERE / "profile"), help="folder with voiceprint.npy")
    ap.add_argument("--threshold", type=float, default=0.6, help="voiceprint score that counts as you (default 0.6)")
    ap.add_argument("--min-db", type=float, default=-45.0, help="quieter windows are skipped (default -45 dBFS)")
    ap.add_argument("--model", default=WHISPER_MODEL, help="Whisper model on Hugging Face")
    ap.add_argument("--out", default=str(HERE / "transcripts"), help="folder for transcript files")
    args = ap.parse_args()

    from pathlib import Path

    voiceprint = np.load(Path(args.profile) / "voiceprint.npy")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{dt.date.today().isoformat()}.jsonl"
    transcriber = Transcriber(out_path, args.model)

    stop = threading.Event()
    steps = wav_steps(args.wav) if args.wav else mic_steps(stop)
    wall_start = time.time()

    def stamp(step_index):
        """Time of the end of this step: seconds into the file, or clock time live."""
        secs = (step_index + 1) * STEP_S
        if args.wav:
            return f"{secs:.1f}s"
        return dt.datetime.fromtimestamp(wall_start + secs).strftime("%H:%M:%S")

    window = collections.deque(maxlen=STEPS_PER_WINDOW)  # the last 1.5 s, oldest first
    segment = None  # pieces of audio kept while you are talking

    def close_segment(i):
        nonlocal segment
        audio = np.concatenate(segment["pieces"])
        transcriber.submit(audio, segment["start"], stamp(i), segment["scores"])
        segment = None

    try:
        for i, step in enumerate(steps):
            window.append(step)
            if len(window) < STEPS_PER_WINDOW:
                continue  # the first 1 s: not enough audio to judge yet

            audio = np.concatenate(window)
            loud = rms_db(audio) > args.min_db
            s = score(embed(audio), voiceprint) if loud else float("nan")
            is_you = loud and s >= args.threshold

            label = "YOU " if is_you else ("----" if loud else "    ")
            sys.stdout.write(f"\r{stamp(i):>9}  score {s:5.2f}  {label}")
            sys.stdout.flush()

            if is_you and segment is None:
                # You just started: keep the whole window so the first words are not cut.
                # stamp(i - 3) is the end of the step before the window = the window's start.
                segment = {"start": stamp(i - STEPS_PER_WINDOW), "pieces": list(window), "scores": [s]}
            elif is_you:
                segment["pieces"].append(step)
                segment["scores"].append(s)
                if len(segment["pieces"]) * STEP_S >= MAX_SEGMENT_S:
                    close_segment(i)
            elif segment is not None:
                # First failed check: stop. This step's audio is not kept.
                close_segment(i - 1)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        if segment is not None:
            close_segment(i)
        print("\nFinishing transcription...")
        transcriber.close()
        print(f"Transcripts: {out_path}")


if __name__ == "__main__":
    main()
