"""Listen on the mic and transcribe only the enrolled speaker. No wake word.

    .venv/bin/python listen.py                 # live mic
    .venv/bin/python listen.py --wav test.wav  # run a recording through the same loop
    .venv/bin/python listen.py --verbose       # print every segment and why it ended

One loop, two states. Every 0.5 s, look at the latest 1.5 s window:
    quiet? = under 60% of its 10 ms frames are sound   (quiet windows are not scored)
    s      = voiceprint score of the window            (only if not quiet)

    LISTENING  s >= 0.6 (--enter)      -> RECORDING, segment starts 3 s back
               anything else           -> stay; the 3 s buffer is overwritten
    RECORDING  s < 0.3 (--exit)        -> LISTENING, send segment (this step included)
               1 s of unbroken quiet   -> LISTENING, send segment
               anything else           -> stay, keep appending
               segment reaches 30 s    -> send that piece, keep recording

Two cutoffs, not one: your 1.5 s windows jitter between about 0.46 and 0.70,
so starting needs strong evidence (0.6) and stopping needs clear evidence of
another voice (below 0.3), and the state does not flicker in between.

Audio that is not yours only ever sits in the 3 s buffer, which is overwritten
and never saved. Only transcript text is saved (transcripts/DATE.jsonl).

TODO (future fix): a short "yeah" on its own (under about 1 s) is a mostly
quiet window, so it is never scored and is missed.
"""
import argparse
import collections
import datetime as dt
import json
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

from voice import HERE, SR, embed, rms_db, score

FRAME = SR // 100  # 10 ms: the resolution of the sound/quiet decision
STEP_S = 0.5  # one check every 0.5 s
STEP = int(STEP_S * SR)
WINDOW_FRAMES = 150  # the scored window: the latest 1.5 s
BUFFER_FRAMES = 300  # kept in memory while listening: the latest 3 s (pre-roll)
MIN_SOUND = 0.6  # a window with less sound than this is "quiet" and not scored
STOP_QUIET_FRAMES = 100  # 1 s of unbroken quiet ends a segment
TAIL_FRAMES = 20  # keep 0.2 s of that quiet, so the last word's fade is not cut
MAX_SEGMENT_FRAMES = 3000  # 30 s: long speech is sent in pieces so text keeps flowing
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

    def submit(self, audio, t_start, t_end, score_):
        self.q.put((audio, t_start, t_end, score_))

    def close(self):
        self.q.put(None)
        self.thread.join()

    def _run(self):
        import mlx_whisper

        while (job := self.q.get()) is not None:
            audio, t_start, t_end, score_ = job
            result = mlx_whisper.transcribe(audio, path_or_hf_repo=self.model, language="en")
            text = result["text"].strip()
            if not text:
                continue
            record = {
                "start": t_start,
                "end": t_end,
                "seconds": round(len(audio) / SR, 1),
                "enter_score": round(score_, 3),
                "text": text,
            }
            with open(self.out_path, "a") as f:
                f.write(json.dumps(record) + "\n")
            print(f"\n[{t_start}] YOU: {text}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wav", help="run a 16 kHz recording through the loop instead of the mic")
    ap.add_argument("--profile", default=str(HERE / "profile"), help="folder with voiceprint.npy")
    ap.add_argument("--enter", type=float, default=0.6, help="score that starts recording (default 0.6)")
    ap.add_argument("--exit", type=float, default=0.3, help="score that stops recording (default 0.3)")
    ap.add_argument("--min-db", type=float, default=-45.0, help="frames louder than this count as sound (default -45 dBFS)")
    ap.add_argument("--model", default=WHISPER_MODEL, help="Whisper model on Hugging Face")
    ap.add_argument("--out", default=str(HERE / "transcripts"), help="folder for transcript files")
    ap.add_argument("--verbose", action="store_true", help="print every segment and why it ended")
    args = ap.parse_args()

    voiceprint = np.load(Path(args.profile) / "voiceprint.npy")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{dt.date.today().isoformat()}.jsonl"
    transcriber = Transcriber(out_path, args.model)

    stop = threading.Event()
    steps = wav_steps(args.wav) if args.wav else mic_steps(stop)
    wall_start = time.time()

    def stamp(sample):
        """Seconds into the file, or clock time when live."""
        if args.wav:
            return f"{sample / SR:.1f}s"
        return dt.datetime.fromtimestamp(wall_start + sample / SR).strftime("%H:%M:%S")

    buffer = collections.deque(maxlen=BUFFER_FRAMES)  # latest 3 s: (start sample, frame, is sound)
    quiet_run = 0  # quiet frames in a row, up to now
    sample = 0  # samples seen so far
    recording = False
    segment = []  # frames kept while RECORDING
    seg_start = 0  # sample where the segment starts
    seg_score = float("nan")  # the score that started it
    sent_until = 0  # end of the last sent segment; pre-roll never reaches back past it
    s = float("nan")  # latest score

    def send(end_sample, reason):
        nonlocal recording, segment, sent_until
        if segment:
            transcriber.submit(np.concatenate(segment), stamp(seg_start), stamp(end_sample), seg_score)
        if args.verbose:
            secs = (end_sample - seg_start) / SR
            print(f"\n  YOU {stamp(seg_start)}-{stamp(end_sample)}  {secs:4.1f}s  "
                  f"enter {seg_score:.2f}  ended: {reason}")
        sent_until = end_sample
        recording, segment = False, []

    try:
        for step in steps:
            # Split the new 0.5 s into 10 ms frames: sound or quiet.
            for k in range(0, len(step), FRAME):
                frame = step[k : k + FRAME]
                loud = rms_db(frame) > args.min_db
                buffer.append((sample, frame, loud))
                sample += len(frame)
                quiet_run = 0 if loud else quiet_run + 1
                if recording:
                    segment.append(frame)

            # The check, once per step, on the latest 1.5 s.
            window = list(buffer)[-WINDOW_FRAMES:]
            quiet = len(window) < WINDOW_FRAMES or sum(w[2] for w in window) < MIN_SOUND * WINDOW_FRAMES
            s = float("nan") if quiet else score(embed(np.concatenate([w[1] for w in window])), voiceprint)

            if not recording:
                if not quiet and s >= args.enter:
                    # LISTENING -> RECORDING: start 3 s back so the first words are kept.
                    pre = [w for w in buffer if w[0] >= sent_until]
                    recording, segment = True, [w[1] for w in pre]
                    seg_start, seg_score = pre[0][0], s
            elif quiet_run >= STOP_QUIET_FRAMES:
                # RECORDING -> LISTENING: you stopped. Keep 0.2 s of the quiet.
                del segment[len(segment) - (quiet_run - TAIL_FRAMES):]
                send(sample - (quiet_run - TAIL_FRAMES) * FRAME, "quiet 1 s")
            elif not quiet and s < args.exit:
                # RECORDING -> LISTENING: another voice. This step stays in (no cut-back).
                send(sample, f"voice changed ({s:.2f})")
            elif len(segment) >= MAX_SEGMENT_FRAMES:
                send(sample, "30 s piece")
                recording, seg_start = True, sample  # keep recording, new piece

            state = "RECORDING" if recording else "listening"
            shown = "  quiet" if quiet else f"{s:7.2f}"
            sys.stdout.write(f"\r{stamp(sample):>9}  score {shown}  {state:<10}")
            sys.stdout.flush()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        if recording:
            send(sample, "stopped")
        print("\nFinishing transcription...")
        transcriber.close()
        print(f"Transcripts: {out_path}")


if __name__ == "__main__":
    main()
