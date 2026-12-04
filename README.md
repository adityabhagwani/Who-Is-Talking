# Who Is Talking

A wearable that hears only its wearer, so a voice assistant can listen all day without recording anyone else.

> **🚧 Project in progress. Updates coming soon.**
> **Works today:** a laptop app that recognizes the owner's voice and transcribes only what they say. No wake word.
> **Not built yet:** the wearable sensor (accelerometer) and the locked evaluation. The 98% / 1% numbers below are targets, not results.

## The problem

Voice wearables keep the microphone on all day. A normal voice detector fires on any speech: a TV, a friend 1 m away, a café. So the device records people who never agreed to it, and the assistant fills up with other people's words.

Who Is Talking is a gate that fires only when **the wearer** talks.

## What works today: the laptop app

```
mic, 16 kHz ──► every 0.5 s: score the latest 1.5 s against your voiceprint ──► LISTENING / RECORDING ──► Whisper (local) ──► transcripts/DATE.jsonl
                (192-number ECAPA voice embedding, cosine similarity)              (two cutoffs)                                  text only, no audio
```

1. **Enroll once (60 s).** You read a short passage. A pretrained speaker network (ECAPA-TDNN, trained to tell about 7,000 people apart) turns each 3 s of your speech into 192 numbers. Their average is your voiceprint.
2. **Listen.** Every 0.5 s the app scores the latest 1.5 s of audio against your voiceprint (1 = same voice, 0 = unrelated).
3. **Two states, two cutoffs.**

| State | This check | Next state | What happens |
|---|---|---|---|
| LISTENING | score ≥ 0.6 | RECORDING | recording starts 3 s back, so the first words are kept |
| LISTENING | anything else | LISTENING | the 3 s buffer is overwritten, nothing is saved |
| RECORDING | score < 0.3 | LISTENING | another voice took over: send the segment to Whisper |
| RECORDING | 1 s of unbroken quiet | LISTENING | you stopped: send the segment to Whisper |
| RECORDING | anything else | RECORDING | keep recording (windows under 60% sound are not scored, so a breath does not stop it) |

Why two cutoffs: a 1.5 s window of the owner's voice scores anywhere from 0.46 to 0.78 (median 0.62), so one cutoff would flicker on and off. Starting needs strong evidence (0.6). Stopping needs clear evidence of another voice (below 0.3).

### Run it (Apple silicon Mac)

```bash
cd laptop
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python enroll.py             # 60 s: read the passage, keep talking
.venv/bin/python listen.py --verbose   # Ctrl+C to stop
```

Your voiceprint (`profile/`), audio and transcripts stay on your machine and are git-ignored.

## Progress

Development checks on **one speaker** (the author) and synthetic voices. These are not the locked evaluation.

| Check | Result |
|---|---|
| Owner's voice, 1.5 s windows, held-out half of enrollment (n = 20) | median score 0.62 (range 0.46–0.78) |
| Owner's voice, 3 s windows (n = 10) | median 0.74 (range 0.64–0.82) |
| Other people's speech, live session | highest score 0.51 |
| Hand-off: another voice starts with no gap | recording stops 1.0 s after the switch; none of the owner's words lost |
| Voiceprint vs. a plain FFT-average signature (5 synthetic voices) | voiceprint separates all 5; the FFT signature cannot separate two similar voices (0.94–0.97 vs. 0.96–1.00) |
| Cost per check | 24 ms on a laptop CPU, 2 checks per second |

## Limitations

- **Talking over a TV or video that is already playing fails.** The video keeps the score low, so recording never starts. The accelerometer is meant to fix this.
- **Background noise.** The voiceprint was enrolled in a quiet room. With constant noise added (−42 dB), the first 8 s of the owner's speech were missed in a test.
- **Short words on their own** ("yeah", under about 1 s) are mostly quiet windows, so they are never scored and are missed.
- **About 1 s of the other person is kept at a hand-off.** This is on purpose: losing the owner's words is worse.
- **A recording of the owner passes** as the owner. A voiceprint cannot tell a speaker from a person.
- **One speaker, one room, laptop mic only.** No numbers here generalize yet.

## Next steps

1. **Accelerometer go/no-go (15 min):** Nano 33 BLE Sense on a glasses temple at 1.6 kHz. Does the 100–300 Hz band light up only for the wearer's voice?
2. **Logger firmware:** accelerometer at 1.6 kHz and audio at 16 kHz, synced over USB.
3. **Fuse mic and accelerometer,** so talking over a TV and noisy rooms work.
4. **Send transcripts to a personal assistant** that pulls out commitments, facts and open questions.
5. **Record 4–5 consenting people and run the locked held-out evaluation** against the targets below.

## The wearable design

```
accelerometer, 1.6 kHz ──► skull-vibration energy, 100–300 Hz ──┐
(glasses temple)                                                 ├──► tiny CNN, INT8, on the board ──► per frame: {t, p_wearer, p_speech}
microphone, 16 kHz ──────► log-mel spectrum (loudness, echo) ────┘
```

1. **Accelerometer: does the skull shake?** Your own voice starts inside you and reaches your skull through bone and cartilage. Another person's voice reaches you through the air, and only about 0.1% of that sound energy gets into the body. Voice pitch is about 85–255 Hz; at 1,600 readings a second the sensor sees up to 800 Hz. Head movement stays under about 20 Hz.
2. **Microphone: who is it, and how close?** The voiceprint above, plus loudness and room echo.
3. **Fusion.** Each sensor covers the other's failures. The accelerometer misses whispers and can be fooled by chewing, walking and very loud bass (clubs). The microphone is fooled by a TV and by recordings of the wearer.

## Privacy rule: the wearer's speech only

- Audio outside the wearer's own speech is discarded in memory. It is never written to disk and never transcribed.
- There is no full-conversation mode.
- Why: some places, for example Washington State, require every party's consent to record a private conversation.
- The cost: the assistant hears only one side. If a friend says "send it Friday" and the wearer says "sure", the commitment is lost unless the wearer restates it.

## Targets (pre-registered)

Goals, not results. They will be scored once, on data the model never saw, after the evaluation protocol is locked with a git tag.

| Metric | Target | Test set |
|---|---|---|
| Wearer recall: share of the wearer's speech that is kept | ≥ 98% | held-out room |
| Background accept: share of other people's utterances that are kept | ≤ 1% | held-out room |

Also reported: onset delay (ms), false wakes per hour, µs per frame, RAM and flash (KB), current draw (mA).

**Evaluation plan:** leave one wearer out; one room never used for training; bystanders at 1–2 m in training, 0.5 m in testing; conditions include TV, chewing and walking. Baselines: energy gate, WebRTC VAD, Silero VAD, accelerometer-energy threshold. Public check set: Vibravox.

## Roadmap

**Phase 1: own-voice detector**
- [x] Laptop prototype: voiceprint enrollment and own-voice gate (`laptop/`)
- [ ] Accelerometer go/no-go on a glasses temple
- [ ] Logger firmware: accelerometer 1.6 kHz + audio 16 kHz, synced
- [ ] Recording sessions with 4–5 consenting participants
- [ ] Baselines and fused model; INT8 on the board with timing and current
- [ ] Locked held-out evaluation and results

**Phase 2: assistant context**
- [x] Transcribe only the owner's segments locally (Whisper)
- [ ] Extract commitments, facts, decisions and open questions into a personal assistant

**Phase 3: personal knowledge graph**
- [ ] Turn each day's statements into linked notes: people, topics, open loops

## Data and consent

Every recording is made with participants who agreed to be recorded. Bystander speech in tests comes from consenting friends, public audiobooks (LibriSpeech) or synthetic voices.
