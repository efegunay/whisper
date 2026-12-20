"""Compare speech-to-text models on your own recordings: word error rate per model.

    .venv/bin/python scripts/stt_compare.py ~/stt-samples whisper:turbo openai:gpt-4o-mini-transcribe
    .venv/bin/python scripts/stt_compare.py ~/stt-samples whisper:turbo --language tr+en --language tr

The folder holds pairs: `01.wav` and `01.txt` (what you actually said, as you
would write it). WAVs are 16-bit PCM, any rate. A QuickTime or Voice Memos
recording (.m4a) is converted on macOS with the built-in afconvert; the WAV is
written next to it.

Each model runs once per `--language` value (default: tr+en). Keys and URLs
come from your Freefall config and environment, as for `freefall serve`;
`whisper:turbo` and other on-device models need `freefall speech-model install`
first. A hosted model sends the recordings to that company.

Prints one line per model and language: WER (errors / reference words), the
median time per clip, and with --show the clips each one got wrong.
"""

from __future__ import annotations

import argparse
import asyncio
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

from freefall.audio.sources import read_wav
from freefall.audio.stt import make_stt, normalize_language
from freefall.audio.wer import wer
from freefall.config import load_config


def samples(folder: Path) -> list[tuple[Path, str]]:
    for m4a in sorted(folder.glob("*.m4a")):
        wav = m4a.with_suffix(".wav")
        if not wav.exists():
            if not shutil.which("afconvert"):
                sys.exit(f"{m4a.name}: convert it to a 16-bit WAV first (afconvert is macOS only)")
            subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", str(m4a), str(wav)], check=True)
    out = []
    for wav in sorted(folder.glob("*.wav")):
        txt = wav.with_suffix(".txt")
        if not txt.exists():
            print(f"skipped {wav.name}: no {txt.name}", file=sys.stderr)
            continue
        out.append((wav, txt.read_text(encoding="utf-8").strip()))
    if not out:
        sys.exit(f"no .wav + .txt pairs in {folder}")
    return out


async def run(spec: str, language: str, clips: list[tuple[Path, str]], show: bool) -> None:
    cfg = load_config()
    cfg.stt_language = normalize_language(language)
    stt = make_stt(spec, cfg)
    errors = total = 0
    times, wrong = [], []
    for wav, ref in clips:
        pcm, rate = read_wav(wav)
        t0 = time.perf_counter()
        try:
            hyp = await stt.transcribe(pcm, rate)
        except Exception as e:  # one bad clip or a missing key: say so, keep the table
            print(f"  {spec} [{language or 'auto'}] {wav.name}: {e}", file=sys.stderr)
            hyp = ""
        times.append(time.perf_counter() - t0)
        e, n = wer(ref, hyp)
        errors, total = errors + e, total + n
        if e:
            wrong.append((wav.name, ref, hyp, e))
    rate_pct = 100 * errors / max(total, 1)
    print(
        f"{spec:<34} {language or 'auto':<7} WER {rate_pct:5.1f}%  ({errors}/{total})  "
        f"median {statistics.median(times):.2f} s/clip"
    )
    if show:
        for name, ref, hyp, e in wrong:
            print(f"    {name} ({e}):\n      said  {ref}\n      heard {hyp}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    p.add_argument("folder", type=Path)
    p.add_argument("models", nargs="+", help="stt specs, e.g. whisper:turbo openai:gpt-4o-mini-transcribe")
    p.add_argument("--language", action="append", help="stt_language to try (repeatable); default tr+en")
    p.add_argument("--show", action="store_true", help="print each clip a model got wrong")
    args = p.parse_args()
    clips = samples(args.folder.expanduser())
    print(f"{len(clips)} clips, {sum(len(r.split()) for _, r in clips)} words\n")
    for spec in args.models:
        for language in args.language or ["tr+en"]:
            asyncio.run(run(spec, language, clips, args.show))


if __name__ == "__main__":
    main()
