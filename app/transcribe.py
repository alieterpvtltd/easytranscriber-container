import argparse
import os
from pathlib import Path

from easyaligner.text import load_tokenizer
from easytranscriber.pipelines import pipeline
from easytranscriber.text.normalization import text_normalizer


AUDIO_SUFFIXES = {
    ".aac",
    ".aif",
    ".aiff",
    ".flac",
    ".m4a",
    ".mp3",
    ".ogg",
    ".opus",
    ".wav",
    ".webm",
}


def audio_files_from_dir(audio_dir: Path) -> list[str]:
    files = sorted(
        path.name
        for path in audio_dir.iterdir()
        if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES
    )
    if not files:
        suffixes = ", ".join(sorted(AUDIO_SUFFIXES))
        raise SystemExit(f"No audio files found in {audio_dir}. Supported suffixes: {suffixes}")
    return files


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Transcribe audio with easytranscriber and word-level timestamps."
    )
    parser.add_argument("--audio-dir", default="audio", help="Directory containing audio files.")
    parser.add_argument("--output-dir", default="output", help="Directory for easytranscriber JSON output.")
    parser.add_argument("--cache-dir", default="models", help="Model cache directory.")
    parser.add_argument("--language", default="en", help="Language code for the transcription model.")
    parser.add_argument(
        "--tokenizer",
        default="english",
        help="easyaligner tokenizer name, for example english or swedish.",
    )
    parser.add_argument(
        "--vad-model",
        default="silero",
        choices=("silero", "pyannote"),
        help="VAD backend. pyannote requires accepted model terms and HF_TOKEN.",
    )
    parser.add_argument(
        "--emissions-model",
        default="facebook/wav2vec2-base-960h",
        help="Hugging Face wav2vec2 model used for forced alignment emissions.",
    )
    parser.add_argument(
        "--transcription-model",
        default="distil-whisper/distil-large-v3.5",
        help="Whisper-compatible Hugging Face model.",
    )
    parser.add_argument(
        "--backend",
        default="ct2",
        choices=("ct2", "hf"),
        help="Transcription backend: ctranslate2 or Hugging Face transformers.",
    )
    args = parser.parse_args()

    audio_dir = Path(args.audio_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    cache_dir = Path(args.cache_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    if args.vad_model == "pyannote" and not os.environ.get("HF_TOKEN"):
        raise SystemExit("pyannote VAD requires HF_TOKEN and accepted Hugging Face model terms.")

    tokenizer = load_tokenizer(args.tokenizer)
    audio_files = audio_files_from_dir(audio_dir)

    print(f"Found {len(audio_files)} audio file(s) in {audio_dir}")
    print(f"Writing stage outputs under {output_dir}")

    os.chdir(output_dir.parent)
    pipeline(
        vad_model=args.vad_model,
        emissions_model=args.emissions_model,
        transcription_model=args.transcription_model,
        audio_paths=audio_files,
        audio_dir=str(audio_dir),
        backend=args.backend,
        language=args.language,
        tokenizer=tokenizer,
        text_normalizer_fn=text_normalizer,
        cache_dir=str(cache_dir),
    )

    default_output = output_dir.parent / "output"
    if default_output != output_dir:
        print(
            "easytranscriber writes to its default output directory. "
            f"Check {default_output} for vad, transcriptions, emissions, and alignments."
        )


if __name__ == "__main__":
    main()
