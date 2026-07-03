# easytranscriber container

Containerized speech-to-text transcription with word-level timing using
`easytranscriber`.

## Layout

- `audio/` - put input audio files here
- `output/` - JSON stage outputs are written here
- `models/` - downloaded model cache
- `app/transcribe.py` - CLI wrapper around `easytranscriber.pipelines.pipeline`

Final aligned JSON files are expected under:

```text
output/alignments
```

Each alignment includes sentence-level timing and per-word `start`, `end`, and
`score` fields.

## Build

```bash
docker compose build
```

## Run with Silero VAD

Silero does not require Hugging Face authentication.

```bash
docker compose run --rm transcriber
```

Defaults:

- VAD: `silero`
- transcription model: `distil-whisper/distil-large-v3.5`
- emissions model: `facebook/wav2vec2-base-960h`
- backend: `ct2`
- language: `en`
- tokenizer: `english`

## Run with pyannote VAD

Pyannote is gated. Accept the model terms on Hugging Face, then provide a token:

```bash
HF_TOKEN=hf_your_token docker compose run --rm transcriber --vad-model pyannote
```

## Override models or language

```bash
docker compose run --rm transcriber \
  --language en \
  --tokenizer english \
  --transcription-model distil-whisper/distil-large-v3.5 \
  --emissions-model facebook/wav2vec2-base-960h \
  --backend ct2
```

For other languages, choose a matching tokenizer and wav2vec2 emissions model.

## GPU

Install NVIDIA Container Toolkit on the host, then uncomment `gpus: all` in
`compose.yaml`.

You can also run directly:

```bash
docker run --rm --gpus all \
  -v "$PWD/audio:/workspace/audio" \
  -v "$PWD/output:/workspace/output" \
  -v "$PWD/models:/workspace/models" \
  local/easytranscriber:latest
```

## Notes

The image installs:

```bash
uv pip install easytranscriber --extra-index-url https://download.pytorch.org/whl/cu128
```

The first run downloads models into `models/`, so it can take a while.
