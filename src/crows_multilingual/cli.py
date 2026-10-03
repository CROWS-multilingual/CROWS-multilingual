from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import logging
import os
import sys
from pathlib import Path

from .audio import ffmpeg_executable
from .config import Config
from .pipeline import CrowsProcessor, PipelineError
from .providers import GoogleTranslator


def doctor(config: Config) -> dict:
    dependencies = {
        "numpy": "numpy", "scipy": "scipy", "soundfile": "soundfile", "librosa": "librosa",
        "torch": "torch", "torchaudio": "torchaudio", "speechbrain": "speechbrain",
        "transformers": "transformers", "huggingface-hub": "huggingface_hub",
        "openai-whisper": "whisper", "sentence-transformers": "sentence_transformers",
        "jiwer": "jiwer", "openai": "openai", "google-cloud-translate": "google.cloud.translate_v2",
        "nemo-text-processing": "nemo_text_processing", "pynini": "pynini",
    }
    checks = {}
    for distribution, module in dependencies.items():
        try:
            importlib.import_module(module)
            checks[distribution] = {"ok": True, "version": importlib.metadata.version(distribution)}
        except Exception as exc:
            checks[distribution] = {"ok": False, "error": str(exc)}
    try:
        ffmpeg = {"ok": True, "filepath": ffmpeg_executable()}
    except Exception as exc:
        ffmpeg = {"ok": False, "error": str(exc)}
    return {
        "ok": all(value["ok"] for value in checks.values()) and ffmpeg["ok"],
        "python": sys.version.split()[0], "python_executable": sys.executable,
        "dependencies": checks, "ffmpeg": ffmpeg, "cache_dir": str(config.cache_dir),
        "credentials": {"openai_configured": bool(os.environ.get("OPENAI_API_KEY")),
                        "google_translate_configured": GoogleTranslator().configured},
        "asr_backend": config.asr_backend, "local_whisper_model": config.local_whisper_model,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="crows-multilingual", description="Analyze local utterance and seed audio")
    parser.add_argument("--verbose", action="store_true")
    commands = parser.add_subparsers(dest="command", required=True)

    def common(command):
        command.add_argument("--cache-dir", type=Path)
        command.add_argument("--device", default="cpu")
        command.add_argument("--asr-backend", choices=["auto", "openai", "local", "none"], default="auto")
        command.add_argument("--local-whisper-model", default="large-v2")
        command.add_argument("--lid-whisper-model", default="medium")
        command.add_argument("--normalizer", choices=["fst", "basic"], default="fst")

    check = commands.add_parser("doctor", help="Check dependencies and credential presence without contacting APIs")
    common(check)
    preload = commands.add_parser("prefetch", help="Download/load local models and compile the FST grammar")
    common(preload)
    preload.add_argument("--include-local-asr", action="store_true", help="Also preload local Whisper transcription model")
    run = commands.add_parser("analyze", help="Generate JSON output and cache artifacts in SQLite")
    common(run)
    run.add_argument("--utterance", required=True, type=Path)
    run.add_argument("--seed", required=True, type=Path)
    run.add_argument("--target-language", required=True)
    prompts = run.add_mutually_exclusive_group(required=True)
    prompts.add_argument("--reference-prompt")
    prompts.add_argument("--reference-prompt-file", type=Path, help="UTF-8 text file")
    run.add_argument("--profile-id", required=True)
    run.add_argument("--output", type=Path)
    run.add_argument("--strict", action="store_true", help="Return exit 2 when any required output is unavailable")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, stream=sys.stderr,
                        format="%(levelname)s %(message)s")
    kwargs = dict(device=args.device, asr_backend=args.asr_backend,
                  local_whisper_model=args.local_whisper_model, lid_whisper_model=args.lid_whisper_model,
                  normalizer_backend=args.normalizer, strict=getattr(args, "strict", False))
    if args.cache_dir is not None:
        kwargs["cache_dir"] = args.cache_dir
    config = Config(**kwargs)
    try:
        if args.command == "doctor":
            result = doctor(config)
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0 if result["ok"] else 1
        processor = CrowsProcessor(config)
        if args.command == "prefetch":
            processor.speaker_embedder.load()
            processor.lid_ensemble.load()
            processor.text_metrics.load()
            if args.include_local_asr:
                if config.asr_backend == "none":
                    raise ValueError("--include-local-asr conflicts with --asr-backend none")
                config.asr_backend = "local"
                processor.transcriber.load()
            print(json.dumps({"status": "ready", "cache_dir": str(config.cache_dir)}, indent=2))
            return 0
        prompt = args.reference_prompt
        if args.reference_prompt_file:
            prompt = args.reference_prompt_file.read_text(encoding="utf-8").strip()
        code = 0
        try:
            result = processor.analyze(args.utterance, args.seed, args.target_language, prompt, args.profile_id)
        except PipelineError as exc:
            result, code = exc.result, 2
        payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.expanduser().parent.mkdir(parents=True, exist_ok=True)
            args.output.expanduser().write_text(payload, encoding="utf-8")
        else:
            print(payload, end="")
        if result["status"] == "partial":
            print("Analysis is partial; see JSON errors/stages for unavailable outputs.", file=sys.stderr)
        return code
    except Exception as exc:
        if args.verbose:
            logger = logging.getLogger(__name__)
            logger.exception("Analysis or model setup failed")
        print(f"crows-multilingual: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
