"""Activate .venv, export optional credentials, then edit these five inputs."""
import json

from crows_multilingual import CrowsProcessor

processor = CrowsProcessor()
result = processor.analyze(
    utterance_audio_filepath="/absolute/path/utterance.wav",
    seed_audio_filepath="/absolute/path/seed.wav",
    target_language="hi",
    reference_target_language_prompt="नमस्ते दुनिया",
    profile_id="profile-001",
)
print(json.dumps(result, ensure_ascii=False, indent=2))
