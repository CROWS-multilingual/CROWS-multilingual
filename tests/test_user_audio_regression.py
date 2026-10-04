"""Real framework regression against this user's database reference fixtures.

Run explicitly (requires model weights, FST dependencies and provider credentials):
    CROWS_RUN_USER_AUDIO_TESTS=1 python -m pytest tests/test_user_audio_regression.py -v

No database access or mocked model outputs. A fresh artifact cache ensures that
expected fixture values cannot be mistaken for newly computed framework results.
Text outputs must match exactly; numerical tolerances are configured per field.
See README.md for the absolute and relative comparison limits.
"""
import json
import os
from pathlib import Path

import pytest

from crows_multilingual import Config, CrowsProcessor
from crows_multilingual.cache import ArtifactCache

USERS = [Path(__file__).parent / user_id for user_id in (
    '1c30d8ec-1421-489f-82bb-0b272f5cdc55',
    '1cd4fa1d-e61a-49c3-b160-b7c52b99c908',
)]
USERS = [user for user in USERS if user.is_dir()]
CASES = sorted(p for user in USERS for p in user.glob('*/*/expected.json'))
AUDIO_SUFFIXES = {'.wav', '.webm', '.mp4', '.mp3', '.m4a', '.ogg', '.flac'}
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.environ.get('CROWS_RUN_USER_AUDIO_TESTS') != '1',
                       reason='Set CROWS_RUN_USER_AUDIO_TESTS=1 to run real model/provider regression'),
]


def only_audio(directory):
    paths = [p for p in directory.iterdir()
             if p.is_file() and p.suffix.lower() in AUDIO_SUFFIXES
             and not p.stem.endswith('_processed')]
    assert len(paths) == 1, f'Expected exactly one audio file in {directory}: {paths}'
    return paths[0]


@pytest.fixture(scope='module')
def processor(tmp_path_factory):
    assert CASES, 'No expected fixtures in the configured user directories'
    processor = CrowsProcessor(Config(strict=False))
    # Keep downloaded models persistent, but recompute audio artifacts for each run.
    processor.cache = ArtifactCache(tmp_path_factory.mktemp('user-audio-artifacts'))
    return processor


CHECKS = [
    'status', 'errors', 'profile_id', 'reference_prompt',
    'reference_english_prompt', 'hypothesis_transcript_in_target_language',
    'hypothesis_transcript_in_english', 'seed_embedding', 'duration',
    'anchor_similarity', 'wer', 'cer', 'semantic_score',
    'v1_weighted_df_confidence', 'v1_1_logistic_df_confidence',
    'v1_2_svm_df_confidence', 'predicted_synthetic_risk_verdict',
]


@pytest.fixture(scope='module', params=CASES,
                ids=lambda p: f'{p.parents[2].name}/{p.parent.parent.name}/{p.parent.name}')
def audio_analysis(request, processor):
    expected_path = request.param
    user = expected_path.parents[2]
    expected = json.loads(expected_path.read_text(encoding='utf-8'))
    assert all(value is not None for value in expected.values())
    result = processor.analyze(
        utterance_audio_filepath=only_audio(expected_path.parent),
        seed_audio_filepath=only_audio(user / 'seed'),
        target_language=expected_path.parent.parent.name,
        reference_target_language_prompt=expected['reference_prompt'],
        profile_id=user.name,
    )
    return result, expected, user


@pytest.mark.parametrize('check', CHECKS)
def test_framework_against_user_expected_audio(audio_analysis, check):
    result, expected, user = audio_analysis
    if check == 'status':
        assert result['status'] == 'complete', result['errors']
    elif check == 'errors':
        assert result['errors'] == []
    elif check == 'profile_id':
        assert result[check] == user.name
    elif check == 'reference_prompt':
        assert result['reference_target_language_prompt'] == expected[check]
    elif check in ('reference_english_prompt', 'hypothesis_transcript_in_target_language',
                   'hypothesis_transcript_in_english'):
        assert result[check] == expected[check]
    elif check == 'seed_embedding':
        seed = json.loads((user / 'seed_embedding.json').read_text())
        assert result[check] == pytest.approx(seed, abs=1e-4, rel=1e-4)
    elif check == 'duration':
        assert result[check] == pytest.approx(expected[check], abs=.1, rel=0)
    elif check == 'anchor_similarity':
        assert result[check] == pytest.approx(expected[check], abs=0, rel=0.01)
    elif check in ('wer', 'cer', 'semantic_score'):
        tolerance = {'wer': 0.05, 'cer': 0.1, 'semantic_score': 0.05}[check]
        assert result[check] == pytest.approx(expected[check], abs=tolerance, rel=0)
    elif check.startswith('v1'):
        model = {'v1_weighted_df_confidence': 'weighted',
                 'v1_1_logistic_df_confidence': 'logistic',
                 'v1_2_svm_df_confidence': 'svm'}[check]
        scores = result['predicted_synthetic_risk_scores']
        assert scores is not None, result['errors']
        assert scores[model] == pytest.approx(expected[check], abs=0.01, rel=0)
    else:
        assert result[check] is (expected[check] == 'yes')
