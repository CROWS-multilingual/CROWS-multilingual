"""Offline checks for exported database fixtures and the requested verdict rule."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('export_test_references', ROOT / 'tools/export_test_references.py')
exporter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exporter)
USERS = [ROOT / 'tests' / user_id for user_id in (
    '1c30d8ec-1421-489f-82bb-0b272f5cdc55',
    '1cd4fa1d-e61a-49c3-b160-b7c52b99c908',
)]
USERS = [user for user in USERS if user.is_dir()]


@pytest.mark.parametrize('weighted,svm,logistic,expected', [
    (.5262, .5683, 1.0, 'no'),
    (.5262001, 0, 0, 'yes'),
    (0, .5683001, 0, 'yes'),
    (.5828, 0, 0, 'yes'),
    (None, None, None, 'no'),
    (None, .6, None, 'yes'),
])
def test_requested_verdict_thresholds(weighted, svm, logistic, expected):
    assert exporter.verdict({
        'v1_weighted_df_confidence': weighted,
        'v1_2_svm_df_confidence': svm,
        'v1_1_logistic_df_confidence': logistic,
    }) == expected


@pytest.mark.parametrize('directory', [d for user in USERS for d in exporter.recording_directories(user)], ids=lambda d: f'{d.parent.name}/{d.name}')
def test_exported_reference_files(directory):
    expected = json.loads((directory / 'expected.json').read_text(encoding='utf-8'))
    assert all(value is not None for value in expected.values())
    assert expected['speaker_embedding_row_found']
    for key in exporter.TEXT_FIELDS:
        assert (directory / f'{key}.txt').read_text(encoding='utf-8') == (expected[key] or '')
    for key in exporter.SCORE_FIELDS:
        assert json.loads((directory / f'{key}.json').read_text()) == expected[key]
    assert (directory / 'predicted_synthetic_risk_verdict.txt').read_text() == exporter.verdict(expected)
    assert expected['predicted_synthetic_risk_verdict'] == exporter.verdict(expected)
    if not expected['speaker_embedding_row_found']:
        assert expected['anchor_similarity'] is None


@pytest.mark.parametrize('user', USERS, ids=lambda p: p.name)
def test_seed_embedding(user):
    embedding = json.loads((user / 'seed_embedding.json').read_text())
    assert isinstance(embedding, list) and len(embedding) == 192
    assert all(isinstance(value, (float, int)) for value in embedding)
