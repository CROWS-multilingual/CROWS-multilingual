"""Regression for the reference extractor's original-file preprocessing."""
from types import SimpleNamespace

import pytest
import torch
import torchaudio

from crows_multilingual.embeddings import SpeakerEmbedder


@pytest.mark.parametrize('sample_rate', [16000, 48000])
def test_original_audio_matches_reference_preprocessing(tmp_path, monkeypatch, sample_rate):
    original = tmp_path / 'original.webm'
    original.touch()
    (tmp_path / 'original_processed.wav').touch()
    t = torch.arange(31 * sample_rate) / sample_rate
    waveform = torch.stack([.2 * torch.sin(t * 500), .1 * torch.cos(t * 700)])
    loaded, observed = [], []

    def load(path):
        loaded.append(path)
        return waveform.clone(), sample_rate

    def encode(batch, lengths):
        observed.append((batch.clone(), lengths.clone()))
        return torch.arange(192, dtype=torch.float32).reshape(1, 1, 192)

    monkeypatch.setattr(torchaudio, 'load', load)
    embedder = SpeakerEmbedder(tmp_path / 'models')
    embedder.model = SimpleNamespace(encode_batch=encode)
    result = embedder.embed(original)
    reference = waveform.mean(dim=0, keepdim=True)
    if sample_rate != 16000:
        reference = torchaudio.transforms.Resample(sample_rate, 16000)(reference)
    reference = reference[:, :480000]
    reference = reference / (reference.abs().max() + 1e-8)
    assert loaded == [str(original.resolve())]
    torch.testing.assert_close(observed[0][0], reference, rtol=0, atol=0)
    torch.testing.assert_close(observed[0][1], torch.ones(1))
    assert result == list(range(192))
    assert 'first30s:peak-normalized' in embedder.cache_identity
