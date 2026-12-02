"""Local reference voice profiles and matching in the diarization embedding space."""

import json

import numpy as np
import pytest

from gigaam_app import voice_profiles


def vector(index):
    value = np.zeros(voice_profiles.EMBEDDING_DIMENSION, dtype=np.float32)
    value[index] = 1.0
    return value


def test_create_profile_add_samples_and_list_metadata(tmp_path):
    path = tmp_path / "voice-profiles.json"
    profile = voice_profiles.create_profile("  Иван   Петров ", path)
    voice_profiles.add_sample(profile["id"], "first.wav", vector(0), path)
    voice_profiles.add_sample(profile["id"], "second.mp3", vector(0), path)
    assert voice_profiles.list_profiles(path) == [{"id": profile["id"], "name": "Иван Петров", "samples": 2}]
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert len(stored["profiles"][0]["samples"]) == 2
    assert "first.wav" in stored["profiles"][0]["samples"][0]["name"]
    assert len(stored["profiles"][0]["samples"][0]["embedding"]) == 256


def test_empty_profile_can_be_listed_and_then_populated(tmp_path):
    path = tmp_path / "profiles.json"
    profile = voice_profiles.create_profile("Иван", path)
    assert voice_profiles.list_profiles(path) == [{"id": profile["id"], "name": "Иван", "samples": 0}]
    assert voice_profiles.profile_embeddings(path) == []
    voice_profiles.add_sample(profile["id"], "voice.wav", vector(7), path)
    assert voice_profiles.list_profiles(path)[0]["samples"] == 1
    assert voice_profiles.profile_embeddings(path)[0]["embedding"][7] == pytest.approx(1.0)


def test_profile_names_are_unique_case_insensitively(tmp_path):
    path = tmp_path / "profiles.json"
    voice_profiles.create_profile("Anna", path)
    with pytest.raises(ValueError, match="already exists"):
        voice_profiles.create_profile(" anna ", path)


def test_embeddings_are_normalised_and_invalid_values_rejected(tmp_path):
    path = tmp_path / "profiles.json"
    profile = voice_profiles.create_profile("A", path)
    voice_profiles.add_sample(profile["id"], "sample.wav", vector(1) * 4, path)
    embedding = voice_profiles.profile_embeddings(path)[0]["embedding"]
    assert np.linalg.norm(embedding) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="256"):
        voice_profiles.add_sample(profile["id"], "bad.wav", [1, 2], path)
    with pytest.raises(ValueError, match="empty"):
        voice_profiles.add_sample(profile["id"], "zero.wav", np.zeros(256), path)


def test_matching_is_thresholded_and_one_to_one(tmp_path):
    path = tmp_path / "profiles.json"
    anna = voice_profiles.create_profile("Анна", path)
    boris = voice_profiles.create_profile("Борис", path)
    voice_profiles.add_sample(anna["id"], "anna.wav", vector(0), path)
    voice_profiles.add_sample(boris["id"], "boris.wav", vector(1), path)
    matches = voice_profiles.match_speakers(np.stack([vector(0), vector(1), vector(0)]), path=path)
    assert matches[0]["name"] == "Анна"
    assert matches[1]["name"] == "Борис"
    assert matches[2] is None
    assert matches[0]["similarity"] == pytest.approx(1.0)
    assert voice_profiles.match_speakers(np.stack([vector(2)]), path=path) == [None]


def test_matching_uses_the_best_reference_sample_instead_of_a_mixed_mean(tmp_path):
    path = tmp_path / "profiles.json"
    profile = voice_profiles.create_profile("Анна", path)
    voice_profiles.add_sample(profile["id"], "anna.wav", vector(0), path)
    voice_profiles.add_sample(profile["id"], "other-1.wav", vector(1), path)
    voice_profiles.add_sample(profile["id"], "other-2.wav", vector(1), path)
    matches = voice_profiles.match_speakers(np.stack([vector(0)]), path=path)
    assert matches[0]["name"] == "Анна" and matches[0]["similarity"] == pytest.approx(1.0)


def test_fragment_matching_aggregates_weighted_evidence_and_requires_support(tmp_path):
    path = tmp_path / "profiles.json"
    profile = voice_profiles.create_profile("Анна", path)
    voice_profiles.add_sample(profile["id"], "anna.wav", vector(0), path)
    scores = [0.9, 0.8] + [0.1] * 6
    embeddings = np.stack([vector(0) * score + vector(1) * np.sqrt(1 - score ** 2) for score in scores])
    fragments = [{"embeddings": embeddings, "weights": np.asarray([1, 3] + [1] * 6)}]
    matches = voice_profiles.match_speakers(np.stack([vector(0)]), path=path, fragments=fragments, threshold=0.8)
    assert matches[0]["similarity"] == pytest.approx(0.825)
    assert matches[0]["support"] == 8
    fragments[0]["embeddings"] = embeddings[:2]
    fragments[0]["weights"] = fragments[0]["weights"][:2]
    assert voice_profiles.match_speakers(np.stack([vector(0)]), path=path, fragments=fragments, threshold=0.8) == [None]


def test_matching_rejects_an_ambiguous_runner_up(tmp_path):
    path = tmp_path / "profiles.json"
    anna = voice_profiles.create_profile("Анна", path)
    boris = voice_profiles.create_profile("Борис", path)
    voice_profiles.add_sample(anna["id"], "anna.wav", vector(0), path)
    voice_profiles.add_sample(boris["id"], "boris.wav", vector(0) * 0.98 + vector(1) * 0.2, path)
    assert voice_profiles.match_speakers(np.stack([vector(0)]), path=path) == [None]


def test_remove_sample_and_profile(tmp_path):
    path = tmp_path / "profiles.json"
    profile = voice_profiles.create_profile("Иван", path)
    sample = voice_profiles.add_sample(profile["id"], "sample.wav", vector(0), path)
    assert voice_profiles.remove_sample(profile["id"], sample["id"], path)
    assert voice_profiles.list_profiles(path) == []  # the empty profile is removed automatically
    profile = voice_profiles.create_profile("Иван", path)
    assert voice_profiles.remove_profile(profile["id"], path)
    assert not voice_profiles.remove_profile(profile["id"], path)


def test_invalid_profile_store_is_not_silently_overwritten(tmp_path):
    path = tmp_path / "profiles.json"
    path.write_text('{"version":99,"profiles":[]}', encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported or invalid"):
        voice_profiles.create_profile("New", path)
