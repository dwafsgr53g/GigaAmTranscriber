"""Local reference voice profiles built from the existing diarization embeddings.

Profiles contain numeric voice embeddings only; source recordings are not copied or
retained. Voice embeddings are biometric data: this store is local to the current
user account and should only contain samples the user is authorised to process.
"""

import json
import os
from pathlib import Path
import tempfile
import uuid

import numpy as np

from .paths import downloads_dir, replace_file

PROFILE_VERSION = 1
EMBEDDING_DIMENSION = 256  # pyannote community-1 / WeSpeaker ResNet34-LM
DEFAULT_MATCH_THRESHOLD = 0.72  # conservative starting point; validate against real recordings


def profiles_path():
    """Per-user profile store; GIGAAM_VOICE_PROFILES is useful for portable setups and tests."""
    override = os.environ.get("GIGAAM_VOICE_PROFILES")
    return Path(override) if override else downloads_dir().parent / "voice-profiles.json"


def _normalise_embedding(value):
    vector = np.asarray(value, dtype=np.float32).reshape(-1)
    if vector.size != EMBEDDING_DIMENSION:
        raise ValueError(f"Voice embedding must have {EMBEDDING_DIMENSION} values")
    if not np.all(np.isfinite(vector)):
        raise ValueError("Voice embedding contains non-finite values")
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-8:
        raise ValueError("Voice embedding is empty")
    return vector / norm


def _read(path=None):
    target = Path(path) if path is not None else profiles_path()
    if not target.exists():
        return target, []
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read voice profiles from {target}: {error}") from error
    if not isinstance(data, dict) or data.get("version") != PROFILE_VERSION or not isinstance(data.get("profiles"), list):
        raise ValueError(f"Unsupported or invalid voice profile file: {target}")
    profiles = []
    ids = set()
    for profile in data["profiles"]:
        if not isinstance(profile, dict):
            raise ValueError("Invalid voice profile entry")
        profile_id = str(profile.get("id", ""))
        name = " ".join(str(profile.get("name", "")).split())
        samples = profile.get("samples")
        if not profile_id or profile_id in ids or not name or not isinstance(samples, list):
            raise ValueError("Invalid voice profile metadata")
        ids.add(profile_id)
        clean_samples = []
        for sample in samples:
            if not isinstance(sample, dict) or not sample.get("id"):
                raise ValueError(f"Invalid sample in voice profile {name!r}")
            clean_samples.append({
                "id": str(sample["id"]),
                "name": Path(str(sample.get("name") or "sample")).name,
                "embedding": _normalise_embedding(sample.get("embedding")).tolist(),
            })
        # An empty profile is valid while the user is still selecting its first samples.
        profiles.append({"id": profile_id, "name": name, "samples": clean_samples})
    return target, profiles


def _write(path, profiles):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"version": PROFILE_VERSION, "profiles": profiles}, ensure_ascii=False,
                         separators=(",", ":"), allow_nan=False) + "\n"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n",
                                         dir=path.parent, prefix=path.name + ".", suffix=".tmp",
                                         delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        replace_file(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def list_profiles(path=None):
    """Small metadata-only view suitable for the GUI; embeddings never leave the backend."""
    _, profiles = _read(path)
    return [{"id": item["id"], "name": item["name"], "samples": len(item["samples"])}
            for item in profiles]


def create_profile(name, path=None):
    """Create an empty profile; a profile becomes usable after its first sample is added."""
    clean_name = " ".join(str(name or "").split())[:80]
    if not clean_name:
        raise ValueError("Enter a name for the voice profile")
    target, profiles = _read(path)
    if any(item["name"].casefold() == clean_name.casefold() for item in profiles):
        raise ValueError(f"A voice profile named {clean_name!r} already exists")
    profile = {"id": uuid.uuid4().hex, "name": clean_name, "samples": []}
    profiles.append(profile)
    _write(target, profiles)
    return {"id": profile["id"], "name": profile["name"], "samples": 0}


def add_sample(profile_id, sample_name, embedding, path=None):
    """Add an embedding for one reference recording, not the recording itself."""
    vector = _normalise_embedding(embedding)
    target, profiles = _read(path)
    profile = next((item for item in profiles if item["id"] == str(profile_id)), None)
    if profile is None:
        raise ValueError("Voice profile no longer exists")
    sample = {"id": uuid.uuid4().hex, "name": Path(str(sample_name or "sample")).name,
              "embedding": vector.tolist()}
    profile["samples"].append(sample)
    _write(target, profiles)
    return {"id": sample["id"], "name": sample["name"], "profile_id": profile["id"]}


def remove_sample(profile_id, sample_id, path=None):
    target, profiles = _read(path)
    profile = next((item for item in profiles if item["id"] == str(profile_id)), None)
    if profile is None:
        return False
    before = len(profile["samples"])
    profile["samples"] = [sample for sample in profile["samples"] if sample["id"] != str(sample_id)]
    if len(profile["samples"]) == before:
        return False
    if not profile["samples"]:
        profiles.remove(profile)
    _write(target, profiles)
    return True


def remove_profile(profile_id, path=None):
    target, profiles = _read(path)
    kept = [item for item in profiles if item["id"] != str(profile_id)]
    if len(kept) == len(profiles):
        return False
    _write(target, kept)
    return True


def profile_embeddings(path=None):
    """Return one normalised mean embedding per profile for matching in the same model space."""
    _, profiles = _read(path)
    result = []
    for profile in profiles:
        if not profile["samples"]:
            continue
        samples = np.stack([_normalise_embedding(item["embedding"]) for item in profile["samples"]])
        mean = samples.mean(axis=0)
        norm = float(np.linalg.norm(mean))
        if norm <= 1e-8:
            continue
        result.append({"id": profile["id"], "name": profile["name"], "embedding": mean / norm})
    return result


def match_speakers(centroids, threshold=DEFAULT_MATCH_THRESHOLD, path=None):
    """Match diarization centroids to unique saved profiles using cosine similarity.

    The returned list is aligned with the centroid/speaker order. Each item is either
    None or {id, name, similarity}; a profile can claim at most one speaker in a file.
    The threshold is deliberately explicit because it must be calibrated on the user's
    recordings and microphone conditions before being treated as an identity guarantee.
    """
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not -1 <= threshold <= 1:
        raise ValueError("Voice match threshold must be between -1 and 1")
    vectors = np.asarray(centroids, dtype=np.float32)
    if vectors.size == 0:
        return []
    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)
    if vectors.ndim != 2 or vectors.shape[1] != EMBEDDING_DIMENSION or not np.all(np.isfinite(vectors)):
        raise ValueError("Invalid speaker centroids")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms <= 1e-8):
        raise ValueError("Speaker centroids contain an empty embedding")
    vectors = vectors / norms
    profiles = profile_embeddings(path)
    matches = [None] * len(vectors)
    if not profiles:
        return matches
    reference = np.stack([item["embedding"] for item in profiles])
    similarities = vectors @ reference.T
    # Resolve equal-score ties deterministically: earlier diarized speakers and profiles
    # win, rather than a later duplicate voice stealing the first profile.
    candidates = sorted(
        ((float(similarities[speaker, profile]), speaker, profile)
         for speaker in range(len(vectors)) for profile in range(len(profiles))),
        key=lambda item: (-item[0], item[1], item[2]),
    )
    used_speakers, used_profiles = set(), set()
    for similarity, speaker, profile_index in candidates:
        if similarity < float(threshold):
            break
        if speaker in used_speakers or profile_index in used_profiles:
            continue
        profile = profiles[profile_index]
        matches[speaker] = {"id": profile["id"], "name": profile["name"], "similarity": similarity}
        used_speakers.add(speaker)
        used_profiles.add(profile_index)
    return matches
