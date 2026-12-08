"""Tests for the cached Bedrock model catalog used by GET /models."""

import pytest

import api.models.bedrock as bedrock_module
from api.models.bedrock import BedrockModel

GLOBAL_PROFILE_ID = "global.anthropic.claude-sonnet-4-6"
GLOBAL_CATALOG = {GLOBAL_PROFILE_ID: {"modalities": ["TEXT", "IMAGE"]}}
GLOBAL_METADATA = {
    GLOBAL_PROFILE_ID: {
        "underlying_model_id": "anthropic.claude-sonnet-4-6",
        "profile_type": "SYSTEM_DEFINED",
    }
}


@pytest.fixture
def model_cache(monkeypatch):
    """Isolate the module-level catalog and force a short, known TTL."""
    monkeypatch.setattr(bedrock_module, "MODEL_LIST_CACHE_TTL", 300)
    monkeypatch.setattr(bedrock_module, "bedrock_model_list", {})
    monkeypatch.setattr(bedrock_module, "profile_metadata", {})
    monkeypatch.setattr(bedrock_module, "_model_list_cached_at", 0.0)
    return bedrock_module


def test_ttl_skips_second_bedrock_refresh(model_cache, monkeypatch):
    calls = {"count": 0}

    def fake_list_bedrock_models():
        calls["count"] += 1
        return GLOBAL_CATALOG.copy(), GLOBAL_METADATA.copy()

    monkeypatch.setattr(model_cache, "list_bedrock_models", fake_list_bedrock_models)

    first = BedrockModel().list_models()
    second = BedrockModel().list_models()

    assert calls["count"] == 1
    assert GLOBAL_PROFILE_ID in first
    assert first == second


def test_failed_refresh_keeps_previous_global_profile(model_cache, monkeypatch):
    model_cache.bedrock_model_list = GLOBAL_CATALOG.copy()
    model_cache.profile_metadata = GLOBAL_METADATA.copy()
    # Expire the cache so the next call attempts a refresh.
    model_cache._model_list_cached_at = 0.0

    def boom():
        raise RuntimeError("bedrock unavailable")

    monkeypatch.setattr(model_cache, "list_bedrock_models", boom)

    result = BedrockModel().list_models()

    assert GLOBAL_PROFILE_ID in result
    assert model_cache.bedrock_model_list[GLOBAL_PROFILE_ID]["modalities"] == ["TEXT", "IMAGE"]
    # Cache stays stale so a later request retries the refresh.
    assert model_cache._model_list_cached_at == 0.0
