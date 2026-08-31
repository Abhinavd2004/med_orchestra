"""Tests for backend.agents.imaging_agent.

BiomedCLIP is never loaded or run for real here. `_MODEL`, `_PREPROCESS`,
and `_TOKENIZER` are monkeypatched with fakes whose `encode_image` /
`encode_text` return hand-constructed embeddings with known cosine
similarities, so the real cosine-similarity + softmax pipeline in
imaging_agent.py runs against controlled, predictable inputs.
"""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch

from backend.agents import imaging_agent
from backend.agents.imaging_labels import FINDING_LABELS, MODALITY_LABELS
from backend.models.schemas import ImagingFindings

DEMO_IMAGE = str(
    Path(__file__).resolve().parents[2] / "data" / "images" / "synthetic_demo_brain_mri_001.png"
)


def _image_features(dim: int) -> torch.Tensor:
    """A single unit vector along axis 0 — the "image" side of the fake
    embedding space."""
    vec = torch.zeros(1, dim)
    vec[0, 0] = 1.0
    return vec


def _text_features(cosines: list[float]) -> torch.Tensor:
    """One unit vector per cosine value, each with its own orthogonal
    axis, so each label's cosine similarity with `_image_features` is
    exactly the requested value, independent of the others."""
    dim = len(cosines) + 1
    rows = []
    for i, cosine in enumerate(cosines):
        row = torch.zeros(dim)
        row[0] = cosine
        row[i + 1] = max(0.0, 1 - cosine**2) ** 0.5
        rows.append(row)
    return torch.stack(rows)


def _install_fake_model(monkeypatch, encode_image_returns, encode_text_returns):
    fake_model = MagicMock()
    fake_model.encode_image.side_effect = encode_image_returns
    fake_model.encode_text.side_effect = encode_text_returns

    monkeypatch.setattr(imaging_agent, "_MODEL", fake_model)
    monkeypatch.setattr(imaging_agent, "_PREPROCESS", lambda pil_image: torch.zeros(3))
    monkeypatch.setattr(imaging_agent, "_TOKENIZER", lambda labels: labels)
    return fake_model


async def test_valid_image_classifies_modality_and_ties_two_findings(monkeypatch):
    modality_cosines = [1.0] + [-1.0] * (len(MODALITY_LABELS) - 1)
    finding_cosines = [0.0] * len(FINDING_LABELS)
    finding_cosines[0] = 1.0
    finding_cosines[2] = 1.0
    for i in range(len(finding_cosines)):
        if i not in (0, 2):
            finding_cosines[i] = -1.0

    fake_model = _install_fake_model(
        monkeypatch,
        encode_image_returns=[
            _image_features(len(MODALITY_LABELS) + 1),
            _image_features(len(FINDING_LABELS) + 1),
        ],
        encode_text_returns=[
            _text_features(modality_cosines),
            _text_features(finding_cosines),
        ],
    )

    result = await imaging_agent.analyze_image(DEMO_IMAGE)

    assert isinstance(result, ImagingFindings)
    assert set(result.model_dump().keys()) == {"modality", "findings", "confidence"}
    assert result.modality == "MRI brain scan"
    assert result.findings == [FINDING_LABELS[0], FINDING_LABELS[2]]
    assert result.confidence == pytest.approx(0.5, abs=0.02)
    assert fake_model.encode_image.call_count == 2


async def test_modality_hint_skips_modality_classification(monkeypatch):
    finding_cosines = [-1.0] * len(FINDING_LABELS)
    finding_cosines[5] = 1.0

    fake_model = _install_fake_model(
        monkeypatch,
        encode_image_returns=[_image_features(len(FINDING_LABELS) + 1)],
        encode_text_returns=[_text_features(finding_cosines)],
    )

    result = await imaging_agent.analyze_image(DEMO_IMAGE, modality_hint="CT scan")

    assert result.modality == "CT scan"
    assert result.findings == [FINDING_LABELS[5]]
    assert fake_model.encode_image.call_count == 1
    assert fake_model.encode_text.call_count == 1


async def test_findings_fallback_to_top_label_when_none_clear_threshold(monkeypatch):
    uniform_cosines = [0.5] * len(FINDING_LABELS)

    _install_fake_model(
        monkeypatch,
        encode_image_returns=[_image_features(len(FINDING_LABELS) + 1)],
        encode_text_returns=[_text_features(uniform_cosines)],
    )

    result = await imaging_agent.analyze_image(DEMO_IMAGE, modality_hint="MRI brain scan")

    expected_uniform_score = 1 / len(FINDING_LABELS)
    assert expected_uniform_score < imaging_agent.FINDING_THRESHOLD
    assert result.findings == [FINDING_LABELS[0]]
    assert result.confidence == pytest.approx(expected_uniform_score, abs=0.001)


async def test_missing_file_raises_typed_error():
    with pytest.raises(imaging_agent.UnsupportedImageError, match="not found"):
        await imaging_agent.analyze_image("data/images/does_not_exist.png")


async def test_unsupported_file_type_raises_typed_error(tmp_path):
    bad_file = tmp_path / "notes.txt"
    bad_file.write_text("not an image")

    with pytest.raises(imaging_agent.UnsupportedImageError, match="Unsupported image type"):
        await imaging_agent.analyze_image(str(bad_file))


async def test_chest_modality_uses_chest_finding_labels(monkeypatch):
    from backend.agents.imaging_labels import CHEST_FINDING_LABELS

    modality_cosines = [-1.0] * len(MODALITY_LABELS)
    modality_cosines[MODALITY_LABELS.index("MRI chest scan")] = 1.0

    finding_cosines = [-1.0] * len(CHEST_FINDING_LABELS)
    finding_cosines[2] = 1.0  # "pulmonary nodule"

    fake_model = _install_fake_model(
        monkeypatch,
        encode_image_returns=[
            _image_features(len(MODALITY_LABELS) + 1),
            _image_features(len(CHEST_FINDING_LABELS) + 1),
        ],
        encode_text_returns=[
            _text_features(modality_cosines),
            _text_features(finding_cosines),
        ],
    )

    result = await imaging_agent.analyze_image(DEMO_IMAGE)

    assert result.modality == "MRI chest scan"
    assert result.findings == [CHEST_FINDING_LABELS[2]]
    assert fake_model.encode_image.call_count == 2


async def test_out_of_scope_modality_returns_explicit_unsupported_result(monkeypatch):
    """A body region/study type this prototype's label set doesn't
    cover (e.g. an abdominal or MSK MRI, or -- the real case that
    motivated this -- a lung MRI before chest support existed) should
    never be silently forced into the least-wrong neuro label. Modeled
    here as a uniform (maximally uncertain) score across all
    MODALITY_LABELS candidates."""
    uniform_modality_cosines = [0.5] * len(MODALITY_LABELS)

    fake_model = _install_fake_model(
        monkeypatch,
        encode_image_returns=[_image_features(len(MODALITY_LABELS) + 1)],
        encode_text_returns=[_text_features(uniform_modality_cosines)],
    )

    result = await imaging_agent.analyze_image(DEMO_IMAGE)

    assert result.modality == imaging_agent.UNSUPPORTED_MODALITY_LABEL
    assert result.findings == [imaging_agent.UNSUPPORTED_FINDING_LABEL]
    expected_uniform_score = 1 / len(MODALITY_LABELS)
    assert result.confidence == pytest.approx(expected_uniform_score, abs=0.01)
    assert expected_uniform_score < imaging_agent.MODALITY_CONFIDENCE_FLOOR
    # Finding classification is never attempted when modality itself is
    # out of scope -- only one encode_image/encode_text pair (modality).
    assert fake_model.encode_image.call_count == 1
    assert fake_model.encode_text.call_count == 1


async def test_modality_hint_bypasses_confidence_floor_and_uses_combined_findings(monkeypatch):
    """An explicit hint is trusted as-is and skips the confidence-floor
    guard entirely -- even for a modality string that isn't one of
    MODALITY_LABELS, in which case finding_labels_for_modality() falls
    back to the combined neuro+chest list rather than guessing which
    one applies."""
    from backend.agents.imaging_labels import CHEST_FINDING_LABELS, NEURO_FINDING_LABELS

    combined = NEURO_FINDING_LABELS + CHEST_FINDING_LABELS
    finding_cosines = [-1.0] * len(combined)
    finding_cosines[0] = 1.0

    fake_model = _install_fake_model(
        monkeypatch,
        encode_image_returns=[_image_features(len(combined) + 1)],
        encode_text_returns=[_text_features(finding_cosines)],
    )

    result = await imaging_agent.analyze_image(DEMO_IMAGE, modality_hint="MRI abdomen scan")

    assert result.modality == "MRI abdomen scan"
    assert result.findings == [combined[0]]
    assert fake_model.encode_image.call_count == 1
