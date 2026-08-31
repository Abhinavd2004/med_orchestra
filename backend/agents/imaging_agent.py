"""Medical Imaging Agent.

Zero-shot medical image classification via BiomedCLIP
(microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224, loaded
through open_clip's Hugging Face hub integration) — a pretrained
biomedical vision-language embedding model. This is NOT an LLM, is NOT
fine-tuned, and this file calls no LLM API: classification is pure
cosine-similarity zero-shot matching between the image embedding and a
fixed set of candidate text labels (see imaging_labels.py).

IMPORTANT: this is a zero-shot classifier bounded to a fixed,
prototype-scoped label set. It is NOT a clinically validated
diagnostic imaging model. Its output is presented to clinicians as
decision support only, never as an autonomous diagnosis.

Named "Medical Imaging Agent" rather than "MRI Agent": MRI is the only
modality demoed for the Sept 1 milestone, but the model and label
design (MODALITY_LABELS in imaging_labels.py) are meant to extend to
CT, X-ray, etc. without renaming this module. Neuro and chest/pulmonary
finding vocabularies are both supported (see imaging_labels.py's
FINDING_LABELS_BY_MODALITY); a body region/study type outside both
returns an explicit "unsupported/unrecognized modality" result rather
than a confidently wrong guess — see MODALITY_CONFIDENCE_FLOOR below.

This module should only be invoked when a case actually has an image —
analyze_image() assumes image_path is present. The "no image provided"
case (CaseInput.image_path is None) is handled upstream by the caller
skipping this agent entirely, not by this function.
"""

import asyncio
from pathlib import Path

import open_clip
import torch
from PIL import Image

from backend.agents.imaging_labels import MODALITY_LABELS, finding_labels_for_modality
from backend.models.schemas import ImagingFindings

MODEL_NAME = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"

# Softmax score a finding label must clear to be included in the output.
# A documented prototype default, not tuned against real clinical data.
FINDING_THRESHOLD = 0.15

# Softmax score the TOP modality label must clear before it's trusted at
# all (only applies when no modality_hint is given — a hint is always
# trusted as-is). Below this, none of MODALITY_LABELS is a confident
# match — e.g. a body region/study type this prototype's label set
# doesn't cover (abdomen, MSK, etc.) — and the classifier would
# otherwise be forced to confidently mislabel it as the least-wrong
# option (this is exactly what happened with a lung MRI being called a
# brain scan before this guard existed). With 5 modality candidates,
# uniform chance is 0.2; this is a documented prototype default above
# that, not empirically validated against real out-of-scope images.
MODALITY_CONFIDENCE_FLOOR = 0.3

UNSUPPORTED_MODALITY_LABEL = "unsupported/unrecognized modality"
UNSUPPORTED_FINDING_LABEL = "outside supported label scope — see imaging_labels.py"

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".dcm"}


class UnsupportedImageError(ValueError):
    """Raised when an image path is missing or not a supported file type."""


# Module-level cache: BiomedCLIP + its preprocessing transform + its
# tokenizer are loaded once, on first use, and reused for every
# subsequent call — loading is expensive, inference is not.
_MODEL = None
_PREPROCESS = None
_TOKENIZER = None


def _load_model():
    global _MODEL, _PREPROCESS, _TOKENIZER
    if _MODEL is None:
        model, preprocess = open_clip.create_model_from_pretrained(MODEL_NAME)
        model.eval()
        _MODEL = model
        _PREPROCESS = preprocess
        _TOKENIZER = open_clip.get_tokenizer(MODEL_NAME)
    return _MODEL, _PREPROCESS, _TOKENIZER


def _validate_image_path(image_path: str) -> Path:
    path = Path(image_path)
    if not path.is_file():
        raise UnsupportedImageError(f"Image file not found: {image_path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise UnsupportedImageError(
            f"Unsupported image type {path.suffix!r} for {image_path}; "
            f"supported types: {sorted(SUPPORTED_EXTENSIONS)}"
        )
    return path


def _load_pil_image(path: Path) -> Image.Image:
    if path.suffix.lower() == ".dcm":
        try:
            import pydicom
        except ImportError as exc:
            raise UnsupportedImageError(
                "DICOM support requires the optional 'pydicom' package "
                "(not installed); convert the file to PNG/JPEG first."
            ) from exc
        dataset = pydicom.dcmread(str(path))
        return Image.fromarray(dataset.pixel_array).convert("RGB")
    return Image.open(path).convert("RGB")


def _zero_shot_scores(
    model, preprocess, tokenizer, pil_image: Image.Image, labels: list[str]
) -> list[float]:
    """Cosine-similarity zero-shot classification of `pil_image` against
    `labels`, returned as a softmax probability distribution over labels."""
    image_input = preprocess(pil_image).unsqueeze(0)
    text_input = tokenizer(labels)

    with torch.no_grad():
        image_features = model.encode_image(image_input)
        text_features = model.encode_text(text_input)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        logits = (100.0 * image_features @ text_features.T).softmax(dim=-1)

    return logits[0].tolist()


def _analyze_sync(image_path: str, modality_hint: str | None) -> ImagingFindings:
    path = _validate_image_path(image_path)
    model, preprocess, tokenizer = _load_model()
    pil_image = _load_pil_image(path)

    if modality_hint is not None:
        modality = modality_hint
    else:
        modality_scores = _zero_shot_scores(
            model, preprocess, tokenizer, pil_image, MODALITY_LABELS
        )
        top_index = modality_scores.index(max(modality_scores))
        top_modality_score = modality_scores[top_index]

        if top_modality_score < MODALITY_CONFIDENCE_FLOOR:
            # None of MODALITY_LABELS is a confident match. Say so
            # explicitly instead of confidently picking the
            # least-wrong option — see MODALITY_CONFIDENCE_FLOOR above.
            return ImagingFindings(
                modality=UNSUPPORTED_MODALITY_LABEL,
                findings=[UNSUPPORTED_FINDING_LABEL],
                confidence=top_modality_score,
            )

        modality = MODALITY_LABELS[top_index]

    finding_labels = finding_labels_for_modality(modality)
    finding_scores = _zero_shot_scores(model, preprocess, tokenizer, pil_image, finding_labels)
    ranked = sorted(zip(finding_labels, finding_scores), key=lambda pair: pair[1], reverse=True)

    # Always keep at least the top-scoring finding, even if nothing
    # clears FINDING_THRESHOLD — findings must never be empty.
    findings = [label for label, score in ranked if score > FINDING_THRESHOLD]
    if not findings:
        findings = [ranked[0][0]]

    confidence = ranked[0][1]

    return ImagingFindings(modality=modality, findings=findings, confidence=confidence)


async def analyze_image(image_path: str, modality_hint: str | None = None) -> ImagingFindings:
    """Classify a medical image via BiomedCLIP zero-shot matching.

    Only call this when image_path is present. Runs the synchronous,
    CPU/GPU-bound BiomedCLIP inference in the default executor so this
    stays non-blocking for the event loop.
    """
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _analyze_sync, image_path, modality_hint)
