"""Candidate label sets for BiomedCLIP zero-shot classification, used by
backend/agents/imaging_agent.py.

These are plain lists of short clinical phrases used as the text side of
BiomedCLIP's zero-shot image-text matching — this is NOT a diagnosis
taxonomy and NOT a comprehensive radiology ontology. Originally scoped
to only the neuro/headache-dizziness demo case; a chest/pulmonary set
was added after finding that a lung MRI, forced to classify against a
neuro-only label set, always got confidently mislabeled with a brain
finding (there was no "none of these fit" option). See
MODALITY_CONFIDENCE_FLOOR in imaging_agent.py for the general fix (a
low-confidence-modality guard) — this file's job is just to widen what
the classifier actually has a chance of getting right.

Expanding coverage further (abdomen, MSK, etc.) is future work: add a
new modality label to MODALITY_LABELS, a new finding list, and a new
entry in FINDING_LABELS_BY_MODALITY. No other code changes are needed —
imaging_agent.py looks up the right finding list by modality at call
time.
"""

# Modalities BiomedCLIP is asked to zero-shot classify the image into
# when no modality_hint is supplied.
MODALITY_LABELS = [
    "MRI brain scan",
    "MRI chest scan",
    "CT scan",
    "chest X-ray",
    "unspecified medical image",
]

# Prototype-scoped finding label set for neuro/headache-dizziness demo
# cases — NOT a comprehensive radiology ontology. Hand-picked to cover
# the findings relevant to this prototype's demo cases.
NEURO_FINDING_LABELS = [
    "normal brain MRI, no acute findings",
    "no significant abnormality",
    "white matter hyperintensity",
    "mass lesion",
    "midline shift",
    "ventricular enlargement",
    "acute infarct",
    "chronic infarct",
    "hemorrhage",
    "sinus abnormality",
    "cerebral atrophy",
    "edema",
]

# Prototype-scoped finding label set for chest/pulmonary imaging — added
# specifically so a lung/chest study has a chance of matching something
# relevant instead of being forced into the neuro-only list above.
CHEST_FINDING_LABELS = [
    "normal chest imaging, no acute findings",
    "no significant abnormality",
    "pulmonary nodule",
    "mass or tumor in lung",
    "pleural effusion",
    "pneumothorax",
    "consolidation or pneumonia",
    "pulmonary edema",
    "atelectasis",
    "pulmonary embolism",
]

# Which finding list to use once a modality is known (detected or
# hinted). "CT scan" defaults to the neuro list since this prototype's
# CT demo cases are neuro-focused too, not because CT implies brain in
# general — documented here, not assumed silently. "unspecified medical
# image" tries both lists combined, since the modality itself is
# already uncertain.
FINDING_LABELS_BY_MODALITY: dict[str, list[str]] = {
    "MRI brain scan": NEURO_FINDING_LABELS,
    "CT scan": NEURO_FINDING_LABELS,
    "MRI chest scan": CHEST_FINDING_LABELS,
    "chest X-ray": CHEST_FINDING_LABELS,
    "unspecified medical image": NEURO_FINDING_LABELS + CHEST_FINDING_LABELS,
}

# Backward-compatible alias: some callers/tests still refer to the
# original (neuro-only) name.
FINDING_LABELS = NEURO_FINDING_LABELS


def finding_labels_for_modality(modality: str) -> list[str]:
    """The finding label list to classify against for a given modality.
    Falls back to the combined neuro+chest list for any modality not in
    FINDING_LABELS_BY_MODALITY (e.g. a modality_hint the caller supplied
    that isn't one of MODALITY_LABELS) — better to try both than to
    silently pick one arbitrarily."""
    return FINDING_LABELS_BY_MODALITY.get(modality, NEURO_FINDING_LABELS + CHEST_FINDING_LABELS)
