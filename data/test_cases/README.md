# Synthetic demo/test cases

All 18 cases here are entirely synthetic and de-identified — no real
patient data. Each validates against `backend/models/schemas.py`'s
`CaseInput`. Referenced images are the procedurally-generated
placeholders in `data/images/` (see that folder's own README) — not
real MRI scans.

| Case | Shape | Covers (build-guide matrix) |
|---|---|---|
| CASE001 | text only | Text only -> full pipeline -> report |
| CASE001_with_image | text + image | Text + MRI image -> fused report |
| CASE002_text_only | text only | Text only, different presentation (cardiac) |
| CASE003_image_only | image only | Image only -> full pipeline -> report |
| CASE004_text_and_image | text + image | Text + MRI image -> fused report |
| CASE005_text_and_medical_report | text + medical_report | Text + MRI report (text) -> Clinical Agent handles both fields |
| CASE006_medical_report_only | medical_report only | Clinical Agent given only a report, no free-text history |
| CASE007_high_confidence_candidate | text only | High confidence case -> report without optimizer running |
| CASE008_low_confidence_candidate | text only, vague | Low confidence case -> optimizer runs (capped at 3 iterations) |
| CASE009_elderly_patient | text only | Elderly patient, extensive vascular history |
| CASE010_pediatric_patient | text only | Pediatric patient, no history |
| CASE011_with_labs | text + labs | Labs dict populated alongside clinical text |
| CASE012_extensive_history | text only | Long history list (6 conditions) |
| CASE013_minimal_no_content | nothing | Edge case: no clinical_text/medical_report/image at all |
| CASE014_headache_focused | text only | Headache-predominant presentation (migraine) |
| CASE015_dizziness_focused | text only | Dizziness-predominant presentation (BPPV-like) |
| CASE016_multiple_symptoms_with_image | text + image | Multiple symptoms + imaging, vascular risk factors |
| CASE017_chest_pulmonary | text + image | Chest/pulmonary presentation — exercises the chest finding vocabulary and RAG corpus added after a lung MRI was found being misclassified against neuro-only labels; the referenced image is still a placeholder shape (not a real chest scan), so this case exercises the clinical-text path and the corpus, not real chest image recognition |

Two matrix scenarios have no dedicated case file because they aren't
about the *input shape* — they're about external services failing
(Qdrant/Qdrant, PubMed unreachable) and about an invalid image upload.
Those are covered directly in `backend/tests/test_integration.py` by
mocking the failure at the boundary and (for the invalid upload) by
POSTing a non-image file — not by a `CaseInput` fixture, since the
failure isn't a property of the case data itself.

"High confidence" and "low confidence" candidates are *candidates*, not
guarantees — actual confidence depends on the live RAG/evidence/fusion
pipeline (and currently on whether `GEMINI_API_KEY` is configured; see
the repo's root README/HANDOFF notes). They're picked to plausibly land
on either side of the 0.65 threshold when run for real, not hardcoded
to do so.
