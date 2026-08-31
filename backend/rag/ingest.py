"""Offline biomedical knowledge-base ingestion into Qdrant.

Corpus: this module ships a SMALL, entirely SYNTHETIC starter corpus —
21 short, hand-authored reference passages covering the headache /
dizziness / hypertension / neuro-differential topics this prototype's
demo test cases touch, plus a small chest/pulmonary set (added after
the imaging agent gained chest-finding support — see
backend/agents/imaging_labels.py). Every document's "source" field is
honestly "synthetic": none of this text is copied or fetched from any real
publication, guideline, or abstract. Swapping in a real-fetch path
(PubMed abstracts, WHO guideline PDFs, etc., each labeled with its real
citation in "source" instead of "synthetic") is future work — CORPUS
and _load_corpus() below are the seam to extend or replace.

Run as a script to (re)build the "medorchestrate_kb" Qdrant collection:
    python -m backend.rag.ingest
"""

import os
import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from backend.rag.embeddings import EMBEDDING_DIM, embed_text

COLLECTION_NAME = "medorchestrate_kb"

# "Tokens" here are approximated as whitespace-split words — good enough
# for this prototype's short synthetic corpus, not a real tokenizer.
CHUNK_MAX_TOKENS = 400

LOCAL_QDRANT_PATH = os.path.join("data", "qdrant_local")

CORPUS = [
    {
        "doc_id": "headache-overview",
        "source": "synthetic",
        "text": (
            "Headache is broadly divided into primary headache disorders, "
            "where the headache itself is the condition (migraine, tension-"
            "type headache, cluster headache), and secondary headache, "
            "where head pain is a symptom of another underlying process "
            "(vascular, infectious, structural, or metabolic). Most "
            "headache presentations in outpatient and emergency settings "
            "are primary and benign, but a careful history should screen "
            "for features suggesting a secondary cause before assuming a "
            "primary headache disorder."
        ),
    },
    {
        "doc_id": "migraine-overview",
        "source": "synthetic",
        "text": (
            "Migraine typically presents as recurrent, moderate-to-severe, "
            "often unilateral, throbbing headache lasting 4 to 72 hours, "
            "commonly accompanied by nausea, vomiting, and sensitivity to "
            "light and sound. About a quarter of patients experience an "
            "aura — transient visual, sensory, or speech disturbances — "
            "preceding the headache. Common triggers include stress, poor "
            "sleep, certain foods, hormonal changes, and dehydration. "
            "First-line acute treatment includes NSAIDs or triptans; "
            "frequent attacks may warrant preventive therapy."
        ),
    },
    {
        "doc_id": "tension-headache-overview",
        "source": "synthetic",
        "text": (
            "Tension-type headache is the most common primary headache "
            "disorder, described as bilateral, pressing or tightening "
            "('band-like') pain of mild to moderate intensity, typically "
            "without nausea or significant sensitivity to light or sound. "
            "It is often related to stress, poor posture, or muscle "
            "tension in the neck and scalp. Episodes usually respond well "
            "to simple analgesics, stress management, and physical "
            "measures such as stretching or massage."
        ),
    },
    {
        "doc_id": "cluster-headache-overview",
        "source": "synthetic",
        "text": (
            "Cluster headache causes severe, strictly unilateral pain "
            "centered around one eye or temple, lasting 15 minutes to 3 "
            "hours, often occurring in clusters of daily attacks over "
            "weeks. It is typically accompanied by ipsilateral autonomic "
            "features such as tearing, nasal congestion, eyelid drooping, "
            "or facial sweating, and patients are often restless or "
            "agitated during attacks, in contrast to migraine sufferers "
            "who prefer stillness. High-flow oxygen and triptans are "
            "common acute treatments."
        ),
    },
    {
        "doc_id": "secondary-headache-red-flags",
        "source": "synthetic",
        "text": (
            "Certain headache features should prompt evaluation for a "
            "secondary cause rather than assuming a primary headache "
            "disorder: sudden 'thunderclap' onset reaching maximum "
            "intensity within seconds, new headache after age 50, "
            "headache with fever or neck stiffness, headache with focal "
            "neurologic deficits or altered consciousness, headache "
            "worsened by position or Valsalva maneuver, progressively "
            "worsening headache pattern, new headache in pregnancy or "
            "postpartum, headache with papilledema, and new headache "
            "following head trauma. Any of these warrants prompt imaging "
            "or further workup."
        ),
    },
    {
        "doc_id": "dizziness-vertigo-overview",
        "source": "synthetic",
        "text": (
            "Dizziness is a nonspecific symptom that patients may use to "
            "describe vertigo (a false sensation of spinning or motion), "
            "presyncope (a feeling of near-fainting, often from reduced "
            "cerebral perfusion), disequilibrium (a sense of imbalance "
            "when walking, often from a sensory or motor deficit), or "
            "nonspecific lightheadedness. Distinguishing which of these a "
            "patient means, along with timing, triggers, and associated "
            "symptoms, is central to narrowing the differential diagnosis."
        ),
    },
    {
        "doc_id": "bppv-overview",
        "source": "synthetic",
        "text": (
            "Benign paroxysmal positional vertigo (BPPV) is caused by "
            "displaced otolith crystals in the semicircular canals and "
            "produces brief episodes of vertigo, typically lasting "
            "seconds to about a minute, triggered by specific head "
            "movements such as rolling over in bed or looking upward. It "
            "is diagnosed clinically with positional testing (e.g. the "
            "Dix-Hallpike maneuver) and is usually treated effectively "
            "with canalith repositioning maneuvers rather than medication."
        ),
    },
    {
        "doc_id": "vestibular-neuritis-overview",
        "source": "synthetic",
        "text": (
            "Vestibular neuritis presents as acute, continuous vertigo "
            "lasting days, often with nausea, vomiting, and unsteady gait, "
            "typically following a viral illness and without hearing loss "
            "(hearing loss suggests labyrinthitis instead). Symptoms "
            "gradually improve over days to weeks as central compensation "
            "occurs. It is important to distinguish this peripheral cause "
            "from a central cause such as posterior circulation stroke, "
            "which can present similarly but requires urgent imaging."
        ),
    },
    {
        "doc_id": "orthostatic-hypotension-dizziness",
        "source": "synthetic",
        "text": (
            "Orthostatic hypotension causes lightheadedness or presyncope "
            "on standing, due to a drop in blood pressure that is not "
            "adequately compensated by heart rate and vascular tone "
            "changes. Common contributors include dehydration, "
            "antihypertensive medications, autonomic dysfunction, and "
            "prolonged bed rest. It is diagnosed by measuring blood "
            "pressure and heart rate lying and then standing, and "
            "management focuses on the underlying cause, hydration, and "
            "medication review."
        ),
    },
    {
        "doc_id": "vestibular-migraine-overview",
        "source": "synthetic",
        "text": (
            "Vestibular migraine causes episodic vertigo or dizziness "
            "lasting minutes to days, occurring in patients with a "
            "current or past history of migraine, often but not always "
            "accompanied by headache during the episode. Associated "
            "features can include light and sound sensitivity, visual "
            "aura, and motion sensitivity. It is a diagnosis of exclusion "
            "after ruling out other vestibular and central causes, and "
            "responds to standard migraine preventive and lifestyle "
            "measures."
        ),
    },
    {
        "doc_id": "hypertension-overview",
        "source": "synthetic",
        "text": (
            "Hypertension is a common, usually asymptomatic chronic "
            "condition defined by persistently elevated blood pressure. "
            "Long-standing uncontrolled hypertension is a major risk "
            "factor for stroke, heart failure, coronary artery disease, "
            "and chronic kidney disease. Management includes lifestyle "
            "modification (sodium reduction, weight management, exercise) "
            "and antihypertensive medications such as ACE inhibitors, "
            "ARBs, calcium channel blockers, and thiazide diuretics, "
            "individualized to the patient's comorbidities."
        ),
    },
    {
        "doc_id": "hypertensive-emergency-overview",
        "source": "synthetic",
        "text": (
            "Hypertensive emergency is severely elevated blood pressure "
            "accompanied by acute end-organ damage — for example "
            "hypertensive encephalopathy (headache, confusion, visual "
            "disturbance, seizure), acute pulmonary edema, aortic "
            "dissection, or acute kidney injury. It requires prompt, "
            "carefully controlled blood pressure reduction, typically "
            "with intravenous agents in a monitored setting, in contrast "
            "to asymptomatic severe hypertension, which is usually managed "
            "more gradually with oral medication adjustment."
        ),
    },
    {
        "doc_id": "hypertension-stroke-risk",
        "source": "synthetic",
        "text": (
            "Chronic hypertension is the single most important modifiable "
            "risk factor for both ischemic and hemorrhagic stroke. It "
            "promotes atherosclerosis in large vessels and small-vessel "
            "disease that can cause lacunar infarcts and chronic white "
            "matter changes visible on MRI. In a patient presenting with "
            "headache and dizziness who has a history of hypertension, "
            "cerebrovascular causes should be considered alongside more "
            "common benign explanations, particularly if there are focal "
            "neurologic symptoms."
        ),
    },
    {
        "doc_id": "stroke-tia-headache-dizziness-differential",
        "source": "synthetic",
        "text": (
            "When a patient presents with headache and dizziness together, "
            "particularly with a vascular risk factor such as "
            "hypertension, diabetes, or atrial fibrillation, cerebrovascular "
            "causes deserve consideration alongside benign primary "
            "headache and peripheral vestibular disorders. Posterior "
            "circulation stroke or transient ischemic attack can present "
            "with vertigo, unsteady gait, headache, double vision, "
            "slurred speech, or limb weakness, and can be mistaken for "
            "peripheral vestibular disease if these accompanying features "
            "are not specifically sought. Sudden severe ('thunderclap') "
            "headache raises concern for subarachnoid hemorrhage. "
            "Red-flag features warranting urgent brain imaging include "
            "focal neurologic deficits, gait ataxia out of proportion to "
            "reported dizziness, direction-changing or vertical nystagmus, "
            "inability to stand unsupported, and new severe headache "
            "unlike the patient's usual pattern. In lower-risk patients "
            "without red flags, a peripheral cause (BPPV, vestibular "
            "neuritis, vestibular migraine) or a primary headache "
            "disorder remains more likely, and imaging can often be "
            "deferred pending clinical course. Clinical decision tools "
            "combining history, exam findings (such as a normal "
            "head-impulse-nystagmus-test-of-skew battery), and risk "
            "factors help guide when urgent MRI or CT is warranted versus "
            "outpatient follow-up. Because both benign and dangerous "
            "causes can present with an overlapping symptom pair of "
            "headache and dizziness, documentation of the full symptom "
            "timeline, triggers, and associated neurologic symptoms is "
            "essential to appropriately triage these patients."
        ),
    },
    {
        "doc_id": "brain-mri-findings-overview",
        "source": "synthetic",
        "text": (
            "Brain MRI findings relevant to headache and dizziness "
            "work-ups span a spectrum from normal to acutely dangerous. A "
            "normal brain MRI with no acute findings is the most common "
            "result in benign presentations and is reassuring against "
            "structural or vascular causes. White matter hyperintensities "
            "are common, often age- or hypertension-related, small-vessel "
            "changes that are usually chronic and nonspecific rather than "
            "an acute explanation for new symptoms. A mass lesion (tumor, "
            "abscess, or other space-occupying process) can cause "
            "headache from raised intracranial pressure and, depending on "
            "location, dizziness or focal deficits; associated midline "
            "shift indicates significant mass effect requiring urgent "
            "attention. Ventricular enlargement can reflect hydrocephalus "
            "or diffuse atrophy depending on the clinical context. An "
            "acute infarct on diffusion-weighted imaging indicates a new "
            "ischemic stroke and is a time-sensitive finding, while a "
            "chronic infarct reflects a prior, already-completed event. "
            "Hemorrhage on MRI is an acute finding requiring urgent "
            "evaluation regardless of the presenting symptom. Sinus "
            "abnormality (e.g. sinusitis incidentally seen on a brain "
            "MRI) can occasionally explain headache directly. Cerebral "
            "atrophy and mild edema are nonspecific findings whose "
            "significance depends heavily on the clinical picture and "
            "comparison with prior imaging when available."
        ),
    },
    {
        "doc_id": "meningitis-red-flags-overview",
        "source": "synthetic",
        "text": (
            "Meningitis should be considered in a patient with headache "
            "accompanied by fever, neck stiffness, photophobia, or altered "
            "mental status, and can also present with dizziness or "
            "unsteadiness. It is a time-critical diagnosis: bacterial "
            "meningitis in particular can progress rapidly and requires "
            "urgent antibiotics, often before confirmatory testing such as "
            "lumbar puncture is completed. Any headache presentation with "
            "these accompanying features should prompt urgent evaluation "
            "rather than being assumed to be a primary headache disorder."
        ),
    },
    # --- Chest/pulmonary passages -----------------------------------
    # Added after finding the imaging agent had no non-neuro finding
    # vocabulary at all: a lung MRI was being forced into a brain-only
    # label set (see backend/agents/imaging_labels.py's docstring), and
    # even after fixing that, retrieval still needed something relevant
    # to actually find for a chest-related query. Same synthetic-only
    # convention as the rest of this corpus.
    {
        "doc_id": "chest-pain-differential-overview",
        "source": "synthetic",
        "text": (
            "Chest pain has a broad differential spanning cardiac, "
            "pulmonary, and musculoskeletal causes. Cardiac causes "
            "include coronary artery disease and myocardial infarction, "
            "typically pressure-like pain that may radiate to the arm or "
            "jaw. Pulmonary causes include pulmonary embolism (sudden "
            "onset, often with shortness of breath), pneumothorax "
            "(sudden, sharp, pleuritic pain), and pneumonia (pain worse "
            "with breathing, often with fever and cough). Musculoskeletal "
            "causes are usually reproducible with palpation or movement "
            "and are more benign. Distinguishing between these relies on "
            "onset, quality, associated symptoms, and risk factors."
        ),
    },
    {
        "doc_id": "pulmonary-nodule-overview",
        "source": "synthetic",
        "text": (
            "A pulmonary nodule is a small, round opacity found on chest "
            "imaging, most often incidentally. Most pulmonary nodules are "
            "benign (old granulomas, benign tumors), but size, growth "
            "over time, and patient risk factors (smoking history, age) "
            "influence the likelihood of malignancy. Management ranges "
            "from no further workup for small, low-risk nodules to "
            "follow-up imaging at intervals, or biopsy for larger or "
            "growing nodules with concerning features."
        ),
    },
    {
        "doc_id": "pleural-effusion-overview",
        "source": "synthetic",
        "text": (
            "Pleural effusion is fluid accumulation in the pleural space, "
            "seen on imaging as blunting of the costophrenic angle or a "
            "layering opacity. Causes include heart failure (transudative, "
            "often bilateral), infection or malignancy (exudative, often "
            "unilateral), and pulmonary embolism. Symptoms can include "
            "shortness of breath and pleuritic chest pain, though small "
            "effusions may be asymptomatic. Diagnostic thoracentesis helps "
            "distinguish transudative from exudative causes."
        ),
    },
    {
        "doc_id": "pneumonia-consolidation-overview",
        "source": "synthetic",
        "text": (
            "Pneumonia typically presents with fever, cough, and shortness "
            "of breath, with consolidation (an area of lung tissue filled "
            "with fluid or inflammatory material rather than air) visible "
            "on chest imaging. Community-acquired pneumonia is usually "
            "treated empirically with antibiotics based on clinical "
            "presentation and risk factors. Consolidation can also result "
            "from other causes such as pulmonary edema or hemorrhage, so "
            "the clinical context matters alongside the imaging finding."
        ),
    },
    {
        "doc_id": "pulmonary-embolism-overview",
        "source": "synthetic",
        "text": (
            "Pulmonary embolism (PE) is a blockage of a pulmonary artery, "
            "usually by a blood clot that has traveled from the deep "
            "veins of the legs. It classically presents with sudden-onset "
            "shortness of breath, pleuritic chest pain, and sometimes "
            "hemoptysis, though presentations vary widely. Risk factors "
            "include immobility, recent surgery, malignancy, and known "
            "clotting disorders. PE is a time-sensitive diagnosis: "
            "untreated large PE can cause right heart strain and "
            "hemodynamic collapse, so clinical suspicion should prompt "
            "urgent imaging (CT pulmonary angiography) and anticoagulation "
            "consideration."
        ),
    },
]


def get_qdrant_client() -> QdrantClient:
    """Return a Qdrant client.

    - If QDRANT_URL is set, connects to that server — a local Docker
      Qdrant instance (e.g. "http://localhost:6333") or Qdrant Cloud
      (with QDRANT_API_KEY also set).
    - Otherwise, falls back to a local, on-disk embedded Qdrant store at
      data/qdrant_local, so the RAG pipeline works with zero external
      services for dev/demo.
    """
    url = os.environ.get("QDRANT_URL")
    if url:
        api_key = os.environ.get("QDRANT_API_KEY") or None
        return QdrantClient(url=url, api_key=api_key)
    return QdrantClient(path=LOCAL_QDRANT_PATH)


def _chunk_text(text: str, max_tokens: int = CHUNK_MAX_TOKENS) -> list[str]:
    """Split text into ~max_tokens-word passages. "Tokens" are
    approximated as whitespace-split words — adequate for this
    prototype's short synthetic corpus, not a real tokenizer."""
    words = text.split()
    if len(words) <= max_tokens:
        return [text.strip()]
    return [" ".join(words[i : i + max_tokens]) for i in range(0, len(words), max_tokens)]


def _build_points() -> list[PointStruct]:
    points = []
    for doc in CORPUS:
        chunks = _chunk_text(doc["text"])
        for page, chunk in enumerate(chunks, start=1):
            payload = {
                "source": doc["source"],
                "doc_id": doc["doc_id"],
                "page": page,
                "chunk_length": len(chunk.split()),
                "text": chunk,
            }
            points.append(
                PointStruct(id=str(uuid.uuid4()), vector=embed_text(chunk), payload=payload)
            )
    return points


def ingest() -> int:
    """(Re)create the medorchestrate_kb collection and upsert CORPUS.
    Returns the number of chunks upserted."""
    client = get_qdrant_client()
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
    )
    points = _build_points()
    client.upsert(collection_name=COLLECTION_NAME, points=points)
    return len(points)


if __name__ == "__main__":
    chunk_count = ingest()
    print(f"Ingested {chunk_count} chunks from {len(CORPUS)} documents into {COLLECTION_NAME!r}.")
