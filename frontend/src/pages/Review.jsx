import { useState } from "react";
import ReportSummary from "../components/ReportSummary.jsx";

const DECISIONS = [
  { value: "accept", label: "Accept" },
  { value: "override", label: "Override" },
  { value: "annotate", label: "Annotate" },
];

export default function Review({ report, onSubmitReview, onBack }) {
  const [decision, setDecision] = useState("accept");
  const [overrideDiagnosis, setOverrideDiagnosis] = useState("");
  const [note, setNote] = useState("");
  const [reviewer, setReviewer] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const existingDiagnosisNames = report.diagnoses.map((d) => d.name).filter(Boolean);

  async function handleSubmit(event) {
    event.preventDefault();

    if (!reviewer.trim()) {
      setError("Reviewer name is required.");
      return;
    }
    if (decision === "override" && !overrideDiagnosis.trim()) {
      setError("Enter or select the diagnosis you're overriding to.");
      return;
    }

    // The reviews table only has {case_id, decision, annotation,
    // reviewer, timestamp} -- no separate "overridden diagnosis"
    // column -- so an override's chosen diagnosis is folded into the
    // annotation text rather than adding a field the schema doesn't have.
    let annotation = note.trim() || null;
    if (decision === "override") {
      annotation = `Override diagnosis: ${overrideDiagnosis.trim()}${note.trim() ? ` — ${note.trim()}` : ""}`;
    }

    setError(null);
    setSubmitting(true);
    try {
      const response = await onSubmitReview({ decision, annotation, reviewer: reviewer.trim() });
      setResult(response);
    } catch (err) {
      setError(err.message || "Could not submit review.");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="mx-auto max-w-3xl px-6 py-10">
      <header className="mb-6 flex items-start justify-between">
        <div>
          <h1 className="text-2xl font-semibold text-slate-900">Case Review</h1>
          <p className="mt-1 text-sm text-slate-500">Case {report.case_id}</p>
        </div>
        <button
          onClick={onBack}
          className="rounded-md border border-slate-300 px-3 py-1.5 text-sm font-medium text-slate-700 hover:bg-slate-50"
        >
          Back to report
        </button>
      </header>

      <ReportSummary report={report} />

      <section className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm">
        <h2 className="mb-4 text-sm font-semibold uppercase tracking-wide text-slate-500">
          Reviewer decision
        </h2>

        {result ? (
          <div className="rounded-md border border-emerald-200 bg-emerald-50 px-4 py-3 text-sm text-emerald-800">
            Review recorded: <span className="font-medium">{result.decision}</span> by{" "}
            {result.reviewer}
            {result.annotation ? ` — ${result.annotation}` : ""}.
          </div>
        ) : (
          <form onSubmit={handleSubmit} className="space-y-4">
            <div>
              <span className="block text-sm font-medium text-slate-700">Decision</span>
              <div className="mt-2 flex gap-2">
                {DECISIONS.map((option) => (
                  <button
                    key={option.value}
                    type="button"
                    onClick={() => setDecision(option.value)}
                    className={`rounded-md border px-4 py-2 text-sm font-medium ${
                      decision === option.value
                        ? "border-blue-600 bg-blue-50 text-blue-700"
                        : "border-slate-300 text-slate-700 hover:bg-slate-50"
                    }`}
                  >
                    {option.label}
                  </button>
                ))}
              </div>
            </div>

            {decision === "override" && (
              <div>
                <label className="block text-sm font-medium text-slate-700" htmlFor="override-diagnosis">
                  New top diagnosis
                </label>
                <input
                  id="override-diagnosis"
                  list="existing-diagnoses"
                  type="text"
                  value={overrideDiagnosis}
                  onChange={(event) => setOverrideDiagnosis(event.target.value)}
                  placeholder="Pick a listed diagnosis above, or type a different one"
                  className="mt-1 w-full rounded-md border border-slate-300 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none focus:ring-1 focus:ring-blue-500"
                />
                <datalist id="existing-diagnoses">
                  {existingDiagnosisNames.map((name) => (
                    <option key={name} value={name} />
                  ))}
                </datalist>
              </div>
            )}

            <div>
              <label className="block text-sm font-medium text-slate-700" htmlFor="note">
                {decision === "annotate" ? "Note" : "Note (optional)"}
              </label>
              <textarea
                id="note"
                rows={3}
                value={note}
                onChange={(event) => setNote(event.target.value)}
                className="mt-1 w-full rounded-md border border-slate-300 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none focus:ring-1 focus:ring-blue-500"
              />
            </div>

            <div>
              <label className="block text-sm font-medium text-slate-700" htmlFor="reviewer">
                Reviewer name
              </label>
              <input
                id="reviewer"
                type="text"
                value={reviewer}
                onChange={(event) => setReviewer(event.target.value)}
                className="mt-1 w-full rounded-md border border-slate-300 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none focus:ring-1 focus:ring-blue-500"
              />
            </div>

            {error && (
              <div className="rounded-md border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">
                {error}
              </div>
            )}

            <button
              type="submit"
              disabled={submitting}
              className="w-full rounded-md bg-blue-600 px-4 py-2.5 text-sm font-medium text-white hover:bg-blue-700 disabled:opacity-50"
            >
              {submitting ? "Submitting..." : "Submit review"}
            </button>
          </form>
        )}
      </section>
    </div>
  );
}
