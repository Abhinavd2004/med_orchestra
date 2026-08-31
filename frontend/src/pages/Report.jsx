import ReportSummary from "../components/ReportSummary.jsx";

export default function Report({ report, onNewCase, onReviewCase }) {
  return (
    <div className="mx-auto max-w-3xl px-6 py-10">
      <header className="mb-6 flex items-start justify-between">
        <div>
          <h1 className="text-2xl font-semibold text-slate-900">Clinician Report</h1>
          <p className="mt-1 text-sm text-slate-500">Case {report.case_id}</p>
        </div>
        <button
          onClick={onNewCase}
          className="rounded-md border border-slate-300 px-3 py-1.5 text-sm font-medium text-slate-700 hover:bg-slate-50"
        >
          New case
        </button>
      </header>

      <ReportSummary report={report} />

      <section className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-sm font-semibold uppercase tracking-wide text-slate-500">
              Review
            </h2>
            <p className="mt-1 text-sm text-slate-600">
              {report.review_required
                ? "Confidence did not clear the threshold — a clinician should review this case."
                : "This case did not require review, but any case can still be sent for review."}
            </p>
          </div>
          <button
            onClick={onReviewCase}
            className={`rounded-md px-4 py-2 text-sm font-medium text-white ${
              report.review_required
                ? "bg-amber-500 hover:bg-amber-600"
                : "bg-slate-600 hover:bg-slate-700"
            }`}
          >
            Review Case
          </button>
        </div>
      </section>
    </div>
  );
}
