import ConfidenceBar from "./ConfidenceBar.jsx";

function EvidenceItemView({ item }) {
  if (item.type === "live") {
    return (
      <li className="rounded-md border border-slate-200 bg-white p-3 text-sm">
        <p className="font-medium text-slate-800">{item.title}</p>
        <p className="mt-1 text-slate-600">{item.summary}</p>
        <p className="mt-2 text-xs text-slate-400">
          {item.source} · {item.evidence_level} evidence ·{" "}
          <a
            href={item.url}
            target="_blank"
            rel="noreferrer"
            className="text-blue-600 hover:underline"
          >
            source
          </a>
        </p>
      </li>
    );
  }
  return (
    <li className="rounded-md border border-slate-200 bg-white p-3 text-sm">
      <p className="text-slate-700">{item.text}</p>
      <p className="mt-2 text-xs text-slate-400">
        {item.source} · relevance {Math.round((item.score || 0) * 100)}%
      </p>
    </li>
  );
}

// Shared between the Report and Review screens -- both show the same
// underlying case data (diagnoses, confidence, evidence, conflicts);
// only the actions below it differ.
export default function ReportSummary({ report }) {
  const sortedDiagnoses = [...report.diagnoses].sort((a, b) => (a.rank || 0) - (b.rank || 0));

  return (
    <>
      <section className="mb-6 rounded-lg border border-slate-200 bg-white p-5 shadow-sm">
        <h2 className="mb-3 text-sm font-semibold uppercase tracking-wide text-slate-500">
          Patient summary
        </h2>
        <p className="text-slate-800">
          {report.patient.age ? `${report.patient.age}-year-old` : "Age unknown"}{" "}
          {report.patient.sex || "unspecified sex"}
        </p>
      </section>

      {report.imaging && (
        <section className="mb-6 rounded-lg border border-slate-200 bg-white p-5 shadow-sm">
          <h2 className="mb-3 text-sm font-semibold uppercase tracking-wide text-slate-500">
            Imaging findings
          </h2>
          <p className="font-medium text-slate-800">{report.imaging.modality}</p>
          <ul className="mt-2 list-inside list-disc text-sm text-slate-700">
            {report.imaging.findings.map((finding) => (
              <li key={finding}>{finding}</li>
            ))}
          </ul>
          <p className="mt-2 text-xs text-slate-400">
            Imaging model confidence: {Math.round(report.imaging.confidence * 100)}% — zero-shot
            classifier, decision support only, not a diagnosis.
          </p>
        </section>
      )}

      <section className="mb-6 rounded-lg border border-slate-200 bg-white p-5 shadow-sm">
        <h2 className="mb-4 text-sm font-semibold uppercase tracking-wide text-slate-500">
          Overall confidence
        </h2>
        <ConfidenceBar value={report.confidence} />
        {report.optimizer_iterations > 0 && (
          <p className="mt-2 text-xs text-slate-500">
            Adaptive optimizer ran {report.optimizer_iterations} iteration
            {report.optimizer_iterations === 1 ? "" : "s"} to refine this result.
          </p>
        )}
      </section>

      {report.conflicts.length > 0 && (
        <section className="mb-6 rounded-lg border border-amber-300 bg-amber-50 p-5">
          <h2 className="mb-2 flex items-center gap-2 text-sm font-semibold uppercase tracking-wide text-amber-800">
            <span aria-hidden="true">⚠</span> Conflicting evidence
          </h2>
          <ul className="list-inside list-disc space-y-1 text-sm text-amber-900">
            {report.conflicts.map((conflict, idx) => (
              <li key={idx}>{conflict}</li>
            ))}
          </ul>
        </section>
      )}

      <section className="mb-6 rounded-lg border border-slate-200 bg-white p-5 shadow-sm">
        <h2 className="mb-4 text-sm font-semibold uppercase tracking-wide text-slate-500">
          Differential diagnosis
        </h2>
        {sortedDiagnoses.length === 0 ? (
          <p className="text-sm text-slate-500">No diagnoses were produced for this case.</p>
        ) : (
          <ul className="space-y-4">
            {sortedDiagnoses.map((diagnosis) => (
              <li
                key={diagnosis.name}
                className="border-b border-slate-100 pb-4 last:border-0 last:pb-0"
              >
                <div className="mb-2">
                  <span className="font-medium text-slate-900">
                    {diagnosis.rank ? `${diagnosis.rank}. ` : ""}
                    {diagnosis.name}
                  </span>
                </div>
                <ConfidenceBar value={diagnosis.confidence || 0} />
                {diagnosis.supporting_evidence && diagnosis.supporting_evidence.length > 0 && (
                  <ul className="mt-2 list-inside list-disc space-y-1 text-xs text-slate-500">
                    {diagnosis.supporting_evidence.map((evidence, idx) => (
                      <li key={idx}>{evidence}</li>
                    ))}
                  </ul>
                )}
              </li>
            ))}
          </ul>
        )}
      </section>

      <section className="mb-6 rounded-lg border border-slate-200 bg-white p-5 shadow-sm">
        <h2 className="mb-4 text-sm font-semibold uppercase tracking-wide text-slate-500">
          Supporting evidence ({report.evidence.length})
        </h2>
        {report.evidence.length === 0 ? (
          <p className="text-sm text-slate-500">No evidence was retrieved for this case.</p>
        ) : (
          <ul className="space-y-2">
            {report.evidence.map((item, idx) => (
              <EvidenceItemView key={idx} item={item} />
            ))}
          </ul>
        )}
      </section>
    </>
  );
}
