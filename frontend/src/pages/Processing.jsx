import { useEffect, useState } from "react";
import StageChecklist from "../components/StageChecklist.jsx";

const STAGE_INTERVAL_MS = 1100;
const STAGE_COUNT = 5;

export default function Processing({ error, onBack, report }) {
  const [activeIndex, setActiveIndex] = useState(0);

  useEffect(() => {
    if (error || report) return undefined;
    const intervalId = setInterval(() => {
      setActiveIndex((current) => Math.min(current + 1, STAGE_COUNT - 1));
    }, STAGE_INTERVAL_MS);
    return () => clearInterval(intervalId);
  }, [error, report]);

  const optimizerActive = Boolean(report && report.optimizer_iterations > 0);

  return (
    <div className="mx-auto flex min-h-screen max-w-md flex-col items-center justify-center px-6">
      <div className="w-full rounded-lg border border-slate-200 bg-white p-8 shadow-sm">
        {error ? (
          <div className="space-y-4">
            <div className="rounded-md border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">
              <p className="font-medium">Something went wrong</p>
              <p className="mt-1">{error}</p>
            </div>
            <button
              onClick={onBack}
              className="w-full rounded-md border border-slate-300 px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
            >
              Back to form
            </button>
          </div>
        ) : (
          <>
            <h2 className="mb-6 text-center text-lg font-medium text-slate-900">
              Analyzing case...
            </h2>
            <StageChecklist
              activeIndex={activeIndex}
              optimizerActive={optimizerActive}
              optimizerIterations={report ? report.optimizer_iterations : undefined}
            />
          </>
        )}
      </div>
    </div>
  );
}
