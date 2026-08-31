// Client-side-animated stage indicator for the Processing screen.
// Phase 9's /diagnose is synchronous (one blocking request), so there
// is no real server-sent progress to render -- these stages advance on
// a timer purely as a visual "something is happening" cue, not a
// literal reflection of which backend stage is executing at that
// instant.
const STAGES = [
  "Clinical processing",
  "Medical imaging",
  "Biomedical RAG",
  "Current evidence",
  "Clinical fusion",
];

export default function StageChecklist({ activeIndex, optimizerActive, optimizerIterations }) {
  return (
    <ul className="space-y-3">
      {STAGES.map((stage, i) => {
        const done = i < activeIndex || (optimizerActive && i <= activeIndex);
        const active = i === activeIndex && !optimizerActive;
        return (
          <li key={stage} className="flex items-center gap-3">
            <span
              className={`flex h-6 w-6 flex-none items-center justify-center rounded-full text-xs font-medium ${
                done
                  ? "bg-emerald-500 text-white"
                  : active
                    ? "bg-blue-500 text-white animate-pulse"
                    : "bg-slate-200 text-slate-400"
              }`}
            >
              {done ? "✓" : i + 1}
            </span>
            <span className={done || active ? "text-slate-800" : "text-slate-400"}>{stage}</span>
          </li>
        );
      })}

      {optimizerActive && (
        <li className="mt-2 flex items-center gap-3 border-t border-slate-200 pt-3">
          <span className="flex h-6 w-6 flex-none animate-pulse items-center justify-center rounded-full bg-amber-500 text-xs font-medium text-white">
            !
          </span>
          <span className="text-slate-800">
            Adaptive optimizer running... Iteration {optimizerIterations}/3
          </span>
        </li>
      )}
    </ul>
  );
}
