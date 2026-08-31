// Confidence shown as both a percentage and a color-coded bar.
// Color cue: green >= 65% (matches the backend's THRESHOLD), amber
// down to 40%, red below that -- a UI-only heuristic, not the same
// threshold logic as backend/services/confidence.py.
export default function ConfidenceBar({ value, label }) {
  const pct = Math.round(value * 100);
  const colorClass = value >= 0.65 ? "bg-emerald-500" : value >= 0.4 ? "bg-amber-500" : "bg-rose-500";

  return (
    <div className="w-full">
      <div className="mb-1 flex items-center justify-between text-sm text-slate-600">
        <span>{label || ""}</span>
        <span className="font-medium text-slate-800">{pct}%</span>
      </div>
      <div className="h-2 w-full overflow-hidden rounded-full bg-slate-200">
        <div
          className={`h-full ${colorClass} transition-all duration-500`}
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  );
}
