export default function ScorePill({ label, value, highlight }: { label: string; value: number; highlight: boolean }) {
  return (
    <div className={`px-6 py-4 rounded-xl ring-1 ${highlight ? "bg-blue-50 ring-blue-400" : "bg-slate-50 ring-slate-200"}`}>
      <div className="text-4xl font-bold tabular-nums text-slate-900">{value}</div>
      <div className="text-xs text-slate-500 mt-1">{label}</div>
    </div>
  );
}
