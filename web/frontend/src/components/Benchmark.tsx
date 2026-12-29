import type { Meta } from "@/lib/types";
import { pct, fmtParams } from "@/lib/format";

export default function Benchmark({
  meta,
  modelLabel,
}: {
  meta: Meta;
  modelLabel: (id: string) => string;
}) {
  return (
    <section>
      <h2 className="text-xl font-bold mb-1 text-slate-900">Model performance</h2>
      <p className="text-slate-500 mb-4 text-sm">
        Held-out test set, averaged over 3 random seeds (45 images per class).
      </p>
      <div className="overflow-x-auto bg-white ring-1 ring-slate-200 rounded-xl shadow-sm">
        <table className="w-full text-sm">
          <thead className="text-slate-500 border-b border-slate-200">
            <tr className="text-left">
              <th className="p-4 font-medium">Model</th>
              <th className="p-4 font-medium">Accuracy</th>
              <th className="p-4 font-medium">Macro-F1</th>
              <th className="p-4 font-medium">Latency</th>
              <th className="p-4 font-medium">Parameters</th>
            </tr>
          </thead>
          <tbody>
            {meta.results.models.map((m) => (
              <tr key={m.model} className="border-b border-slate-100 last:border-0">
                <td className="p-4 font-medium text-slate-900">{modelLabel(m.model)}</td>
                <td className="p-4 tabular-nums text-slate-700">{pct(m.accuracy_mean)}</td>
                <td className="p-4 tabular-nums text-slate-700">{pct(m.macro_f1_mean)}</td>
                <td className="p-4 tabular-nums text-slate-700">{m.latency_ms.toFixed(2)} ms</td>
                <td className="p-4 tabular-nums text-slate-700">{fmtParams(m.params)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
