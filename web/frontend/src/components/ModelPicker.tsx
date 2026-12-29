import type { ModelInfo } from "@/lib/types";

export default function ModelPicker({
  models,
  selected,
  onSelect,
}: {
  models: ModelInfo[];
  selected: string;
  onSelect: (id: string) => void;
}) {
  return (
    <div className="grid sm:grid-cols-3 gap-3 mb-6">
      {models.map((m) => (
        <button
          key={m.id}
          onClick={() => onSelect(m.id)}
          className={`text-left p-3 rounded-lg ring-1 transition ${
            m.id === selected
              ? "bg-blue-50 ring-blue-400"
              : "bg-slate-50 ring-slate-200 hover:ring-slate-300"
          }`}
        >
          <div className="font-semibold text-sm text-slate-900">{m.label}</div>
          <div className="text-[11px] text-slate-500 mt-1 leading-snug">{m.desc}</div>
        </button>
      ))}
    </div>
  );
}
