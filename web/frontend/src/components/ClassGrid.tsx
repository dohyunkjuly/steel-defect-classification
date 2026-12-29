import type { Meta, PresetImage } from "@/lib/types";
import { pretty } from "@/lib/format";

export default function ClassGrid({ meta, presets }: { meta: Meta; presets: PresetImage[] }) {
  const thumbFor = (cls: string) => presets.find((p) => p.label === cls)?.file;

  return (
    <section className="bg-white ring-1 ring-slate-200 rounded-xl p-6 shadow-sm">
      <h2 className="font-semibold text-lg mb-1 text-slate-900">The six defect classes</h2>
      <p className="text-slate-500 text-sm mb-5">
        Surface defects on hot-rolled steel strip (NEU-DET benchmark).
      </p>
      <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-4">
        {meta.classes.map((c) => {
          const t = thumbFor(c);
          return (
            <div key={c} className="bg-slate-50 ring-1 ring-slate-200 rounded-lg overflow-hidden">
              {t && (
                // eslint-disable-next-line @next/next/no-img-element
                <img src={`/presets/${t}`} alt={c} className="w-full aspect-square object-cover" />
              )}
              <div className="p-3">
                <div className="font-semibold capitalize text-slate-900">{pretty(c)}</div>
                <div className="text-xs text-slate-500 mt-1 leading-snug">{meta.class_info[c]}</div>
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}
