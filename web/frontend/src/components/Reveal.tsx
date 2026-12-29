import type { Prediction } from "@/lib/types";
import { pct, pretty } from "@/lib/format";

function Verdict({ who, answer, right }: { who: string; answer: string; right: boolean }) {
  return (
    <div className={`rounded-lg p-3 ring-1 ${right ? "bg-emerald-50 ring-emerald-300" : "bg-red-50 ring-red-300"}`}>
      <div className="text-xs text-slate-500">{who}</div>
      <div className="capitalize font-semibold text-slate-900">{pretty(answer)} {right ? "✓" : "✗"}</div>
    </div>
  );
}

export default function Reveal({
  result, truth, guess, botLabel, last, onNext,
}: {
  result: Prediction; truth: string; guess: string; botLabel: string; last: boolean; onNext: () => void;
}) {
  return (
    <div>
      <div className="mb-4 text-center">
        <span className="text-xs text-slate-500">Ground truth</span>
        <div className="text-xl font-bold capitalize text-emerald-600">{pretty(truth)}</div>
      </div>
      <div className="grid grid-cols-2 gap-3 mb-5 text-sm">
        <Verdict who="You" answer={guess} right={guess === truth} />
        <Verdict who={botLabel} answer={result.prediction} right={result.prediction === truth} />
      </div>

      <div className="space-y-2 mb-5">
        {result.probabilities.map((p) => (
          <div key={p.class}>
            <div className="flex justify-between text-xs mb-1">
              <span className={`capitalize ${p.class === truth ? "text-emerald-600 font-semibold" : "text-slate-600"}`}>
                {pretty(p.class)}
              </span>
              <span className="text-slate-500 tabular-nums">{pct(p.prob)}</span>
            </div>
            <div className="h-2 bg-slate-200 rounded-full overflow-hidden">
              <div
                className={`bar h-full rounded-full ${p.class === truth ? "bg-emerald-500" : "bg-slate-400"}`}
                style={{ width: `${p.prob * 100}%` }}
              />
            </div>
          </div>
        ))}
      </div>

      <button
        onClick={onNext}
        className="w-full bg-blue-600 hover:bg-blue-500 text-white font-semibold py-3 rounded-lg transition"
      >
        {last ? "View final score →" : "Next trial →"}
      </button>
    </div>
  );
}
