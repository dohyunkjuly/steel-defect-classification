"use client";

import Link from "next/link";
import { Suspense, useCallback, useState } from "react";
import { useSearchParams } from "next/navigation";
import ErrorBanner from "@/components/ErrorBanner";
import Reveal from "@/components/Reveal";
import ScorePill from "@/components/ScorePill";
import SquareImage from "@/components/SquareImage";
import { predictPreset } from "@/lib/api";
import { DEFAULT_MODEL, ROUNDS } from "@/lib/config";
import { pretty, shuffle } from "@/lib/format";
import type { Prediction, PresetImage } from "@/lib/types";
import { useGameData } from "@/lib/useGameData";

export default function PlayPage() {
  return (
    <Suspense fallback={<div className="text-center text-slate-500 py-20">Loading…</div>}>
      <Game />
    </Suspense>
  );
}

function Game() {
  const model = useSearchParams().get("model") || DEFAULT_MODEL;

  const [rounds, setRounds] = useState<PresetImage[]>([]);
  const [idx, setIdx] = useState(0);
  const [guess, setGuess] = useState<string | null>(null);
  const [result, setResult] = useState<Prediction | null>(null);
  const [loading, setLoading] = useState(false);
  const [you, setYou] = useState(0);
  const [bot, setBot] = useState(0);
  const [done, setDone] = useState(false);
  const [predictError, setPredictError] = useState<string | null>(null);

  const startGame = useCallback((pool: PresetImage[]) => {
    setRounds(shuffle(pool).slice(0, ROUNDS));
    setIdx(0);
    setYou(0);
    setBot(0);
    setGuess(null);
    setResult(null);
    setDone(false);
    setPredictError(null);
  }, []);

  const { meta, presets, metaError, presetsFailed, modelLabel } = useGameData(startGame);
  const error = predictError ?? (presetsFailed ? "Could not load preset images." : metaError);
  const current = rounds[idx];

  async function makeGuess(cls: string) {
    if (guess || !current) return;
    setGuess(cls);
    setLoading(true);
    try {
      const r = await predictPreset(current.file, model);
      setResult(r);
      setPredictError(null);
      if (cls === current.label) setYou((s) => s + 1);
      if (r.prediction === current.label) setBot((s) => s + 1);
    } catch (e) {
      setPredictError("Prediction failed: " + (e as Error).message);
      setGuess(null);
    } finally {
      setLoading(false);
    }
  }

  function next() {
    if (idx + 1 >= rounds.length) {
      setDone(true);
    } else {
      setIdx((i) => i + 1);
      setGuess(null);
      setResult(null);
    }
  }

  return (
    <div className="max-w-3xl mx-auto px-5 py-8">
      <div className="flex items-center justify-between mb-6">
        <Link href="/" className="text-sm text-slate-500 hover:text-blue-600 transition">
          ← Home
        </Link>
        {meta && !done && (
          <div className="text-sm">
            <span className="text-blue-700 font-semibold">You {you}</span>
            <span className="text-slate-300 mx-2">·</span>
            <span className="text-slate-700 font-semibold">{modelLabel(model)} {bot}</span>
            <span className="text-slate-300 mx-3">|</span>
            <span className="text-xs text-slate-500">Trial {Math.min(idx + 1, rounds.length)} / {rounds.length}</span>
          </div>
        )}
      </div>

      <ErrorBanner message={error} />

      {done && meta && (
        <section className="bg-white ring-1 ring-slate-200 rounded-xl p-8 text-center shadow-sm">
          <p className="text-slate-500 text-sm mb-2">Final accuracy over {rounds.length} trials</p>
          <div className="flex items-center justify-center gap-8 my-4">
            <ScorePill label="You" value={you} highlight={you >= bot} />
            <span className="text-slate-300 text-2xl">vs</span>
            <ScorePill label={modelLabel(model)} value={bot} highlight={bot >= you} />
          </div>
          <p className="text-lg font-semibold mt-3 text-slate-900">
            {you > bot ? "🏆 You outperformed the model." : you === bot ? "🤝 Tie." : "🤖 The model wins this round."}
          </p>
          <div className="flex gap-3 justify-center mt-6">
            <button
              onClick={() => startGame(presets)}
              className="bg-blue-600 hover:bg-blue-500 text-white font-semibold px-6 py-3 rounded-lg transition"
            >
              Run again
            </button>
            <Link
              href="/"
              className="bg-white ring-1 ring-slate-300 hover:ring-slate-400 text-slate-700 font-semibold px-6 py-3 rounded-lg transition"
            >
              ← Home
            </Link>
          </div>
        </section>
      )}

      {!done && current && meta && (
        <section className="bg-white ring-1 ring-slate-200 rounded-xl p-6 shadow-sm">
          {!result ? (
            <div className="mx-auto mb-5 max-w-sm">
              <SquareImage src={`/presets/${current.file}`} alt="steel surface" />
            </div>
          ) : (
            <div className="grid grid-cols-2 gap-4 mb-5">
              <figure>
                <SquareImage src={`/presets/${current.file}`} alt="original" />
                <figcaption className="text-center text-xs text-slate-500 mt-2">Input image</figcaption>
              </figure>
              <figure>
                <SquareImage src={result.gradcam} alt="grad-cam" accent />
                <figcaption className="text-center text-xs text-slate-500 mt-2">
                  Grad-CAM saliency — {modelLabel(model)}
                </figcaption>
              </figure>
            </div>
          )}

          {!result ? (
            <>
              <h2 className="font-semibold mb-1 text-center text-slate-900">Classify this defect</h2>
              <p className="text-slate-500 text-sm mb-4 text-center">Select the class you think it belongs to.</p>
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
                {meta.classes.map((c) => (
                  <button
                    key={c}
                    disabled={loading}
                    onClick={() => makeGuess(c)}
                    className="capitalize text-sm py-3 rounded-lg bg-slate-50 ring-1 ring-slate-200 hover:ring-blue-400 hover:bg-blue-50 disabled:opacity-50 transition text-slate-800"
                  >
                    {pretty(c)}
                  </button>
                ))}
              </div>
              {loading && <p className="text-slate-500 text-sm mt-4 text-center">Running inference…</p>}
            </>
          ) : (
            <Reveal
              result={result}
              truth={current.label}
              guess={guess!}
              botLabel={modelLabel(model)}
              last={idx + 1 >= rounds.length}
              onNext={next}
            />
          )}
        </section>
      )}
    </div>
  );
}
