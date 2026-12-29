"use client";

import Link from "next/link";
import { useState } from "react";
import Benchmark from "@/components/Benchmark";
import ClassGrid from "@/components/ClassGrid";
import ErrorBanner from "@/components/ErrorBanner";
import ModelPicker from "@/components/ModelPicker";
import { DEFAULT_MODEL, ROUNDS } from "@/lib/config";
import { useGameData } from "@/lib/useGameData";

export default function Home() {
  const { meta, presets, metaError, modelLabel } = useGameData();
  const [model, setModel] = useState(DEFAULT_MODEL);

  return (
    <div className="max-w-5xl mx-auto px-5 py-10">
      <header className="mb-8">
        <div className="inline-flex items-center gap-2 text-xs font-medium px-3 py-1 rounded-full bg-blue-50 text-blue-700 ring-1 ring-blue-200 mb-4">
          <span className="w-1.5 h-1.5 rounded-full bg-blue-500" />
          Human vs. model benchmark · Grad-CAM explainability
        </div>
        <h1 className="text-3xl sm:text-4xl font-bold tracking-tight text-slate-900">
          Steel Defect Challenge
        </h1>
        <p className="text-slate-600 mt-3 max-w-2xl leading-relaxed">
          Can you classify steel surface defects as accurately as a trained convolutional network?
          Study the six defect classes below, then test yourself: guess each defect and compare your
          call against the model&apos;s, alongside a{" "}
          <span className="text-blue-700 font-medium">Grad-CAM</span> saliency map showing the
          regions that drove its decision.
        </p>
      </header>

      <ErrorBanner message={metaError} />

      {meta && (
        <div className="space-y-8">
          <ClassGrid meta={meta} presets={presets} />

          <section className="bg-white ring-1 ring-slate-200 rounded-xl p-6 shadow-sm">
            <h2 className="font-semibold text-lg mb-4 text-slate-900">Protocol</h2>
            <ol className="text-slate-700 text-sm space-y-2 list-decimal list-inside mb-6">
              <li>You are shown {ROUNDS} steel surface images, one at a time.</li>
              <li>Classify each defect before the model does.</li>
              <li>Each trial reveals the ground truth, the model&apos;s prediction, and its Grad-CAM map.</li>
              <li>Higher accuracy over {ROUNDS} trials wins — you or the model.</li>
            </ol>

            <h3 className="font-medium text-sm mb-3 text-slate-700">Benchmark against</h3>
            <ModelPicker models={meta.models} selected={model} onSelect={setModel} />

            <Link
              href={`/play?model=${model}`}
              className="block text-center w-full bg-blue-600 hover:bg-blue-500 text-white font-semibold py-3 rounded-lg transition"
            >
              Begin the challenge →
            </Link>
          </section>

          <Benchmark meta={meta} modelLabel={modelLabel} />
        </div>
      )}

      <footer className="text-center text-slate-400 text-xs mt-12">
        NEU-DET surface defect benchmark · 6 classes · Grad-CAM explainability
      </footer>
    </div>
  );
}
