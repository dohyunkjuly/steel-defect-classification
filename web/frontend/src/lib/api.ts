import type { Meta, Prediction, PresetImage } from "@/lib/types";

export async function getMeta(): Promise<Meta> {
  return (await fetch("/api/meta")).json();
}

export async function getPresets(): Promise<PresetImage[]> {
  return (await fetch("/presets/manifest.json")).json();
}

// sends one of the preset images to the backend
export async function predictPreset(file: string, model: string): Promise<Prediction> {
  const blob = await (await fetch(`/presets/${file}`)).blob();
  const body = new FormData();
  body.append("file", blob, file);
  body.append("model", model);
  const res = await fetch("/api/predict", { method: "POST", body });
  if (!res.ok) throw new Error((await res.json()).detail || "request failed");
  return res.json();
}
