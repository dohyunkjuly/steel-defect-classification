import { useEffect, useState } from "react";
import { getMeta, getPresets } from "@/lib/api";
import type { Meta, PresetImage } from "@/lib/types";

const BACKEND_DOWN = "Backend not reachable on /api/meta — is the inference server running on :8000?";

// loads the class/model info from the backend and the list of preset images
export function useGameData(onPresets?: (presets: PresetImage[]) => void) {
  const [meta, setMeta] = useState<Meta | null>(null);
  const [presets, setPresets] = useState<PresetImage[]>([]);
  const [metaError, setMetaError] = useState<string | null>(null);
  const [presetsFailed, setPresetsFailed] = useState(false);

  useEffect(() => {
    getMeta().then(setMeta).catch(() => setMetaError(BACKEND_DOWN));
    getPresets()
      .then((p) => {
        setPresets(p);
        onPresets?.(p);
      })
      .catch(() => setPresetsFailed(true));
  }, [onPresets]);

  const modelLabel = (id: string) => meta?.models.find((m) => m.id === id)?.label ?? id;

  return { meta, presets, metaError, presetsFailed, modelLabel };
}
