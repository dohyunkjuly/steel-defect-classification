export interface ModelInfo {
  id: string;
  label: string;
  desc: string;
}

export interface BenchModel {
  model: string;
  accuracy_mean: number;
  accuracy_std: number;
  macro_f1_mean: number;
  macro_f1_std: number;
  latency_ms: number;
  size_mb: number;
  params: number;
  train_time_sec: number;
  seeds: number;
}

export interface Meta {
  classes: string[];
  class_info: Record<string, string>;
  models: ModelInfo[];
  results: {
    classes: string[];
    models: BenchModel[];
    per_class_recall: Record<string, Record<string, number>>;
  };
}

export interface Prediction {
  model: string;
  prediction: string;
  confidence: number;
  probabilities: { class: string; prob: number }[];
  latency_ms: number;
  gradcam?: string;
}

export interface PresetImage {
  file: string;
  label: string;
}
