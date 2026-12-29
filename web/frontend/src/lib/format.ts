export const pct = (x: number) => (x * 100).toFixed(1) + "%";
export const pretty = (s: string) => s.replace(/_/g, " ").replace(/-/g, " ");
export const fmtParams = (n: number) => (n >= 1e6 ? (n / 1e6).toFixed(1) + "M" : String(n));

export function shuffle<T>(arr: T[]): T[] {
  const a = [...arr];
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}
