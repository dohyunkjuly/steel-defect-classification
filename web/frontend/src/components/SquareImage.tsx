export default function SquareImage({ src, alt, accent = false }: { src?: string; alt: string; accent?: boolean }) {
  return (
    <div className={`rounded-lg overflow-hidden ring-1 bg-slate-100 aspect-square ${accent ? "ring-blue-300" : "ring-slate-200"}`}>
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img src={src} alt={alt} className="w-full h-full object-cover" />
    </div>
  );
}
