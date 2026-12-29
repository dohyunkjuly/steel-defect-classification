export default function ErrorBanner({ message }: { message: string | null }) {
  if (!message) return null;
  return (
    <div className="mb-6 rounded-lg bg-red-50 ring-1 ring-red-200 text-red-700 px-4 py-3 text-sm">
      {message}
    </div>
  );
}
