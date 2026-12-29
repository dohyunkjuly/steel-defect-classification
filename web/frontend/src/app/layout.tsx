import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Steel Defect Challenge",
  description: "Surface defect classification on the NEU-DET benchmark, with Grad-CAM explainability.",
};

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" className="scroll-smooth">
      <body className="min-h-screen text-slate-900 antialiased">{children}</body>
    </html>
  );
}
