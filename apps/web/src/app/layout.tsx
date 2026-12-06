import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "ARAV — Autonomous Research & Analytical Vision",
  description:
    "Autonomous Data Science, Statistical Discovery, Causal Intelligence, and Scientific Verification Workstation",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-lab-bg text-slate-200 antialiased">{children}</body>
    </html>
  );
}
