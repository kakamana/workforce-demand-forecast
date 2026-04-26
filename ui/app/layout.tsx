import "./globals.css";
import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "Workforce Demand Forecast",
  description: "Sector-level openings forecast with confidence band",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
