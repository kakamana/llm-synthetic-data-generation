import "./globals.css";
import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "Synthetic Training Data Studio",
  description: "Teacher-student data augmentation with programmatic validators",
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
