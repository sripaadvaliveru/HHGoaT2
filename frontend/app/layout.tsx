import type { Metadata } from 'next';
import './globals.css';

export const metadata: Metadata = {
  title: 'Voice RAG - Hindi',
  description: 'Voice-enabled Retrieval-Augmented Generation for Hindi',
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="hi">
      <body className="bg-gray-950 text-gray-100 min-h-screen">
        {children}
      </body>
    </html>
  );
}
