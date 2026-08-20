'use client';

interface Passage {
  chunk_id: string;
  content: string;
  score: number;
  doc_id: string;
  metadata: Record<string, unknown>;
}

interface PassagesProps {
  passages: Passage[];
}

export default function Passages({ passages }: PassagesProps) {
  if (!passages.length) return null;

  return (
    <div>
      <h3 className="text-sm font-medium text-gray-400 mb-2">Retrieved Passages</h3>
      <div className="space-y-2">
        {passages.map((p, i) => (
          <div key={p.chunk_id} className="bg-gray-800/50 rounded p-3 text-xs">
            <div className="flex justify-between mb-1">
              <span className="text-gray-500">#{i + 1} — {p.doc_id}</span>
              <span className="text-green-400">score: {p.score.toFixed(3)}</span>
            </div>
            <p className="text-gray-300 leading-relaxed">{p.content}</p>
          </div>
        ))}
      </div>
    </div>
  );
}
