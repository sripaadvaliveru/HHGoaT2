'use client';

interface TranscriptProps {
  text: string | null;
  rejected: boolean;
  rejectReason: string | null;
}

export default function Transcript({ text, rejected, rejectReason }: TranscriptProps) {
  if (!text) return null;

  return (
    <div className={`rounded p-4 ${rejected ? 'bg-yellow-900/30 border border-yellow-700' : 'bg-gray-800/50'}`}>
      <div className="text-xs text-gray-400 mb-1">Transcript</div>
      <div className="text-sm">{text}</div>
      {rejected && rejectReason && (
        <div className="mt-2 text-xs text-yellow-400">
          Rejected: {rejectReason}
        </div>
      )}
    </div>
  );
}
