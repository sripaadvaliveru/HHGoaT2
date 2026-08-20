'use client';

interface AnswerProps {
  answer: string | null;
  grounded: boolean;
}

export default function Answer({ answer, grounded }: AnswerProps) {
  if (!answer) return null;

  const isConfidentAnswer = grounded && !answer.includes("don't have grounded");

  return (
    <div
      className={`rounded p-4 ${
        isConfidentAnswer
          ? 'bg-green-900/20 border border-green-700'
          : 'bg-orange-900/20 border border-orange-700'
      }`}
    >
      <div className="flex items-center gap-2 mb-2">
        <h3 className="text-sm font-medium">Answer</h3>
        {!isConfidentAnswer && (
          <span className="text-xs px-2 py-0.5 rounded bg-orange-800/50 text-orange-300">
            Low confidence
          </span>
        )}
      </div>
      <p className="text-sm leading-relaxed">{answer}</p>
    </div>
  );
}
