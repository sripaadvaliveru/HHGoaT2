'use client';

import { useState, useCallback } from 'react';
import MicButton from '@/components/MicButton';
import Transcript from '@/components/Transcript';
import Passages from '@/components/Passages';
import Answer from '@/components/Answer';

interface PipelineResult {
  transcript: string | null;
  answer: string | null;
  passages: Array<{
    chunk_id: string;
    content: string;
    score: number;
    doc_id: string;
    metadata: Record<string, unknown>;
  }>;
  grounded: boolean;
  rejected: boolean;
  reject_reason: string | null;
  timings: Record<string, number>;
  latency_ms: number;
}

export default function Home() {
  const [result, setResult] = useState<PipelineResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [strategy, setStrategy] = useState('fixed_size');
  const [textInput, setTextInput] = useState('');
  const [retrievalOnly, setRetrievalOnly] = useState(false);

  const handleTextQuery = useCallback(async () => {
    if (!textInput.trim()) return;
    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const res = await fetch('/api/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: textInput, strategy, retrieval_only: retrievalOnly }),
      });
      const data: PipelineResult = await res.json();
      setResult(data);
    } catch (e) {
      setError('Failed to connect to backend. Is the API server running?');
    } finally {
      setLoading(false);
    }
  }, [textInput, strategy, retrievalOnly]);

  const handleVoiceQuery = useCallback(
    async (audioBase64: string) => {
      setLoading(true);
      setError(null);
      setResult(null);

      try {
        const res = await fetch('/api/voice', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ audio_base64: audioBase64, strategy, retrieval_only: retrievalOnly }),
        });
        const data: PipelineResult = await res.json();
        setResult(data);
      } catch (e) {
        setError('Failed to connect to backend. Is the API server running?');
      } finally {
        setLoading(false);
      }
    },
    [strategy, retrievalOnly]
  );

  return (
    <main className="max-w-3xl mx-auto px-4 py-10">
      <h1 className="text-3xl font-bold mb-2">Voice RAG</h1>
      <p className="text-gray-400 mb-8">
        Hindi Retrieval-Augmented Generation — ask by voice or text
      </p>

      {/* Strategy selector */}
      <div className="mb-6">
        <label className="block text-sm text-gray-400 mb-1">Chunking Strategy</label>
        <select
          value={strategy}
          onChange={(e) => setStrategy(e.target.value)}
          className="bg-gray-800 border border-gray-700 rounded px-3 py-2 text-sm"
        >
          <option value="fixed_size">Fixed-Size with Overlap</option>
          <option value="semantic">Semantic Chunking</option>
          <option value="metadata_aware">Metadata-Aware</option>
        </select>
      </div>

      {/* Retrieval-only toggle */}
      <div className="mb-6 flex items-center gap-3">
        <label className="relative inline-flex items-center cursor-pointer">
          <input
            type="checkbox"
            checked={retrievalOnly}
            onChange={(e) => setRetrievalOnly(e.target.checked)}
            className="sr-only peer"
          />
          <div className="w-9 h-5 bg-gray-600 peer-checked:bg-blue-600 rounded-full after:content-[''] after:absolute after:top-0.5 after:left-[2px] after:bg-white after:rounded-full after:h-4 after:w-4 after:transition-all peer-checked:after:translate-x-full"></div>
        </label>
        <span className="text-sm text-gray-400">Retrieval only (faster, no LLM)</span>
      </div>

      {/* Text input */}
      <div className="mb-6">
        <label className="block text-sm text-gray-400 mb-1">Type a query (Hindi or English)</label>
        <div className="flex gap-2">
          <input
            type="text"
            value={textInput}
            onChange={(e) => setTextInput(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && handleTextQuery()}
            placeholder="Try: what is cyrene"
            className="flex-1 bg-gray-800 border border-gray-700 rounded px-3 py-2 text-sm"
          />
          <button
            onClick={handleTextQuery}
            disabled={loading || !textInput.trim()}
            className="bg-blue-600 hover:bg-blue-500 disabled:bg-gray-700 px-4 py-2 rounded text-sm font-medium"
          >
            Ask
          </button>
        </div>
        <div className="mt-2 flex flex-wrap gap-2">
          {['what is cyrene', 'crevice define', 'what is a network folder', 'define heritage culture'].map((q) => (
            <button
              key={q}
              onClick={() => { setTextInput(q); }}
              className="text-xs bg-gray-800 hover:bg-gray-700 border border-gray-600 rounded px-2 py-1 text-gray-300"
            >
              {q}
            </button>
          ))}
        </div>
      </div>

      {/* Voice input */}
      <div className="mb-8">
        <p className="text-sm text-gray-400 mb-2">Or use your microphone:</p>
        <MicButton onCapture={handleVoiceQuery} disabled={loading} />
      </div>

      {/* Loading */}
      {loading && (
        <div className="text-center py-8 text-gray-400">
          <div className="animate-pulse">Processing...</div>
        </div>
      )}

      {/* Error */}
      {error && (
        <div className="bg-red-900/30 border border-red-700 rounded p-4 mb-6 text-red-300 text-sm">
          {error}
        </div>
      )}

      {/* Results */}
      {result && (
        <div className="space-y-6">
          {/* Timing */}
          <div className="bg-gray-800/50 rounded p-3 text-xs text-gray-400 flex gap-4 flex-wrap">
            <span>Total: {result.latency_ms}ms</span>
            {Object.entries(result.timings).map(([k, v]) => (
              <span key={k}>
                {k}: {typeof v === 'number' ? v.toFixed(1) : v}ms
              </span>
            ))}
          </div>

          {/* Transcript / Rejection */}
          <Transcript
            text={result.transcript}
            rejected={result.rejected}
            rejectReason={result.reject_reason}
          />

          {/* Passages */}
          <Passages passages={result.passages} />

          {/* Answer */}
          <Answer answer={result.answer} grounded={result.grounded} />
        </div>
      )}
    </main>
  );
}
