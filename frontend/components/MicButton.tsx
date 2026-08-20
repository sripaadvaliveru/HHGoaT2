'use client';

import { useState, useRef, useCallback } from 'react';

interface MicButtonProps {
  onCapture: (audioBase64: string) => void;
  disabled?: boolean;
}

export default function MicButton({ onCapture, disabled }: MicButtonProps) {
  const [recording, setRecording] = useState(false);
  const mediaRecorder = useRef<MediaRecorder | null>(null);
  const chunks = useRef<Blob[]>([]);

  const startRecording = useCallback(async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = new MediaRecorder(stream, { mimeType: 'audio/webm' });
      chunks.current = [];

      recorder.ondataavailable = (e) => {
        if (e.data.size > 0) chunks.current.push(e.data);
      };

      recorder.onstop = () => {
        const blob = new Blob(chunks.current, { type: 'audio/webm' });
        const reader = new FileReader();
        reader.onloadend = () => {
          const base64 = (reader.result as string).split(',')[1];
          onCapture(base64);
        };
        reader.readAsDataURL(blob);
        stream.getTracks().forEach((t) => t.stop());
      };

      mediaRecorder.current = recorder;
      recorder.start();
      setRecording(true);
    } catch (err) {
      console.error('Mic access denied:', err);
    }
  }, [onCapture]);

  const stopRecording = useCallback(() => {
    mediaRecorder.current?.stop();
    setRecording(false);
  }, []);

  return (
    <button
      onClick={recording ? stopRecording : startRecording}
      disabled={disabled}
      className={`
        w-16 h-16 rounded-full flex items-center justify-center text-2xl
        transition-all duration-200
        ${recording
          ? 'bg-red-600 hover:bg-red-500 animate-pulse'
          : 'bg-gray-700 hover:bg-gray-600'
        }
        ${disabled ? 'opacity-50 cursor-not-allowed' : 'cursor-pointer'}
      `}
      title={recording ? 'Stop recording' : 'Start recording'}
    >
      {recording ? '⏹' : '🎤'}
    </button>
  );
}
