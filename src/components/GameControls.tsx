import React from 'react';
import type { ModelEntry, Player } from '../types/hex';
import { PLAYER_GREEN } from '../types/hex';

function formatClock(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  const mins = Math.floor(s / 60);
  const secs = s % 60;
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

export const HexBadge: React.FC<{ side: Player; size?: number }> = ({ side, size = 18 }) => {
  const color = side === PLAYER_GREEN ? '#8be04e' : '#b84a6b';
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" aria-hidden="true">
      <polygon
        points="12,2 20.66,7 20.66,17 12,22 3.34,17 3.34,7"
        fill={color}
        stroke="#141414"
        strokeWidth="1.5"
      />
    </svg>
  );
};

interface TopHudProps {
  botSide: Player;
  selectedModel: ModelEntry | null;
  botTimeSec: number;
  isBotTurn: boolean;
  isThinking: boolean;
  isGameOver: boolean;
  fallbackNotice: string | null;
}

export const TopHud: React.FC<TopHudProps> = ({
  botSide,
  selectedModel,
  botTimeSec,
  isBotTurn,
  isThinking,
  isGameOver,
  fallbackNotice,
}) => {
  const active = isBotTurn && !isGameOver;
  return (
    <div className="flex w-full max-w-2xl items-center justify-between rounded-xl border border-[#2a2a2a] bg-[#1e1e1e] px-4 py-2.5 shadow-lg">
      <div className="flex items-center gap-3">
        {/* Bot Avatar */}
        <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-[#2e2e2e] bg-[#141414] text-sm font-semibold text-neutral-300">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
            <rect x="4" y="6" width="16" height="12" rx="3" />
            <circle cx="9.5" cy="12" r="1.2" fill="currentColor" />
            <circle cx="14.5" cy="12" r="1.2" fill="currentColor" />
            <path d="M12 2v4M8 21h8" strokeLinecap="round" />
          </svg>
        </div>

        <div className="flex flex-col">
          <div className="flex items-center gap-2">
            <span className="text-sm font-semibold text-neutral-100">HexBot</span>
            {selectedModel && (
              <span className="rounded-md border border-[#2e2e2e] bg-[#141414] px-2 py-0.5 text-[11px] font-medium text-neutral-400">
                {selectedModel.name}
              </span>
            )}
            {isThinking && (
              <span className="flex items-center gap-1 text-[11px] text-[#8be04e]">
                <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-[#8be04e]" />
                thinking
              </span>
            )}
          </div>
          {fallbackNotice && (
            <span className="text-[11px] text-amber-400/90">{fallbackNotice}</span>
          )}
        </div>
      </div>

      <div className="flex items-center gap-3">
        <div className="flex items-center gap-1.5 rounded-md border border-[#2e2e2e] bg-[#141414] px-2 py-1 text-xs text-neutral-300">
          <HexBadge side={botSide} size={14} />
          <span>{botSide === PLAYER_GREEN ? 'Green' : 'Red'}</span>
        </div>
        <div
          className={`min-w-[64px] rounded-lg border px-2.5 py-1 text-center font-mono text-sm font-semibold tabular-nums transition-colors ${
            active
              ? 'border-[#8be04e]/50 bg-[#141414] text-neutral-100'
              : 'border-[#2a2a2a] bg-[#141414] text-neutral-400'
          }`}
        >
          {formatClock(botTimeSec)}
        </div>
      </div>
    </div>
  );
};

interface BottomHudProps {
  playerSide: Player;
  playerTimeSec: number;
  isPlayerTurn: boolean;
  isGameOver: boolean;
  canUndo: boolean;
  canRedo: boolean;
  zoom: number;
  onUndo: () => void;
  onRedo: () => void;
  onZoomChange: (z: number) => void;
  onOpenSetup: () => void;
}

export const BottomHud: React.FC<BottomHudProps> = ({
  playerSide,
  playerTimeSec,
  isPlayerTurn,
  isGameOver,
  canUndo,
  canRedo,
  zoom,
  onUndo,
  onRedo,
  onZoomChange,
  onOpenSetup,
}) => {
  const active = isPlayerTurn && !isGameOver;
  return (
    <div className="flex w-full max-w-2xl flex-col gap-2.5">
      {/* Player Row */}
      <div className="flex items-center justify-between rounded-xl border border-[#2a2a2a] bg-[#1e1e1e] px-4 py-2.5 shadow-lg">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-[#2e2e2e] bg-[#141414] text-sm font-semibold text-neutral-200">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
              <circle cx="12" cy="8" r="4" />
              <path d="M5 20c0-3.5 3.1-6 7-6s7 2.5 7 6" strokeLinecap="round" />
            </svg>
          </div>
          <span className="text-sm font-semibold text-neutral-100">You</span>
        </div>

        <div className="flex items-center gap-3">
          <div className="flex items-center gap-1.5 rounded-md border border-[#2e2e2e] bg-[#141414] px-2 py-1 text-xs text-neutral-300">
            <HexBadge side={playerSide} size={14} />
            <span>{playerSide === PLAYER_GREEN ? 'Green' : 'Red'}</span>
          </div>
          <div
            className={`min-w-[64px] rounded-lg border px-2.5 py-1 text-center font-mono text-sm font-semibold tabular-nums transition-colors ${
              active
                ? 'border-[#8be04e]/50 bg-[#141414] text-neutral-100'
                : 'border-[#2a2a2a] bg-[#141414] text-neutral-400'
            }`}
          >
            {formatClock(playerTimeSec)}
          </div>
        </div>
      </div>

      {/* Control Bar: Undo/Redo, Zoom Slider, New Game */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#2a2a2a] bg-[#1e1e1e] px-4 py-2">
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={onUndo}
            disabled={!canUndo}
            title="Undo move"
            aria-label="Undo move"
            className="flex h-8 w-9 items-center justify-center rounded-lg border border-[#2e2e2e] bg-[#141414] text-sm font-medium text-neutral-200 transition hover:border-neutral-500 disabled:cursor-not-allowed disabled:opacity-35"
          >
            ←
          </button>
          <button
            type="button"
            onClick={onRedo}
            disabled={!canRedo}
            title="Redo move"
            aria-label="Redo move"
            className="flex h-8 w-9 items-center justify-center rounded-lg border border-[#2e2e2e] bg-[#141414] text-sm font-medium text-neutral-200 transition hover:border-neutral-500 disabled:cursor-not-allowed disabled:opacity-35"
          >
            →
          </button>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => onZoomChange(Math.max(0.6, +(zoom - 0.1).toFixed(2)))}
            aria-label="Zoom out"
            className="flex h-7 w-7 items-center justify-center rounded-md border border-[#2e2e2e] bg-[#141414] text-xs font-bold text-neutral-300 hover:border-neutral-500"
          >
            −
          </button>
          <input
            type="range"
            min={0.6}
            max={1.4}
            step={0.05}
            value={zoom}
            onChange={(e) => onZoomChange(parseFloat(e.target.value))}
            aria-label="Board zoom"
            className="hex-slider w-24 sm:w-32"
          />
          <button
            type="button"
            onClick={() => onZoomChange(Math.min(1.4, +(zoom + 0.1).toFixed(2)))}
            aria-label="Zoom in"
            className="flex h-7 w-7 items-center justify-center rounded-md border border-[#2e2e2e] bg-[#141414] text-xs font-bold text-neutral-300 hover:border-neutral-500"
          >
            +
          </button>
        </div>

        <button
          type="button"
          onClick={onOpenSetup}
          className="rounded-lg border border-[#2e2e2e] bg-[#141414] px-3 py-1.5 text-xs font-medium text-neutral-200 transition hover:border-[#8be04e]/60 hover:text-[#8be04e]"
        >
          New Game
        </button>
      </div>
    </div>
  );
};
