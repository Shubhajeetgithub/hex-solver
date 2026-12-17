import React, { useState } from 'react';
import type { GameConfig, ModelEntry, Player } from '../types/hex';
import { PLAYER_GREEN, PLAYER_RED } from '../types/hex';
import { HexBadge } from './GameControls';

interface SetupModalProps {
  isOpen: boolean;
  models: ModelEntry[];
  initialConfig: GameConfig;
  onStart: (config: GameConfig) => void;
  onClose?: () => void;
}

const BOARD_SIZES = [9, 10, 11];
const TIME_OPTIONS = [
  { label: '01:00', sec: 60 },
  { label: '02:00', sec: 120 },
  { label: '05:00', sec: 300 },
  { label: '10:00', sec: 600 },
];

export const SetupModal: React.FC<SetupModalProps> = ({
  isOpen,
  models,
  initialConfig,
  onStart,
  onClose,
}) => {
  const [playerSide, setPlayerSide] = useState<Player>(initialConfig.playerSide);
  const [boardSize, setBoardSize] = useState<number>(initialConfig.boardSize);
  const [modelId, setModelId] = useState<string>(initialConfig.modelId);
  const [timeControlSec, setTimeControlSec] = useState<number>(initialConfig.timeControlSec);

  if (!isOpen) return null;

  const availableModels = models.filter(
    (m) => !m.supportedSizes || m.supportedSizes.includes(boardSize)
  );
  const activeModelId = availableModels.some((m) => m.id === modelId)
    ? modelId
    : availableModels[0]?.id ?? initialConfig.modelId;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm">
      <div className="w-full max-w-md rounded-2xl border border-[#2e2e2e] bg-[#1e1e1e] p-6 shadow-2xl">
        <div className="mb-5 flex items-center justify-between">
          <div>
            <h2 className="text-lg font-semibold text-neutral-100">New Hex Match</h2>
            <p className="text-xs text-neutral-400">
              Connect your opposite borders before HexBot does.
            </p>
          </div>
          {onClose && (
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg p-1.5 text-neutral-400 hover:bg-[#141414] hover:text-neutral-200"
              aria-label="Close setup"
            >
              ✕
            </button>
          )}
        </div>

        <div className="space-y-4">
          {/* Side Selection */}
          <div>
            <label className="mb-1.5 block text-xs font-medium uppercase tracking-wider text-neutral-400">
              Your Side
            </label>
            <div className="grid grid-cols-2 gap-2.5">
              <button
                type="button"
                onClick={() => setPlayerSide(PLAYER_GREEN)}
                className={`flex items-center justify-center gap-2 rounded-xl border px-3 py-2.5 text-sm font-medium transition ${
                  playerSide === PLAYER_GREEN
                    ? 'border-[#8be04e] bg-[#8be04e]/10 text-[#8be04e]'
                    : 'border-[#2e2e2e] bg-[#141414] text-neutral-300 hover:border-neutral-600'
                }`}
              >
                <HexBadge side={PLAYER_GREEN} size={16} />
                <span>Green (1st)</span>
              </button>
              <button
                type="button"
                onClick={() => setPlayerSide(PLAYER_RED)}
                className={`flex items-center justify-center gap-2 rounded-xl border px-3 py-2.5 text-sm font-medium transition ${
                  playerSide === PLAYER_RED
                    ? 'border-[#b84a6b] bg-[#b84a6b]/15 text-[#e27b99]'
                    : 'border-[#2e2e2e] bg-[#141414] text-neutral-300 hover:border-neutral-600'
                }`}
              >
                <HexBadge side={PLAYER_RED} size={16} />
                <span>Red (2nd)</span>
              </button>
            </div>
          </div>

          {/* Board Size */}
          <div>
            <label className="mb-1.5 block text-xs font-medium uppercase tracking-wider text-neutral-400">
              Board Size
            </label>
            <div className="grid grid-cols-3 gap-2">
              {BOARD_SIZES.map((sz) => (
                <button
                  key={sz}
                  type="button"
                  onClick={() => setBoardSize(sz)}
                  className={`rounded-xl border py-2 text-sm font-medium transition ${
                    boardSize === sz
                      ? 'border-[#8be04e] bg-[#8be04e]/10 text-[#8be04e]'
                      : 'border-[#2e2e2e] bg-[#141414] text-neutral-300 hover:border-neutral-600'
                  }`}
                >
                  {sz} × {sz}
                </button>
              ))}
            </div>
          </div>

          {/* Bot Version */}
          <div>
            <label className="mb-1.5 block text-xs font-medium uppercase tracking-wider text-neutral-400">
              Bot Version
            </label>
            <div className="space-y-2">
              {availableModels.map((m) => {
                const selected = m.id === activeModelId;
                return (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => setModelId(m.id)}
                    className={`flex w-full flex-col rounded-xl border px-3.5 py-2.5 text-left transition ${
                      selected
                        ? 'border-[#8be04e] bg-[#8be04e]/10'
                        : 'border-[#2e2e2e] bg-[#141414] hover:border-neutral-600'
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className={`text-sm font-medium ${selected ? 'text-[#8be04e]' : 'text-neutral-200'}`}>
                        {m.name}
                      </span>
                      <span className="text-[11px] font-mono text-neutral-400">
                        Elo ~{m.rating}
                      </span>
                    </div>
                    <span className="mt-0.5 text-xs text-neutral-400">{m.description}</span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Time Control */}
          <div>
            <label className="mb-1.5 block text-xs font-medium uppercase tracking-wider text-neutral-400">
              Time Control
            </label>
            <div className="grid grid-cols-4 gap-2">
              {TIME_OPTIONS.map((t) => (
                <button
                  key={t.sec}
                  type="button"
                  onClick={() => setTimeControlSec(t.sec)}
                  className={`rounded-xl border py-1.5 font-mono text-xs font-medium transition ${
                    timeControlSec === t.sec
                      ? 'border-[#8be04e] bg-[#8be04e]/10 text-[#8be04e]'
                      : 'border-[#2e2e2e] bg-[#141414] text-neutral-300 hover:border-neutral-600'
                  }`}
                >
                  {t.label}
                </button>
              ))}
            </div>
          </div>
        </div>

        <button
          type="button"
          onClick={() =>
            onStart({
              boardSize,
              playerSide,
              modelId: activeModelId,
              timeControlSec,
            })
          }
          className="mt-6 w-full rounded-xl bg-[#8be04e] py-2.5 text-sm font-semibold text-[#141414] transition hover:bg-[#9ef562]"
        >
          Start Game
        </button>
      </div>
    </div>
  );
};
