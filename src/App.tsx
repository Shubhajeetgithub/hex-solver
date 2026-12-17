import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { HexBoard } from './components/HexBoard';
import { BottomHud, TopHud } from './components/GameControls';
import { SetupModal } from './components/SetupModal';
import type {
  CellState,
  GameConfig,
  ModelEntry,
  ModelManifest,
  Player,
  WorkerRequest,
  WorkerResponse,
} from './types/hex';
import { PLAYER_GREEN, PLAYER_RED } from './types/hex';

const FALLBACK_MANIFEST: ModelManifest = {
  default: 'v0-heuristic',
  models: [
    {
      id: 'v0-heuristic',
      name: 'v0 · Shortest-Path Baseline',
      rating: 1000,
      type: 'heuristic',
      file: null,
      supportedSizes: [9, 10, 11],
      description: '0-1 BFS potential + Alpha-Beta (no neural weights)',
    },
  ],
};

function getInitialBoardSize(): number {
  const params = new URLSearchParams(window.location.search);
  const raw = parseInt(params.get('size') ?? '9', 10);
  if (Number.isFinite(raw) && raw >= 5 && raw <= 11) {
    return raw;
  }
  return 9;
}

function buildBoardFromHistory(size: number, moves: number[]): CellState[] {
  const board: CellState[] = new Array(size * size).fill(0);
  for (let i = 0; i < moves.length; i++) {
    board[moves[i]] = i % 2 === 0 ? PLAYER_GREEN : PLAYER_RED;
  }
  return board;
}

export const App: React.FC = () => {
  const [manifest, setManifest] = useState<ModelManifest>(FALLBACK_MANIFEST);
  const [config, setConfig] = useState<GameConfig>(() => ({
    boardSize: getInitialBoardSize(),
    playerSide: PLAYER_GREEN,
    modelId: FALLBACK_MANIFEST.default,
    timeControlSec: 120,
  }));

  const [setupOpen, setSetupOpen] = useState(true);
  const [hasStartedOnce, setHasStartedOnce] = useState(false);

  const [moveHistory, setMoveHistory] = useState<number[]>([]);
  const [redoStack, setRedoStack] = useState<number[]>([]);
  const [winner, setWinner] = useState<0 | Player>(0);
  const [timeoutWinner, setTimeoutWinner] = useState<0 | Player>(0);
  const [winningPath, setWinningPath] = useState<number[]>([]);

  const [playerTimeSec, setPlayerTimeSec] = useState(config.timeControlSec);
  const [botTimeSec, setBotTimeSec] = useState(config.timeControlSec);
  const [zoom, setZoom] = useState(1.0);

  const [workerReady, setWorkerReady] = useState(false);
  const [isThinking, setIsThinking] = useState(false);
  const [fallbackNotice, setFallbackNotice] = useState<string | null>(null);

  const workerRef = useRef<Worker | null>(null);
  const baseUrl = useMemo(() => new URL('./', window.location.href).href, []);

  // Derived game state
  const board = useMemo(
    () => buildBoardFromHistory(config.boardSize, moveHistory),
    [config.boardSize, moveHistory]
  );
  const currentTurn: Player = moveHistory.length % 2 === 0 ? PLAYER_GREEN : PLAYER_RED;
  const botSide: Player = config.playerSide === PLAYER_GREEN ? PLAYER_RED : PLAYER_GREEN;
  const effectiveWinner = winner !== 0 ? winner : timeoutWinner;
  const isGameOver = effectiveWinner !== 0;
  const isPlayerTurn = currentTurn === config.playerSide && !isGameOver;
  const isBotTurn = currentTurn === botSide && !isGameOver;
  const lastMove = moveHistory.length > 0 ? moveHistory[moveHistory.length - 1] : null;

  const selectedModel: ModelEntry | null = useMemo(
    () => manifest.models.find((m) => m.id === config.modelId) ?? manifest.models[0] ?? null,
    [manifest.models, config.modelId]
  );

  // Load models/manifest.json dynamically
  useEffect(() => {
    fetch(new URL('models/manifest.json', baseUrl).href)
      .then((res) => (res.ok ? res.json() : null))
      .then((data: ModelManifest | null) => {
        if (data && Array.isArray(data.models) && data.models.length > 0) {
          setManifest(data);
          setConfig((prev) => ({
            ...prev,
            modelId: data.default || data.models[0].id,
          }));
        }
      })
      .catch(() => {
        // Keep fallback manifest
      });
  }, [baseUrl]);

  // Initialize dedicated Web Worker
  useEffect(() => {
    const w = new Worker(new URL('./worker/engine.worker.ts', import.meta.url), {
      type: 'module',
    });
    workerRef.current = w;

    w.onmessage = (e: MessageEvent<WorkerResponse>) => {
      const msg = e.data;
      if (msg.type === 'ready') {
        setWorkerReady(true);
        if (!msg.usingWasm) {
          setFallbackNotice('WASM not built — using JS fallback');
        }
      } else if (msg.type === 'modelLoaded') {
        setFallbackNotice(msg.fallbackReason ?? null);
      } else if (msg.type === 'winResult') {
        if (msg.winner !== 0) {
          setWinner(msg.winner);
          setWinningPath(msg.winningPath);
        }
      } else if (msg.type === 'bestMove') {
        setIsThinking(false);
        if (msg.move >= 0) {
          setMoveHistory((prev) => [...prev, msg.move]);
          setRedoStack([]);
        }
        if (msg.winner !== 0) {
          setWinner(msg.winner);
          setWinningPath(msg.winningPath);
        }
      } else if (msg.type === 'error') {
        setIsThinking(false);
        setFallbackNotice(msg.message);
      }
    };

    const initReq: WorkerRequest = {
      type: 'init',
      baseUrl,
      boardSize: config.boardSize,
    };
    w.postMessage(initReq);

    return () => {
      w.terminate();
      workerRef.current = null;
    };
  }, [baseUrl]);

  // Countdown clock
  useEffect(() => {
    if (setupOpen || isGameOver) return;
    const id = window.setInterval(() => {
      if (currentTurn === config.playerSide) {
        setPlayerTimeSec((t) => {
          if (t <= 1) {
            setTimeoutWinner(botSide);
            return 0;
          }
          return t - 1;
        });
      } else {
        setBotTimeSec((t) => {
          if (t <= 1) {
            setTimeoutWinner(config.playerSide);
            return 0;
          }
          return t - 1;
        });
      }
    }, 1000);
    return () => window.clearInterval(id);
  }, [setupOpen, isGameOver, currentTurn, config.playerSide, botSide]);

  // Trigger Bot move when it is bot's turn
  useEffect(() => {
    if (!workerReady || setupOpen || !isBotTurn || isThinking || !workerRef.current) return;

    setIsThinking(true);
    // Adaptive per-move time budget (e.g. 450ms–900ms, capped by remaining clock)
    const timeLimitMs = Math.min(800, Math.max(150, botTimeSec * 40));
    const req: WorkerRequest = {
      type: 'computeMove',
      board,
      boardSize: config.boardSize,
      nextPlayer: botSide,
      timeLimitMs,
      maxDepth: 6,
    };
    workerRef.current.postMessage(req);
  }, [workerReady, setupOpen, isBotTurn, isThinking, board, config.boardSize, botSide, botTimeSec]);

  const handleStartGame = useCallback(
    (nextConfig: GameConfig) => {
      setConfig(nextConfig);
      setMoveHistory([]);
      setRedoStack([]);
      setWinner(0);
      setTimeoutWinner(0);
      setWinningPath([]);
      setPlayerTimeSec(nextConfig.timeControlSec);
      setBotTimeSec(nextConfig.timeControlSec);
      setIsThinking(false);
      setSetupOpen(false);
      setHasStartedOnce(true);

      if (workerRef.current) {
        workerRef.current.postMessage({
          type: 'init',
          baseUrl,
          boardSize: nextConfig.boardSize,
        } satisfies WorkerRequest);

        const model = manifest.models.find((m) => m.id === nextConfig.modelId);
        workerRef.current.postMessage({
          type: 'loadModel',
          baseUrl,
          file: model?.file ?? null,
        } satisfies WorkerRequest);
      }
    },
    [baseUrl, manifest.models]
  );

  const handleCellClick = useCallback(
    (idx: number) => {
      if (!isPlayerTurn || isThinking || board[idx] !== 0) return;

      const nextHistory = [...moveHistory, idx];
      const nextBoard = buildBoardFromHistory(config.boardSize, nextHistory);
      setMoveHistory(nextHistory);
      setRedoStack([]);

      if (workerRef.current) {
        workerRef.current.postMessage({
          type: 'checkWin',
          board: nextBoard,
          boardSize: config.boardSize,
          nextPlayer: botSide,
        } satisfies WorkerRequest);
      }
    },
    [isPlayerTurn, isThinking, board, moveHistory, config.boardSize, botSide]
  );

  const handleUndo = useCallback(() => {
    if (isThinking || moveHistory.length === 0) return;
    // Step back to player's previous turn (2 plies if bot just moved, 1 ply otherwise)
    const steps =
      moveHistory.length >= 2 && currentTurn === config.playerSide ? 2 : 1;
    const popped = moveHistory.slice(moveHistory.length - steps);
    setMoveHistory((prev) => prev.slice(0, prev.length - steps));
    setRedoStack((prev) => [...popped.reverse(), ...prev]);
    setWinner(0);
    setTimeoutWinner(0);
    setWinningPath([]);
  }, [isThinking, moveHistory, currentTurn, config.playerSide]);

  const handleRedo = useCallback(() => {
    if (isThinking || redoStack.length === 0) return;
    const steps = redoStack.length >= 2 ? 2 : 1;
    const restored = redoStack.slice(0, steps);
    const nextHistory = [...moveHistory, ...restored];
    setMoveHistory(nextHistory);
    setRedoStack((prev) => prev.slice(steps));

    if (workerRef.current) {
      const nextBoard = buildBoardFromHistory(config.boardSize, nextHistory);
      workerRef.current.postMessage({
        type: 'checkWin',
        board: nextBoard,
        boardSize: config.boardSize,
        nextPlayer: nextHistory.length % 2 === 0 ? PLAYER_GREEN : PLAYER_RED,
      } satisfies WorkerRequest);
    }
  }, [isThinking, redoStack, moveHistory, config.boardSize]);

  return (
    <div className="flex min-h-screen flex-col items-center justify-center gap-3 bg-[#141414] px-3 py-4 text-neutral-100">
      <TopHud
        botSide={botSide}
        selectedModel={selectedModel}
        botTimeSec={botTimeSec}
        isBotTurn={isBotTurn}
        isThinking={isThinking}
        isGameOver={isGameOver}
        fallbackNotice={fallbackNotice}
      />

      {/* Game Over Banner */}
      {isGameOver && (
        <div className="flex w-full max-w-2xl items-center justify-between rounded-xl border border-[#2e2e2e] bg-[#1e1e1e] px-4 py-2 text-sm">
          <span className="font-medium">
            {effectiveWinner === config.playerSide ? (
              <span className="text-[#8be04e]">You won!</span>
            ) : (
              <span className="text-[#e27b99]">HexBot won!</span>
            )}{' '}
            <span className="text-neutral-400">
              {timeoutWinner !== 0
                ? '(on time)'
                : `(${effectiveWinner === PLAYER_GREEN ? 'Green' : 'Red'} connected both borders)`}
            </span>
          </span>
          <button
            type="button"
            onClick={() => setSetupOpen(true)}
            className="rounded-lg bg-[#8be04e] px-3 py-1 text-xs font-semibold text-[#141414] hover:bg-[#9ef562]"
          >
            Play Again
          </button>
        </div>
      )}

      <HexBoard
        boardSize={config.boardSize}
        board={board}
        currentTurn={currentTurn}
        isPlayerTurn={isPlayerTurn}
        isGameOver={isGameOver}
        winner={effectiveWinner}
        lastMove={lastMove}
        winningPath={winningPath}
        zoom={zoom}
        onCellClick={handleCellClick}
      />

      <BottomHud
        playerSide={config.playerSide}
        playerTimeSec={playerTimeSec}
        isPlayerTurn={isPlayerTurn}
        isGameOver={isGameOver}
        canUndo={!isThinking && moveHistory.length > 0}
        canRedo={!isThinking && redoStack.length > 0}
        zoom={zoom}
        onUndo={handleUndo}
        onRedo={handleRedo}
        onZoomChange={setZoom}
        onOpenSetup={() => setSetupOpen(true)}
      />

      <SetupModal
        isOpen={setupOpen}
        models={manifest.models}
        initialConfig={config}
        onStart={handleStartGame}
        onClose={hasStartedOnce ? () => setSetupOpen(false) : undefined}
      />
    </div>
  );
};

export default App;
