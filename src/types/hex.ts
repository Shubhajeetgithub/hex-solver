export type Player = 1 | 2; // 1 = GREEN, 2 = RED
export type CellState = 0 | Player;

export const PLAYER_GREEN: Player = 1;
export const PLAYER_RED: Player = 2;

export interface ModelEntry {
  id: string;
  name: string;
  rating: number;
  type: 'heuristic' | 'fcn-bin' | string;
  file: string | null;
  supportedSizes: number[];
  description: string;
}

export interface ModelManifest {
  default: string;
  models: ModelEntry[];
}

export interface GameConfig {
  boardSize: number;
  playerSide: Player;
  modelId: string;
  timeControlSec: number;
}

export type WorkerRequest =
  | { type: 'init'; baseUrl: string; boardSize: number }
  | { type: 'loadModel'; baseUrl: string; file: string | null }
  | {
      type: 'computeMove';
      board: number[];
      boardSize: number;
      nextPlayer: Player;
      timeLimitMs: number;
      maxDepth: number;
    }
  | { type: 'checkWin'; board: number[]; boardSize: number; nextPlayer: Player };

export type WorkerResponse =
  | { type: 'ready'; usingWasm: boolean }
  | { type: 'modelLoaded'; loadedWeights: boolean; fallbackReason?: string }
  | { type: 'bestMove'; move: number; winner: 0 | Player; winningPath: number[] }
  | { type: 'winResult'; winner: 0 | Player; winningPath: number[] }
  | { type: 'error'; message: string };
