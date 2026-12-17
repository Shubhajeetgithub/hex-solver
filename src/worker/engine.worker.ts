import type { Player, WorkerRequest, WorkerResponse } from '../types/hex';

interface HexWasmModule {
  _hex_init(n: number): void;
  _hex_set_board(cellsPtr: number, n: number, nextPlayer: number): void;
  _hex_load_weights(dataPtr: number, size: number): number;
  _hex_best_move(timeLimitMs: number, maxDepth: number): number;
  _hex_check_win(): number;
  _hex_get_winning_path(player: number, outPathPtr: number, maxLen: number): number;
  _malloc(size: number): number;
  _free(ptr: number): void;
  HEAPU8: Uint8Array;
  HEAP32: Int32Array;
}

let wasm: HexWasmModule | null = null;
let initialized = false;

function post(msg: WorkerResponse) {
  self.postMessage(msg);
}

// Lightweight TS fallback only used if public/wasm/hex_engine.js has not been built yet
function tsCheckWin(board: number[], n: number, player: Player): number[] {
  const visited = new Uint8Array(n * n);
  const parent = new Int32Array(n * n).fill(-1);
  const queue: number[] = [];
  const dr = [-1, -1, 0, 0, 1, 1];
  const dc = [0, 1, -1, 1, -1, 0];

  for (let i = 0; i < n; i++) {
    const idx = player === 1 ? i : i * n;
    if (board[idx] === player) {
      visited[idx] = 1;
      queue.push(idx);
    }
  }

  let head = 0;
  let endNode = -1;
  while (head < queue.length) {
    const curr = queue[head++];
    const r = Math.floor(curr / n);
    const c = curr % n;
    if ((player === 1 && r === n - 1) || (player === 2 && c === n - 1)) {
      endNode = curr;
      break;
    }
    for (let d = 0; d < 6; d++) {
      const nr = r + dr[d];
      const nc = c + dc[d];
      if (nr >= 0 && nr < n && nc >= 0 && nc < n) {
        const nxt = nr * n + nc;
        if (!visited[nxt] && board[nxt] === player) {
          visited[nxt] = 1;
          parent[nxt] = curr;
          queue.push(nxt);
        }
      }
    }
  }

  if (endNode === -1) return [];
  const path: number[] = [];
  for (let cur = endNode; cur !== -1; cur = parent[cur]) {
    path.push(cur);
  }
  return path.reverse();
}

function tsFallbackBestMove(board: number[], n: number): number {
  const center = (n - 1) / 2;
  let best = -1;
  let bestDist = Infinity;
  for (let i = 0; i < n * n; i++) {
    if (board[i] === 0) {
      const r = Math.floor(i / n);
      const c = i % n;
      const d = (r - center) ** 2 + (c - center) ** 2;
      if (d < bestDist) {
        bestDist = d;
        best = i;
      }
    }
  }
  return best;
}

async function initWasm(baseUrl: string, boardSize: number) {
  if (!initialized) {
    try {
      const wasmJsUrl = new URL('wasm/hex_engine.js', baseUrl).href;
      const factoryModule = await import(/* @vite-ignore */ wasmJsUrl);
      const createModule = factoryModule.default;
      wasm = await createModule({
        locateFile: (path: string) => new URL(`wasm/${path}`, baseUrl).href,
      });
    } catch {
      wasm = null;
    }
    initialized = true;
  }

  if (wasm) {
    wasm._hex_init(boardSize);
  }
  post({ type: 'ready', usingWasm: wasm !== null });
}

function setWasmBoard(board: number[], n: number, nextPlayer: Player) {
  if (!wasm) return;
  const bytes = n * n;
  const ptr = wasm._malloc(bytes);
  try {
    wasm.HEAPU8.set(board, ptr);
    wasm._hex_set_board(ptr, n, nextPlayer);
  } finally {
    wasm._free(ptr);
  }
}

function readWasmWin(n: number): { winner: 0 | Player; winningPath: number[] } {
  if (!wasm) return { winner: 0, winningPath: [] };
  const winner = wasm._hex_check_win() as 0 | Player;
  if (winner === 0) {
    return { winner: 0, winningPath: [] };
  }
  const maxLen = n * n;
  const pathPtr = wasm._malloc(maxLen * 4);
  try {
    const len = wasm._hex_get_winning_path(winner, pathPtr, maxLen);
    const baseIdx = pathPtr >> 2;
    const winningPath = Array.from(wasm.HEAP32.subarray(baseIdx, baseIdx + len));
    return { winner, winningPath };
  } finally {
    wasm._free(pathPtr);
  }
}

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const req = event.data;
  try {
    if (req.type === 'init') {
      await initWasm(req.baseUrl, req.boardSize);
      return;
    }

    if (req.type === 'loadModel') {
      if (!wasm) {
        post({ type: 'modelLoaded', loadedWeights: false, fallbackReason: 'WASM not loaded' });
        return;
      }
      if (!req.file) {
        wasm._hex_load_weights(0, 0);
        post({ type: 'modelLoaded', loadedWeights: false });
        return;
      }
      const url = new URL(req.file, req.baseUrl).href;
      const res = await fetch(url);
      const contentType = res.headers.get('content-type') ?? '';
      if (!res.ok || contentType.includes('text/html')) {
        wasm._hex_load_weights(0, 0);
        post({
          type: 'modelLoaded',
          loadedWeights: false,
          fallbackReason: `Weights file not found (${req.file}) — using 0-1 BFS fallback`,
        });
        return;
      }
      const buf = new Uint8Array(await res.arrayBuffer());
      const ptr = wasm._malloc(buf.length);
      try {
        wasm.HEAPU8.set(buf, ptr);
        const ok = wasm._hex_load_weights(ptr, buf.length);
        post({
          type: 'modelLoaded',
          loadedWeights: ok === 1,
          fallbackReason: ok === 1 ? undefined : 'Invalid weight header — using 0-1 BFS fallback',
        });
      } finally {
        wasm._free(ptr);
      }
      return;
    }

    if (req.type === 'checkWin') {
      if (wasm) {
        setWasmBoard(req.board, req.boardSize, req.nextPlayer);
        const { winner, winningPath } = readWasmWin(req.boardSize);
        post({ type: 'winResult', winner, winningPath });
      } else {
        const gPath = tsCheckWin(req.board, req.boardSize, 1);
        if (gPath.length > 0) {
          post({ type: 'winResult', winner: 1, winningPath: gPath });
          return;
        }
        const rPath = tsCheckWin(req.board, req.boardSize, 2);
        post({ type: 'winResult', winner: rPath.length > 0 ? 2 : 0, winningPath: rPath });
      }
      return;
    }

    if (req.type === 'computeMove') {
      if (wasm) {
        setWasmBoard(req.board, req.boardSize, req.nextPlayer);
        const move = wasm._hex_best_move(req.timeLimitMs, req.maxDepth);
        if (move >= 0) {
          const nextBoard = req.board.slice();
          nextBoard[move] = req.nextPlayer;
          setWasmBoard(nextBoard, req.boardSize, req.nextPlayer === 1 ? 2 : 1);
        }
        const { winner, winningPath } = readWasmWin(req.boardSize);
        post({ type: 'bestMove', move, winner, winningPath });
      } else {
        const move = tsFallbackBestMove(req.board, req.boardSize);
        const nextBoard = req.board.slice();
        if (move >= 0) nextBoard[move] = req.nextPlayer;
        const path = move >= 0 ? tsCheckWin(nextBoard, req.boardSize, req.nextPlayer) : [];
        post({
          type: 'bestMove',
          move,
          winner: path.length > 0 ? req.nextPlayer : 0,
          winningPath: path,
        });
      }
    }
  } catch (err) {
    post({
      type: 'error',
      message: err instanceof Error ? err.message : 'Unknown worker error',
    });
  }
};
