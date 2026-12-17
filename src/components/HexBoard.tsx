import React, { useMemo, useState } from 'react';
import type { CellState, Player } from '../types/hex';
import { PLAYER_GREEN, PLAYER_RED } from '../types/hex';

interface HexBoardProps {
  boardSize: number;
  board: CellState[];
  currentTurn: Player;
  isPlayerTurn: boolean;
  isGameOver: boolean;
  winner: 0 | Player;
  lastMove: number | null;
  winningPath: number[];
  zoom: number;
  onCellClick: (idx: number) => void;
}

const SQRT3 = Math.sqrt(3);
const HEX_RADIUS = 26;
const HEX_W = SQRT3 * HEX_RADIUS;
const ROW_STEP = 1.5 * HEX_RADIUS;
const PAD = 34;

function hexVertices(cx: number, cy: number, r: number): [number, number][] {
  const pts: [number, number][] = [];
  for (let i = 0; i < 6; i++) {
    // Pointy-top: -90, -30, 30, 90, 150, 210 degrees
    const angle = ((60 * i - 90) * Math.PI) / 180;
    pts.push([cx + r * Math.cos(angle), cy + r * Math.sin(angle)]);
  }
  return pts;
}

function pointsToString(pts: [number, number][]): string {
  return pts.map(([x, y]) => `${x.toFixed(2)},${y.toFixed(2)}`).join(' ');
}

export const HexBoard: React.FC<HexBoardProps> = ({
  boardSize,
  board,
  currentTurn,
  isPlayerTurn,
  isGameOver,
  winner,
  lastMove,
  winningPath,
  zoom,
  onCellClick,
}) => {
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);

  const winningSet = useMemo(() => new Set(winningPath), [winningPath]);

  const geometry = useMemo(() => {
    const n = boardSize;
    const cells: {
      idx: number;
      r: number;
      c: number;
      cx: number;
      cy: number;
      points: string;
    }[] = [];

    const originX = PAD + HEX_W * 0.5;
    const originY = PAD + HEX_RADIUS;

    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) {
        const idx = r * n + c;
        const cx = originX + (c + r * 0.5) * HEX_W;
        const cy = originY + r * ROW_STEP;
        const verts = hexVertices(cx, cy, HEX_RADIUS - 0.8);
        cells.push({
          idx,
          r,
          c,
          cx,
          cy,
          points: pointsToString(verts),
        });
      }
    }

    // Outer zigzag border polylines (using exact unshrunk HEX_RADIUS)
    const topPts: [number, number][] = [];
    const bottomPts: [number, number][] = [];
    for (let c = 0; c < n; c++) {
      const topCx = originX + c * HEX_W;
      const topCy = originY;
      const tv = hexVertices(topCx, topCy, HEX_RADIUS);
      if (c === 0) topPts.push(tv[5]); // Top-left
      topPts.push(tv[0]); // Top
      topPts.push(tv[1]); // Top-right

      const botCx = originX + (c + (n - 1) * 0.5) * HEX_W;
      const botCy = originY + (n - 1) * ROW_STEP;
      const bv = hexVertices(botCx, botCy, HEX_RADIUS);
      if (c === 0) bottomPts.push(bv[4]); // Bottom-left
      bottomPts.push(bv[3]); // Bottom
      bottomPts.push(bv[2]); // Bottom-right
    }

    const leftPts: [number, number][] = [];
    const rightPts: [number, number][] = [];
    for (let r = 0; r < n; r++) {
      const leftCx = originX + r * 0.5 * HEX_W;
      const leftCy = originY + r * ROW_STEP;
      const lv = hexVertices(leftCx, leftCy, HEX_RADIUS);
      if (r === 0) leftPts.push(lv[5]); // Top-left
      leftPts.push(lv[4]); // Bottom-left
      leftPts.push(lv[3]); // Bottom

      const rightCx = originX + (n - 1 + r * 0.5) * HEX_W;
      const rightCy = originY + r * ROW_STEP;
      const rv = hexVertices(rightCx, rightCy, HEX_RADIUS);
      if (r === 0) rightPts.push(rv[0]); // Top
      rightPts.push(rv[1]); // Top-right
      rightPts.push(rv[2]); // Bottom-right
    }

    const width = originX + (n - 1 + (n - 1) * 0.5) * HEX_W + HEX_W * 0.5 + PAD;
    const height = originY + (n - 1) * ROW_STEP + HEX_RADIUS + PAD;

    return {
      cells,
      topBorder: pointsToString(topPts),
      bottomBorder: pointsToString(bottomPts),
      leftBorder: pointsToString(leftPts),
      rightBorder: pointsToString(rightPts),
      width,
      height,
    };
  }, [boardSize]);

  const redBorderColor =
    winner === PLAYER_RED || (isPlayerTurn && currentTurn === PLAYER_RED && hoveredIdx !== null)
      ? '#b84a6b'
      : '#6b3346';

  const greenBorderColor = winner === PLAYER_GREEN ? '#9ef562' : '#8be04e';

  return (
    <div className="relative flex items-center justify-center overflow-auto rounded-2xl border border-[#2a2a2a] bg-[#1e1e1e] p-3 shadow-2xl">
      <svg
        width={geometry.width * zoom}
        height={geometry.height * zoom}
        viewBox={`0 0 ${geometry.width} ${geometry.height}`}
        className="select-none transition-[width,height] duration-150 ease-out"
        role="grid"
        aria-label={`${boardSize} by ${boardSize} Hex board`}
      >
        <defs>
          <filter id="win-glow" x="-30%" y="-30%" width="160%" height="160%">
            <feGaussianBlur stdDeviation="2.8" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
        </defs>

        {/* Hex Cells */}
        {geometry.cells.map((cell) => {
          const state = board[cell.idx] ?? 0;
          const isEmpty = state === 0;
          const canClick = isEmpty && isPlayerTurn && !isGameOver;
          const isHovered = canClick && hoveredIdx === cell.idx;
          const isLast = lastMove === cell.idx;
          const isWinning = winningSet.has(cell.idx);

          let fill = '#191919';
          let stroke = '#2e2e2e';
          let strokeWidth = 1.25;

          if (isHovered) {
            fill = currentTurn === PLAYER_GREEN ? '#22301b' : '#2c1c23';
            stroke = currentTurn === PLAYER_GREEN ? '#8be04e' : '#b84a6b';
            strokeWidth = 1.6;
          }

          if (isWinning) {
            stroke = '#ffffff';
            strokeWidth = 2;
          }

          return (
            <g
              key={cell.idx}
              onClick={() => {
                if (canClick) onCellClick(cell.idx);
              }}
              onMouseEnter={() => {
                if (canClick) setHoveredIdx(cell.idx);
              }}
              onMouseLeave={() => {
                if (hoveredIdx === cell.idx) setHoveredIdx(null);
              }}
              className={canClick ? 'cursor-pointer' : 'cursor-default'}
            >
              <polygon
                points={cell.points}
                fill={fill}
                stroke={stroke}
                strokeWidth={strokeWidth}
                className="transition-colors duration-100"
              />

              {/* Hover ghost stone */}
              {isHovered && (
                <circle
                  cx={cell.cx}
                  cy={cell.cy}
                  r={HEX_RADIUS * 0.48}
                  fill={currentTurn === PLAYER_GREEN ? '#8be04e' : '#b84a6b'}
                  opacity={0.35}
                />
              )}

              {/* Placed stone */}
              {state !== 0 && (
                <g filter={isWinning ? 'url(#win-glow)' : undefined}>
                  <circle
                    cx={cell.cx}
                    cy={cell.cy}
                    r={HEX_RADIUS * 0.52}
                    fill={state === PLAYER_GREEN ? '#8be04e' : isWinning ? '#d45a7e' : '#b84a6b'}
                  />
                  {/* Subtle inner specular */}
                  <circle
                    cx={cell.cx - HEX_RADIUS * 0.14}
                    cy={cell.cy - HEX_RADIUS * 0.14}
                    r={HEX_RADIUS * 0.16}
                    fill="#ffffff"
                    opacity={state === PLAYER_GREEN ? 0.28 : 0.18}
                  />
                </g>
              )}

              {/* Last move ring */}
              {isLast && !isWinning && state !== 0 && (
                <circle
                  cx={cell.cx}
                  cy={cell.cy}
                  r={HEX_RADIUS * 0.24}
                  fill="none"
                  stroke="#141414"
                  strokeWidth={2.2}
                />
              )}

              {/* Winning path ring */}
              {isWinning && (
                <circle
                  cx={cell.cx}
                  cy={cell.cy}
                  r={HEX_RADIUS * 0.26}
                  fill="#ffffff"
                  opacity={0.9}
                />
              )}
            </g>
          );
        })}

        {/* Zigzag Borders: Red Left/Right, Green Top/Bottom */}
        <polyline
          points={geometry.leftBorder}
          fill="none"
          stroke={redBorderColor}
          strokeWidth={4.5}
          strokeLinecap="round"
          strokeLinejoin="round"
          className="pointer-events-none transition-colors duration-200"
        />
        <polyline
          points={geometry.rightBorder}
          fill="none"
          stroke={redBorderColor}
          strokeWidth={4.5}
          strokeLinecap="round"
          strokeLinejoin="round"
          className="pointer-events-none transition-colors duration-200"
        />
        <polyline
          points={geometry.topBorder}
          fill="none"
          stroke={greenBorderColor}
          strokeWidth={4.5}
          strokeLinecap="round"
          strokeLinejoin="round"
          className="pointer-events-none transition-colors duration-200"
        />
        <polyline
          points={geometry.bottomBorder}
          fill="none"
          stroke={greenBorderColor}
          strokeWidth={4.5}
          strokeLinecap="round"
          strokeLinejoin="round"
          className="pointer-events-none transition-colors duration-200"
        />
      </svg>
    </div>
  );
};
