#!/usr/bin/env python3
"""
Train a size-agnostic HexFCN value network in PyTorch via multi-size self-play
+ 0-1 BFS potential distillation, and export to public/models/v1_fcn.bin.

Usage (in your PyTorch environment):
  python scripts/train_fcn.py
  python scripts/train_fcn.py --iters 10 --games 400 --epochs 10
"""

import argparse
import copy
import math
import random
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from export_weights import export_from_pytorch

GREEN = 1
RED = 2
NEIGHBORS = [(-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0)]


class HexFCN(nn.Module):
    """Size-agnostic 5-layer FCN (11x11 receptive field) matching engine/evaluator.hpp."""

    def __init__(self, channels: Tuple[int, ...] = (16, 16, 16, 16, 8)):
        super().__init__()
        layers = []
        in_c = 4
        for out_c in channels:
            layers.append(nn.Conv2d(in_c, out_c, kernel_size=3, padding=0, bias=True))
            in_c = out_c
        self.convs = nn.ModuleList(layers)
        self.head = nn.Linear(in_c, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, conv in enumerate(self.convs):
            x = conv(x)
            if i + 1 < len(self.convs):
                x = F.relu(x)
                x = F.pad(x, (1, 1, 1, 1), value=0.0)
        gap = x.mean(dim=(-2, -1))
        return torch.tanh(self.head(gap)).squeeze(-1)


def encode_board(board: List[int], n: int, to_move: int) -> torch.Tensor:
    """Encodes board as (4, N+2, N+2) matching engine/evaluator.hpp."""
    p = n + 2
    t = torch.zeros((4, p, p), dtype=torch.float32)
    opp = RED if to_move == GREEN else GREEN

    for i in range(1, n + 1):
        if to_move == GREEN:
            t[0, 0, i] = 1.0
            t[0, n + 1, i] = 1.0
            t[1, i, 0] = 1.0
            t[1, i, n + 1] = 1.0
        else:
            t[0, i, 0] = 1.0
            t[0, i, n + 1] = 1.0
            t[1, 0, i] = 1.0
            t[1, n + 1, i] = 1.0

    for r in range(n):
        for c in range(n):
            v = board[r * n + c]
            t[3, r + 1, c + 1] = 1.0
            if v == to_move:
                t[0, r + 1, c + 1] = 1.0
            elif v == opp:
                t[1, r + 1, c + 1] = 1.0
            else:
                t[2, r + 1, c + 1] = 1.0
    return t


def check_win(board: List[int], n: int, player: int) -> bool:
    visited = [False] * (n * n)
    q: deque[int] = deque()
    for i in range(n):
        idx = i if player == GREEN else i * n
        if board[idx] == player:
            visited[idx] = True
            q.append(idx)

    while q:
        curr = q.popleft()
        r, c = divmod(curr, n)
        if (player == GREEN and r == n - 1) or (player == RED and c == n - 1):
            return True
        for dr, dc in NEIGHBORS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n:
                nxt = nr * n + nc
                if not visited[nxt] and board[nxt] == player:
                    visited[nxt] = True
                    q.append(nxt)
    return False


def shortest_path_dist(board: List[int], n: int, player: int) -> int:
    opp = RED if player == GREEN else GREEN
    inf = 999
    dist = [inf] * (n * n)
    dq: deque[int] = deque()

    for i in range(n):
        idx = i if player == GREEN else i * n
        if board[idx] != opp:
            cost = 0 if board[idx] == player else 1
            dist[idx] = cost
            if cost == 0:
                dq.appendleft(idx)
            else:
                dq.append(idx)

    best = inf
    while dq:
        curr = dq.popleft()
        d = dist[curr]
        if d >= best:
            continue
        r, c = divmod(curr, n)
        if (player == GREEN and r == n - 1) or (player == RED and c == n - 1):
            best = min(best, d)
            continue
        for dr, dc in NEIGHBORS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n:
                nxt = nr * n + nc
                if board[nxt] != opp:
                    step = 0 if board[nxt] == player else 1
                    nd = d + step
                    if nd < dist[nxt]:
                        dist[nxt] = nd
                        if step == 0:
                            dq.appendleft(nxt)
                        else:
                            dq.append(nxt)
    return best


def bfs_value_target(board: List[int], n: int, to_move: int) -> float:
    opp = RED if to_move == GREEN else GREEN
    d_me = shortest_path_dist(board, n, to_move)
    d_opp = shortest_path_dist(board, n, opp)
    if d_me == 0:
        return 1.0
    if d_opp == 0:
        return -1.0
    if d_me >= 999:
        return -0.98
    if d_opp >= 999:
        return 0.98
    return math.tanh((d_opp - d_me) * 0.55)


@torch.no_grad()
def select_move(
    model: HexFCN,
    board: List[int],
    n: int,
    to_move: int,
    epsilon: float,
    use_model_prob: float,
    device: torch.device,
) -> int:
    empty = [i for i, v in enumerate(board) if v == 0]
    if len(empty) == 1 or random.random() < epsilon:
        return random.choice(empty)

    opp = RED if to_move == GREEN else GREEN
    for m in empty:
        board[m] = to_move
        won = check_win(board, n, to_move)
        board[m] = 0
        if won:
            return m
    for m in empty:
        board[m] = opp
        opp_won = check_win(board, n, opp)
        board[m] = 0
        if opp_won:
            return m

    if random.random() < use_model_prob:
        batch = []
        for m in empty:
            board[m] = to_move
            batch.append(encode_board(board, n, opp))
            board[m] = 0
        x = torch.stack(batch, dim=0).to(device)
        vals = -model(x)
        best_idx = int(torch.argmax(vals).item())
        return empty[best_idx]

    best_m = empty[0]
    best_score = -1e9
    for m in empty:
        board[m] = to_move
        d_me = shortest_path_dist(board, n, to_move)
        d_opp = shortest_path_dist(board, n, opp)
        board[m] = 0
        score = (d_opp - d_me) + random.uniform(-0.15, 0.15)
        if score > best_score:
            best_score = score
            best_m = m
    return best_m


def generate_self_play(
    model: HexFCN,
    past_pool: List[HexFCN],
    sizes: List[int],
    size_weights: List[float],
    num_games: int,
    use_model_prob: float,
    device: torch.device,
) -> Dict[int, List[Tuple[torch.Tensor, float]]]:
    by_size: Dict[int, List[Tuple[torch.Tensor, float]]] = {s: [] for s in sizes}
    model.eval()
    total_samples = 0

    for g in range(num_games):
        n = random.choices(sizes, weights=size_weights, k=1)[0]
        board = [0] * (n * n)
        to_move = GREEN
        traj: List[Tuple[torch.Tensor, float, int]] = []
        ply = 0

        # Mix current-vs-current and current-vs-past-weights for richer state representation
        if past_pool and random.random() < 0.65:
            opp_model = random.choice(past_pool)
            current_side = GREEN if (g % 2 == 0) else RED
        else:
            opp_model = model
            current_side = GREEN

        while True:
            bfs_v = bfs_value_target(board, n, to_move)
            state_t = encode_board(board, n, to_move)
            traj.append((state_t, bfs_v, to_move))

            active_model = model if to_move == current_side else opp_model
            # Slight opening exploration in first 4 plies, very low noise later
            eps = 0.12 if ply < 4 else 0.03
            move = select_move(
                active_model,
                board,
                n,
                to_move,
                epsilon=eps,
                use_model_prob=use_model_prob,
                device=device,
            )
            board[move] = to_move
            ply += 1
            if check_win(board, n, to_move):
                winner = to_move
                break
            to_move = RED if to_move == GREEN else GREEN

        for state_t, bfs_v, player in traj:
            outcome = 1.0 if player == winner else -1.0
            target = 0.60 * bfs_v + 0.40 * outcome
            by_size[n].append((state_t, target))
            by_size[n].append((torch.flip(state_t, dims=[1, 2]), target))
            total_samples += 2

        if (g + 1) % 50 == 0:
            print(f"  Generated {g + 1}/{num_games} games ({total_samples} samples)")

    return by_size


@torch.no_grad()
def evaluate_vs_bfs(model: HexFCN, n: int, games: int, device: torch.device) -> float:
    model.eval()
    wins = 0
    for g in range(games):
        model_side = GREEN if g % 2 == 0 else RED
        board = [0] * (n * n)
        to_move = GREEN
        while True:
            move = select_move(
                model,
                board,
                n,
                to_move,
                epsilon=0.0,
                use_model_prob=1.0 if to_move == model_side else 0.0,
                device=device,
            )
            board[move] = to_move
            if check_win(board, n, to_move):
                if to_move == model_side:
                    wins += 1
                break
            to_move = RED if to_move == GREEN else GREEN
    return wins / max(1, games)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HexFCN via multi-size self-play + BFS distillation")
    parser.add_argument("--games", type=int, default=400, help="Self-play games per iteration")
    parser.add_argument("--iters", type=int, default=10, help="Self-play + train iterations")
    parser.add_argument("--epochs", type=int, default=10, help="SGD epochs per iteration")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--eval-games", type=int, default=20)
    parser.add_argument("--ckpt", type=Path, default=Path("public/models/v1_fcn_ckpt.pt"))
    parser.add_argument("--out", type=Path, default=Path("public/models/v1_fcn.bin"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training 5-layer HexFCN on {device} (sizes=[9, 10, 11], iters={args.iters}, games/iter={args.games})")

    sizes = [9, 10, 11]
    size_weights = [0.60, 0.20, 0.20]

    model = HexFCN(channels=(16, 16, 16, 16, 8)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_epochs = args.iters * args.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=1e-4)

    replay: Dict[int, List[Tuple[torch.Tensor, float]]] = {s: [] for s in sizes}
    past_pool: List[HexFCN] = []
    best_win_rate = -1.0
    best_loss = float("inf")

    args.ckpt.parent.mkdir(parents=True, exist_ok=True)
    start_ts = time.time()

    for it in range(args.iters):
        use_model_prob = min(0.75, 0.15 * it)
        print(
            f"\n=== Iteration {it + 1}/{args.iters} "
            f"(model_policy={use_model_prob:.0%}, past_pool={len(past_pool)}, lr={scheduler.get_last_lr()[0]:.5f}) ==="
        )
        new_by_size = generate_self_play(model, past_pool, sizes, size_weights, args.games, use_model_prob, device)

        for s in sizes:
            replay[s].extend(new_by_size[s])
            if len(replay[s]) > 60000:
                replay[s] = replay[s][-60000:]

        model.train()
        last_epoch_loss = float("inf")
        for epoch in range(args.epochs):
            batches: List[Tuple[int, List[Tuple[torch.Tensor, float]]]] = []
            for s in sizes:
                pool = replay[s]
                if not pool:
                    continue
                random.shuffle(pool)
                for b in range(0, len(pool), args.batch_size):
                    batches.append((s, pool[b : b + args.batch_size]))

            random.shuffle(batches)
            total_loss = 0.0
            for _, chunk in batches:
                xs = torch.stack([item[0] for item in chunk], dim=0).to(device)
                ys = torch.tensor([item[1] for item in chunk], dtype=torch.float32, device=device)
                preds = model(xs)
                loss = F.smooth_l1_loss(preds, ys)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item())

            scheduler.step()
            last_epoch_loss = total_loss / max(1, len(batches))
            print(f"  Epoch {epoch + 1}/{args.epochs} | Loss: {last_epoch_loss:.4f}")

        win_rate = evaluate_vs_bfs(model, 9, games=args.eval_games, device=device)
        elapsed_min = (time.time() - start_ts) / 60.0
        print(
            f"  Eval vs 0-1 BFS (9x9): {win_rate:.0%} ({int(round(win_rate * args.eval_games))}/{args.eval_games}) "
            f"| Elapsed: {elapsed_min:.1f}m"
        )

        # Save whenever win rate improves (or ties with lower loss) and add snapshot to past_pool
        if win_rate > best_win_rate or (win_rate == best_win_rate and last_epoch_loss < best_loss):
            best_win_rate = win_rate
            best_loss = last_epoch_loss
            torch.save(model.state_dict(), args.ckpt)
            export_from_pytorch(args.ckpt, args.out)
            snap = copy.deepcopy(model).to(device)
            snap.eval()
            past_pool.append(snap)
            if len(past_pool) > 6:
                past_pool.pop(0)
            print(f"  [Saved new best checkpoint: win_rate={best_win_rate:.0%}, loss={best_loss:.4f}, pool={len(past_pool)}]")


if __name__ == "__main__":
    main()
