#!/usr/bin/env python3
"""
Train v2 (HexResNetDual: Hex-masked ResNet + Dual Avg/Max Pooling) using
2-ply batched search self-play + past-weights opponent pool, targeting 1500+ Elo.

Usage (in your PyTorch environment):
  python scripts/train_v2.py
  python scripts/train_v2.py --iters 12 --games 250 --epochs 10
"""

import argparse
import copy
import math
import random
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from export_weights import ARCH_HEX_RESNET_DUAL, pack_fcn_weights
from train_fcn import (
    GREEN,
    RED,
    HexFCN,
    bfs_value_target,
    check_win,
    encode_board,
    shortest_path_dist,
)

# 7-tap Hex mask inside a 3x3 conv kernel: zeroes out (-1,-1) and (+1,+1)
HEX_KERNEL_MASK = torch.tensor(
    [
        [0.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
        [1.0, 1.0, 0.0],
    ],
    dtype=torch.float32,
)


class HexResNetDual(nn.Module):
    """
    Size-agnostic Hex-masked ResNet + Dual Global Pooling (Avg + Max).
    Matches ArchId::HEX_RESNET_DUAL (arch_id=2) in engine/evaluator.hpp.
    """

    def __init__(self, width: int = 24, num_blocks: int = 3):
        super().__init__()
        self.width = width
        self.num_blocks = num_blocks
        convs = [nn.Conv2d(4, width, kernel_size=3, padding=0, bias=True)]
        for _ in range(num_blocks * 2):
            convs.append(nn.Conv2d(width, width, kernel_size=3, padding=0, bias=True))
        self.convs = nn.ModuleList(convs)
        self.head = nn.Linear(width * 2, 1, bias=True)
        self.register_buffer("hex_mask", HEX_KERNEL_MASK.view(1, 1, 3, 3))

    def mask_weights(self) -> None:
        with torch.no_grad():
            for conv in self.convs:
                conv.weight.mul_(self.hex_mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Stem
        x = F.relu(F.conv2d(x, self.convs[0].weight * self.hex_mask, self.convs[0].bias, padding=0))
        res = x

        # Residual blocks
        for b in range(self.num_blocks):
            c1 = self.convs[1 + b * 2]
            c2 = self.convs[2 + b * 2]
            out = F.pad(x, (1, 1, 1, 1), value=0.0)
            out = F.relu(F.conv2d(out, c1.weight * self.hex_mask, c1.bias, padding=0))
            out = F.pad(out, (1, 1, 1, 1), value=0.0)
            out = F.conv2d(out, c2.weight * self.hex_mask, c2.bias, padding=0)
            x = F.relu(out + res)
            res = x

        avg_pool = x.mean(dim=(-2, -1))
        max_pool = x.amax(dim=(-2, -1))
        feat = torch.cat([avg_pool, max_pool], dim=-1)
        return torch.tanh(self.head(feat)).squeeze(-1)


def export_resnet_bin(model: HexResNetDual, output_path: Path) -> None:
    model.mask_weights()
    conv_layers = []
    for conv in model.convs:
        w = conv.weight.detach().cpu().float().contiguous().numpy().tobytes()
        b = conv.bias.detach().cpu().float().contiguous().numpy().tobytes()
        conv_layers.append((conv.in_channels, conv.out_channels, w, b))
    head_w = model.head.weight.detach().cpu().float().reshape(-1).contiguous().numpy().tobytes()
    head_b = float(model.head.bias.detach().cpu().float().reshape(-1)[0].item())

    blob = pack_fcn_weights(conv_layers, head_w, head_b, arch_id=ARCH_HEX_RESNET_DUAL)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(blob)


@torch.no_grad()
def search_2ply_move(
    model: Optional[nn.Module],
    board: List[int],
    n: int,
    to_move: int,
    device: torch.device,
    top_k: int = 12,
    epsilon: float = 0.0,
) -> Tuple[int, float]:
    """
    2-ply minimax with top-K candidate filtering.
    If model is None, uses 0-1 BFS potential as the leaf evaluator.
    Returns (best_move, minimax_value_in_[-1, 1]).
    """
    empty = [i for i, v in enumerate(board) if v == 0]
    if len(empty) == 1:
        return empty[0], 0.0
    if epsilon > 0.0 and random.random() < epsilon:
        m = random.choice(empty)
        return m, bfs_value_target(board, n, to_move)

    opp = RED if to_move == GREEN else GREEN

    # 1-ply immediate win
    for m in empty:
        board[m] = to_move
        won = check_win(board, n, to_move)
        board[m] = 0
        if won:
            return m, 1.0

    # 1-ply forced block
    threats = []
    for m in empty:
        board[m] = opp
        opp_won = check_win(board, n, opp)
        board[m] = 0
        if opp_won:
            threats.append(m)
    if len(threats) == 1:
        candidates = threats
    else:
        # Rank candidates via 1-ply prior
        if model is None:
            scored = []
            for m in empty:
                board[m] = to_move
                v = -bfs_value_target(board, n, opp)
                board[m] = 0
                scored.append((v, m))
            scored.sort(reverse=True)
            candidates = [m for _, m in scored[:top_k]]
        else:
            batch1 = []
            for m in empty:
                board[m] = to_move
                batch1.append(encode_board(board, n, opp))
                board[m] = 0
            vals1 = -model(torch.stack(batch1, dim=0).to(device))
            k = min(top_k, len(empty))
            top_idx = torch.topk(vals1, k=k).indices.tolist()
            candidates = [empty[i] for i in top_idx]

    # 2-ply minimax over candidates
    best_move = candidates[0]
    best_val = -2.0

    if model is None:
        for m1 in candidates:
            board[m1] = to_move
            rem = [i for i, v in enumerate(board) if v == 0]
            if not rem:
                v = 0.0
            else:
                # Opponent picks move minimizing our score
                opp_scored = []
                for m2 in rem:
                    board[m2] = opp
                    if check_win(board, n, opp):
                        opp_scored.append(-1.0)
                        board[m2] = 0
                        break
                    opp_scored.append(bfs_value_target(board, n, to_move))
                    board[m2] = 0
                v = min(opp_scored)
            board[m1] = 0
            if v > best_val:
                best_val = v
                best_move = m1
        return best_move, best_val

    # Batched 2-ply GPU evaluation
    all_leaf_tensors = []
    leaf_counts = []
    forced_loss = []

    for m1 in candidates:
        board[m1] = to_move
        rem = [i for i, v in enumerate(board) if v == 0]
        # Filter opponent replies by center/neighbor proximity + BFS if many
        if len(rem) > top_k:
            center = (n - 1) * 0.5
            rem.sort(key=lambda idx: ((idx // n - center) ** 2 + (idx % n - center) ** 2))
            rem = rem[:top_k]

        lost = False
        cnt = 0
        for m2 in rem:
            board[m2] = opp
            if check_win(board, n, opp):
                lost = True
                board[m2] = 0
                break
            all_leaf_tensors.append(encode_board(board, n, to_move))
            cnt += 1
            board[m2] = 0

        forced_loss.append(lost)
        leaf_counts.append(cnt)
        board[m1] = 0

    if all_leaf_tensors:
        leaf_vals = model(torch.stack(all_leaf_tensors, dim=0).to(device)).tolist()
    else:
        leaf_vals = []

    offset = 0
    for idx_c, m1 in enumerate(candidates):
        cnt = leaf_counts[idx_c]
        if forced_loss[idx_c]:
            v = -1.0
        elif cnt == 0:
            v = 0.0
        else:
            v = min(leaf_vals[offset : offset + cnt])
        offset += cnt
        if v > best_val:
            best_val = v
            best_move = m1

    return best_move, best_val


def generate_self_play(
    model: HexResNetDual,
    past_pool: List[HexResNetDual],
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
        traj: List[Tuple[torch.Tensor, float, float, int]] = []
        ply = 0

        if past_pool and random.random() < 0.65:
            opp_model: Optional[nn.Module] = random.choice(past_pool)
            current_side = GREEN if (g % 2 == 0) else RED
        else:
            opp_model = model
            current_side = GREEN

        while True:
            bfs_v = bfs_value_target(board, n, to_move)
            state_t = encode_board(board, n, to_move)

            active_model = model if to_move == current_side else opp_model
            use_m = random.random() < use_model_prob
            eps = 0.12 if ply < 4 else 0.02

            move, search_v = search_2ply_move(
                active_model if use_m else None,
                board,
                n,
                to_move,
                device=device,
                top_k=10,
                epsilon=eps,
            )
            traj.append((state_t, search_v, bfs_v, to_move))

            board[move] = to_move
            ply += 1
            if check_win(board, n, to_move):
                winner = to_move
                break
            to_move = RED if to_move == GREEN else GREEN

        for state_t, search_v, bfs_v, player in traj:
            outcome = 1.0 if player == winner else -1.0
            target = 0.50 * search_v + 0.30 * outcome + 0.20 * bfs_v
            by_size[n].append((state_t, target))
            by_size[n].append((torch.flip(state_t, dims=[1, 2]), target))
            total_samples += 2

        if (g + 1) % 25 == 0:
            print(f"  Generated {g + 1}/{num_games} games ({total_samples} samples)")

    return by_size


@torch.no_grad()
def play_match(
    model_a: Optional[nn.Module],
    model_b: Optional[nn.Module],
    n: int,
    games: int,
    device: torch.device,
) -> float:
    if model_a is not None:
        model_a.eval()
    if model_b is not None:
        model_b.eval()

    wins_a = 0
    for g in range(games):
        a_side = GREEN if g % 2 == 0 else RED
        board = [0] * (n * n)
        to_move = GREEN
        ply = 0
        while True:
            active = model_a if to_move == a_side else model_b
            # Small random opening tie-break on ply 0 only to avoid identical games
            eps = 0.0 if ply > 0 else 0.05
            move, _ = search_2ply_move(active, board, n, to_move, device=device, top_k=10, epsilon=eps)
            board[move] = to_move
            ply += 1
            if check_win(board, n, to_move):
                if to_move == a_side:
                    wins_a += 1
                break
            to_move = RED if to_move == GREEN else GREEN
    return wins_a / max(1, games)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train v2 HexResNetDual via 2-ply search self-play")
    parser.add_argument("--games", type=int, default=200, help="Self-play games per iteration")
    parser.add_argument("--iters", type=int, default=12, help="Self-play + train iterations")
    parser.add_argument("--epochs", type=int, default=10, help="SGD epochs per iteration")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--eval-games", type=int, default=16)
    parser.add_argument("--v1-ckpt", type=Path, default=Path("public/models/v1_fcn_ckpt.pt"))
    parser.add_argument("--ckpt", type=Path, default=Path("public/models/v2_resnet_ckpt.pt"))
    parser.add_argument("--out", type=Path, default=Path("public/models/v2_resnet.bin"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training v2 HexResNetDual on {device} (iters={args.iters}, games/iter={args.games})")

    v1_model: Optional[HexFCN] = None
    if args.v1_ckpt.exists():
        try:
            v1_model = HexFCN(channels=(16, 16, 16, 16, 8)).to(device)
            v1_model.load_state_dict(torch.load(args.v1_ckpt, map_location=device, weights_only=True))
            v1_model.eval()
            print(f"Loaded v1 opponent checkpoint: {args.v1_ckpt}")
        except Exception as exc:
            print(f"Skipping v1 opponent ({exc})")
            v1_model = None

    sizes = [9, 10, 11]
    size_weights = [0.60, 0.20, 0.20]

    model = HexResNetDual(width=24, num_blocks=3).to(device)
    model.mask_weights()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.iters * args.epochs, eta_min=8e-5
    )

    replay: Dict[int, List[Tuple[torch.Tensor, float]]] = {s: [] for s in sizes}
    past_pool: List[HexResNetDual] = []
    best_score = -1.0
    best_loss = float("inf")

    args.ckpt.parent.mkdir(parents=True, exist_ok=True)
    start_ts = time.time()

    for it in range(args.iters):
        use_model_prob = min(0.85, 0.20 + 0.15 * it)
        print(
            f"\n=== Iteration {it + 1}/{args.iters} "
            f"(model_policy={use_model_prob:.0%}, past_pool={len(past_pool)}, lr={scheduler.get_last_lr()[0]:.5f}) ==="
        )
        new_by_size = generate_self_play(
            model, past_pool, sizes, size_weights, args.games, use_model_prob, device
        )

        for s in sizes:
            replay[s].extend(new_by_size[s])
            if len(replay[s]) > 80000:
                replay[s] = replay[s][-80000:]

        model.train()
        last_loss = float("inf")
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
                model.mask_weights()
                total_loss += float(loss.item())

            scheduler.step()
            last_loss = total_loss / max(1, len(batches))
            print(f"  Epoch {epoch + 1}/{args.epochs} | Loss: {last_loss:.4f}")

        wr_v0 = play_match(model, None, n=9, games=args.eval_games, device=device)
        wr_v1 = play_match(model, v1_model, n=9, games=args.eval_games, device=device) if v1_model else wr_v0
        combined = 0.5 * wr_v0 + 0.5 * wr_v1
        elapsed_min = (time.time() - start_ts) / 60.0
        print(
            f"  2-ply Eval | vs v0: {wr_v0:.0%} | vs v1: {wr_v1:.0%} | Elapsed: {elapsed_min:.1f}m"
        )

        if combined > best_score or (combined == best_score and last_loss < best_loss):
            best_score = combined
            best_loss = last_loss
            torch.save(model.state_dict(), args.ckpt)
            export_resnet_bin(model, args.out)
            snap = copy.deepcopy(model).to(device)
            snap.eval()
            past_pool.append(snap)
            if len(past_pool) > 6:
                past_pool.pop(0)
            print(f"  [Saved new best v2: score={best_score:.0%}, loss={best_loss:.4f}, pool={len(past_pool)}]")


if __name__ == "__main__":
    main()
