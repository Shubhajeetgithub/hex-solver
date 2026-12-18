#!/usr/bin/env python3
"""
Fast, high-Elo training for v2 (HexResNetDual: Hex-masked ResNet + Dual Avg/Max Pool).

Fixes from earlier slow run:
  1. Vectorized batch board encoding (eliminates Python r/c loops).
  2. Eliminates O(N^4) Python 2-ply BFS (uses fast 1-ply BFS for warm-start,
     then pure GPU batched 2-ply minimax for self-play: ~100x faster).
  3. Fixes 2-ply opponent reply filtering (ranks replies by 1-ply value, not center distance).
  4. Phase 1 warm-starts v2 to >= v0/v1 level in ~30s; Phase 2 runs 2-ply self-play + past_pool.

Usage:
  python scripts/train_v2.py
  python scripts/train_v2.py --iters 15 --games 200 --epochs 8
"""

import argparse
import copy
import random
import time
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

HEX_KERNEL_MASK = torch.tensor(
    [
        [0.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
        [1.0, 1.0, 0.0],
    ],
    dtype=torch.float32,
)


class HexResNetDual(nn.Module):
    """Size-agnostic Hex-masked ResNet + Dual Global Pooling (Avg + Max)."""

    def __init__(self, width: int = 8, num_blocks: int = 1):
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
        x = F.relu(F.conv2d(x, self.convs[0].weight * self.hex_mask, self.convs[0].bias, padding=0))
        res = x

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


def encode_boards_batch(boards: List[List[int]], n: int, to_move: int, device: torch.device) -> torch.Tensor:
    """Fast vectorized encoding of B boards into (B, 4, N+2, N+2) on device."""
    b_len = len(boards)
    p = n + 2
    opp = RED if to_move == GREEN else GREEN

    arr = torch.tensor(boards, dtype=torch.int8, device=device).view(b_len, n, n)
    out = torch.zeros((b_len, 4, p, p), dtype=torch.float32, device=device)

    out[:, 0, 1 : n + 1, 1 : n + 1] = (arr == to_move).float()
    out[:, 1, 1 : n + 1, 1 : n + 1] = (arr == opp).float()
    out[:, 2, 1 : n + 1, 1 : n + 1] = (arr == 0).float()
    out[:, 3, 1 : n + 1, 1 : n + 1] = 1.0

    if to_move == GREEN:
        out[:, 0, 0, 1 : n + 1] = 1.0
        out[:, 0, n + 1, 1 : n + 1] = 1.0
        out[:, 1, 1 : n + 1, 0] = 1.0
        out[:, 1, 1 : n + 1, n + 1] = 1.0
    else:
        out[:, 0, 1 : n + 1, 0] = 1.0
        out[:, 0, 1 : n + 1, n + 1] = 1.0
        out[:, 1, 0, 1 : n + 1] = 1.0
        out[:, 1, n + 1, 1 : n + 1] = 1.0

    return out


@torch.no_grad()
def fast_bfs_1ply_move(board: List[int], n: int, to_move: int, epsilon: float = 0.05) -> int:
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


@torch.no_grad()
def search_2ply_gpu(
    model: nn.Module,
    board: List[int],
    n: int,
    to_move: int,
    device: torch.device,
    top_k: int = 8,
    epsilon: float = 0.0,
) -> Tuple[int, float]:
    """Fast GPU-batched 2-ply minimax with 1-ply prior candidate selection."""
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
        # 1-ply GPU ranking for our candidates
        cand_boards = []
        for m in empty:
            b_copy = board.copy()
            b_copy[m] = to_move
            cand_boards.append(b_copy)
        x1 = encode_boards_batch(cand_boards, n, opp, device)
        vals1 = -model(x1)
        k = min(top_k, len(empty))
        top_idx = torch.topk(vals1, k=k).indices.tolist()
        candidates = [empty[i] for i in top_idx]

    # Also pre-rank opponent's best replies once via 1-ply GPU prior so 2-ply sees real threats
    opp_boards = []
    for m in empty:
        b_copy = board.copy()
        b_copy[m] = opp
        opp_boards.append(b_copy)
    x_opp = encode_boards_batch(opp_boards, n, to_move, device)
    opp_vals = -model(x_opp)
    opp_ranked_idx = torch.topk(opp_vals, k=min(top_k + 2, len(empty))).indices.tolist()
    opp_top_moves = [empty[i] for i in opp_ranked_idx]

    # Build 2-ply leaf batch
    leaf_boards: List[List[int]] = []
    leaf_counts: List[int] = []
    forced_loss: List[bool] = []

    for m1 in candidates:
        board[m1] = to_move
        rem = [m2 for m2 in opp_top_moves if m2 != m1]
        if not rem:
            rem = [i for i, v in enumerate(board) if v == 0][:top_k]

        lost = False
        cnt = 0
        for m2 in rem[:top_k]:
            board[m2] = opp
            if check_win(board, n, opp):
                lost = True
                board[m2] = 0
                break
            leaf_boards.append(board.copy())
            cnt += 1
            board[m2] = 0

        forced_loss.append(lost)
        leaf_counts.append(cnt)
        board[m1] = 0

    if leaf_boards:
        x2 = encode_boards_batch(leaf_boards, n, to_move, device)
        leaf_vals = model(x2).tolist()
    else:
        leaf_vals = []

    best_move = candidates[0]
    best_val = -2.0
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


def generate_warmstart_data(
    sizes: List[int],
    size_weights: List[float],
    num_games: int,
) -> Dict[int, List[Tuple[torch.Tensor, float]]]:
    by_size: Dict[int, List[Tuple[torch.Tensor, float]]] = {s: [] for s in sizes}
    total = 0
    for g in range(num_games):
        n = random.choices(sizes, weights=size_weights, k=1)[0]
        board = [0] * (n * n)
        to_move = GREEN
        traj: List[Tuple[torch.Tensor, float, int]] = []
        ply = 0
        while True:
            bfs_v = bfs_value_target(board, n, to_move)
            traj.append((encode_board(board, n, to_move), bfs_v, to_move))
            move = fast_bfs_1ply_move(board, n, to_move, epsilon=0.14 if ply < 4 else 0.03)
            board[move] = to_move
            ply += 1
            if check_win(board, n, to_move):
                winner = to_move
                break
            to_move = RED if to_move == GREEN else GREEN

        for st, bfs_v, pl in traj:
            outcome = 1.0 if pl == winner else -1.0
            target = 0.65 * bfs_v + 0.35 * outcome
            by_size[n].append((st, target))
            by_size[n].append((torch.flip(st, dims=[1, 2]), target))
            total += 2

        if (g + 1) % 100 == 0:
            print(f"  Warm-start games: {g + 1}/{num_games} ({total} samples)")
    return by_size


def generate_2ply_self_play(
    model: HexResNetDual,
    past_pool: List[nn.Module],
    sizes: List[int],
    size_weights: List[float],
    num_games: int,
    bfs_weight: float,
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

        if past_pool and random.random() < 0.70:
            opp_model: nn.Module = random.choice(past_pool)
            current_side = GREEN if (g % 2 == 0) else RED
        else:
            opp_model = model
            current_side = GREEN

        while True:
            bfs_v = bfs_value_target(board, n, to_move)
            state_t = encode_board(board, n, to_move)
            active = model if to_move == current_side else opp_model
            eps = 0.12 if ply < 4 else 0.02

            move, search_v = search_2ply_gpu(
                active, board, n, to_move, device=device, top_k=8, epsilon=eps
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
            rem_w = 1.0 - bfs_weight
            target = (0.55 * rem_w) * search_v + (0.45 * rem_w) * outcome + bfs_weight * bfs_v
            # 4x exact Hex symmetries: identity, rot180, transpose, transpose+rot180
            t_rot = torch.flip(state_t, dims=[1, 2])
            t_tr = state_t.transpose(1, 2).contiguous()
            t_tr_rot = torch.flip(t_tr, dims=[1, 2])
            by_size[n].append((state_t, target))
            by_size[n].append((t_rot, target))
            by_size[n].append((t_tr, target))
            by_size[n].append((t_tr_rot, target))
            total_samples += 4

        if (g + 1) % 50 == 0:
            print(f"  Self-play games: {g + 1}/{num_games} ({total_samples} samples)")

    return by_size


@torch.no_grad()
def play_match(
    model_a: nn.Module,
    model_b: Optional[nn.Module],
    n: int,
    games: int,
    device: torch.device,
) -> float:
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
            # Randomize first 2 plies so each eval game tests a distinct opening position
            if ply < 2:
                empty = [i for i, v in enumerate(board) if v == 0]
                move = random.choice(empty)
            elif to_move == a_side:
                move, _ = search_2ply_gpu(model_a, board, n, to_move, device=device, top_k=8, epsilon=0.0)
            elif model_b is not None:
                move, _ = search_2ply_gpu(model_b, board, n, to_move, device=device, top_k=8, epsilon=0.0)
            else:
                move = fast_bfs_1ply_move(board, n, to_move, epsilon=0.0)

            board[move] = to_move
            ply += 1
            if check_win(board, n, to_move):
                if to_move == a_side:
                    wins_a += 1
                break
            to_move = RED if to_move == GREEN else GREEN
    return wins_a / max(1, games)


def train_epochs(
    model: HexResNetDual,
    replay: Dict[int, List[Tuple[torch.Tensor, float]]],
    sizes: List[int],
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> float:
    model.train()
    last_loss = float("inf")
    for epoch in range(epochs):
        batches: List[Tuple[int, List[Tuple[torch.Tensor, float]]]] = []
        for s in sizes:
            pool = replay[s]
            if not pool:
                continue
            random.shuffle(pool)
            for b in range(0, len(pool), batch_size):
                batches.append((s, pool[b : b + batch_size]))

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
        print(f"  Epoch {epoch + 1}/{epochs} | Loss: {last_loss:.4f}")
    return last_loss


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast v2 HexResNetDual training")
    parser.add_argument("--warmstart-games", type=int, default=400)
    parser.add_argument("--warmstart-epochs", type=int, default=12)
    parser.add_argument("--games", type=int, default=200, help="2-ply self-play games per iteration")
    parser.add_argument("--iters", type=int, default=12, help="Self-play iterations")
    parser.add_argument("--epochs", type=int, default=8, help="SGD epochs per iteration")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--eval-games", type=int, default=20)
    parser.add_argument("--v1-ckpt", type=Path, default=Path("public/models/v1_fcn_ckpt.pt"))
    parser.add_argument("--ckpt", type=Path, default=Path("public/models/v2_resnet_ckpt.pt"))
    parser.add_argument("--out", type=Path, default=Path("public/models/v2_resnet.bin"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training v2 HexResNetDual on {device}")

    sizes = [9, 10, 11]
    size_weights = [0.60, 0.20, 0.20]

    v1_model: Optional[HexFCN] = None
    if args.v1_ckpt.exists():
        try:
            v1_model = HexFCN(channels=(16, 16, 16, 16, 8)).to(device)
            v1_model.load_state_dict(torch.load(args.v1_ckpt, map_location=device, weights_only=True))
            v1_model.eval()
            print(f"Loaded v1 opponent: {args.v1_ckpt}")
        except Exception as exc:
            print(f"Skipping v1 opponent ({exc})")
            v1_model = None

    model = HexResNetDual(width=8, num_blocks=1).to(device)
    model.mask_weights()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_epochs = args.warmstart_epochs + args.iters * args.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=8e-5)

    replay: Dict[int, List[Tuple[torch.Tensor, float]]] = {s: [] for s in sizes}
    past_pool: List[nn.Module] = []
    if v1_model is not None:
        past_pool.append(v1_model)

    args.ckpt.parent.mkdir(parents=True, exist_ok=True)
    start_ts = time.time()

    # Phase 1: Fast Warm-Start
    print(f"\n=== Phase 1: Warm-Start ({args.warmstart_games} fast BFS games, {args.warmstart_epochs} epochs) ===")
    ws_data = generate_warmstart_data(sizes, size_weights, args.warmstart_games)
    for s in sizes:
        replay[s].extend(ws_data[s])
    last_loss = train_epochs(
        model, replay, sizes, optimizer, scheduler, args.warmstart_epochs, args.batch_size, device
    )

    wr_v0 = play_match(model, None, n=9, games=args.eval_games, device=device)
    wr_v1 = play_match(model, v1_model, n=9, games=args.eval_games, device=device) if v1_model else wr_v0
    best_score = 0.5 * wr_v0 + 0.5 * wr_v1
    best_loss = last_loss
    torch.save(model.state_dict(), args.ckpt)
    export_resnet_bin(model, args.out)
    snap = copy.deepcopy(model).to(device)
    snap.eval()
    past_pool.append(snap)
    print(f"  Warm-Start Eval | vs v0: {wr_v0:.0%} | vs v1: {wr_v1:.0%} | Elapsed: {(time.time() - start_ts) / 60:.1f}m")

    # Phase 2: Fast 2-Ply GPU Self-Play + Past-Weights Pool
    for it in range(args.iters):
        bfs_weight = max(0.0, 0.15 * (1.0 - it / max(1, args.iters - 1)))
        print(
            f"\n=== Phase 2 Iter {it + 1}/{args.iters} "
            f"(past_pool={len(past_pool)}, bfs_w={bfs_weight:.2f}, lr={scheduler.get_last_lr()[0]:.5f}) ==="
        )
        new_by_size = generate_2ply_self_play(
            model, past_pool, sizes, size_weights, args.games, bfs_weight, device
        )
        for s in sizes:
            replay[s].extend(new_by_size[s])
            if len(replay[s]) > 80000:
                replay[s] = replay[s][-80000:]

        last_loss = train_epochs(
            model, replay, sizes, optimizer, scheduler, args.epochs, args.batch_size, device
        )
        wr_v0 = play_match(model, None, n=9, games=args.eval_games, device=device)
        wr_v1 = play_match(model, v1_model, n=9, games=args.eval_games, device=device) if v1_model else wr_v0
        combined = 0.5 * wr_v0 + 0.5 * wr_v1
        print(
            f"  2-ply Eval | vs v0: {wr_v0:.0%} | vs v1: {wr_v1:.0%} | Elapsed: {(time.time() - start_ts) / 60:.1f}m"
        )

        if combined >= best_score or last_loss < best_loss:
            best_score = max(best_score, combined)
            best_loss = min(best_loss, last_loss)
            torch.save(model.state_dict(), args.ckpt)
            export_resnet_bin(model, args.out)
            snap = copy.deepcopy(model).to(device)
            snap.eval()
            past_pool.append(snap)
            if len(past_pool) > 7:
                past_pool.pop(1)  # keep v1 at index 0, cycle recent v2 snapshots
            print(f"  [Saved v2: score={combined:.0%}, loss={last_loss:.4f}, pool={len(past_pool)}]")


if __name__ == "__main__":
    main()
