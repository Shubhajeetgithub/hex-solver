#!/usr/bin/env python3
"""
Download the KataGomo Hex_20250131 release model (.bin.gz) and distill its
evaluations into our WASM-fast HexResNetDual (.bin) format.

Why distillation?
  KataGomo's Hex_20250131 release uses a b28c512nbt KataGo network (~150MB+),
  which is too large/slow for single-threaded browser WASM Alpha-Beta search.
  This script queries KataGomo (via GTP `kata-raw-nn`) on 9x9/10x10/11x11 Hex
  positions to build a teacher dataset, then trains HexResNetDual and exports
  public/models/v2_resnet.bin.

Usage:
  1. Download Hex_20250131 model only:
       python scripts/distill_katagomo.py --download-only

  2. Generate teacher data using KataGomo binary + train & export:
       python scripts/distill_katagomo.py \
         --katagomo-bin path/to/katago.exe \
         --katagomo-cfg path/to/gtp_hex.cfg \
         --positions 20000 --epochs 25

  3. Train & export from an existing teacher dataset (.jsonl):
       python scripts/distill_katagomo.py --dataset models_cache/katagomo_evals.jsonl
"""

import argparse
import json
import random
import subprocess
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from train_fcn import GREEN, RED, bfs_value_target, check_win, encode_board
from train_v2 import HexResNetDual, export_resnet_bin

RELEASE_API_URL = "https://api.github.com/repos/hzyhhzy/KataGomo/releases/tags/Hex_20250131"
FALLBACK_ASSET_URL = "https://github.com/hzyhhzy/KataGomo/releases/download/Hex_20250131/hex3_27x_b28.bin.gz"

COLS = "ABCDEFGHJKLMNOPQRSTUVWXYZ"


def download_hex_20250131(cache_dir: Path, preferred_name: str = "hex3_27x_b28.bin.gz") -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    target_path = cache_dir / preferred_name
    if target_path.exists() and target_path.stat().st_size > 1_000_000:
        print(f"Using cached KataGomo model: {target_path}")
        return target_path

    download_url = FALLBACK_ASSET_URL
    asset_name = preferred_name

    try:
        req = urllib.request.Request(
            RELEASE_API_URL,
            headers={"Accept": "application/vnd.github+json", "User-Agent": "hex-solver-distill"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            release = json.loads(resp.read().decode("utf-8"))
        assets = release.get("assets", [])
        chosen = next((a for a in assets if a.get("name") == preferred_name), None)
        if chosen is None:
            chosen = next((a for a in assets if str(a.get("name", "")).endswith(".bin.gz")), None)
        if chosen:
            download_url = chosen["browser_download_url"]
            asset_name = chosen["name"]
            target_path = cache_dir / asset_name
    except Exception as exc:
        print(f"Warning: GitHub API lookup failed ({exc}); using fallback URL.")

    if target_path.exists() and target_path.stat().st_size > 1_000_000:
        print(f"Using cached KataGomo model: {target_path}")
        return target_path

    print(f"Downloading {asset_name} from {download_url} ...")
    urllib.request.urlretrieve(download_url, target_path)
    print(f"Downloaded -> {target_path} ({target_path.stat().st_size / (1024 * 1024):.1f} MB)")
    return target_path


def find_engine_exe(bin_dir: Path) -> Optional[Path]:
    """Finds the headless KataGomo/HexGo engine binary (skipping GUI wrappers like QLizzie.exe)."""
    for pattern in ("*hexgo19*.exe", "*hexgo27*.exe", "*hexgo35*.exe", "*katago*.exe"):
        found = next(bin_dir.rglob(pattern), None)
        if found is not None:
            return found
    for exe in bin_dir.rglob("*.exe"):
        if "lizzie" not in exe.name.lower():
            return exe
    return None


def ensure_katagomo_bin(cache_dir: Path) -> Optional[Path]:
    """Looks for a cached engine .exe or downloads a Windows release from hzyhhzy's KataGomo/KataGo repos."""
    bin_dir = cache_dir / "katagomo_bin"
    if bin_dir.exists():
        found = find_engine_exe(bin_dir)
        if found is not None:
            return found

    bin_dir.mkdir(parents=True, exist_ok=True)
    repos = [
        "hzyhhzy/KataGomo",
        "hzyhhzy/KataGomo_fork",
        "hzyhhzy/KataGo",
    ]
    win_asset = None
    for repo in repos:
        try:
            req = urllib.request.Request(
                f"https://api.github.com/repos/{repo}/releases?per_page=15",
                headers={"Accept": "application/vnd.github+json", "User-Agent": "hex-solver-distill"},
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                releases = json.loads(resp.read().decode("utf-8"))
        except Exception:
            continue

        for rel in releases:
            for asset in rel.get("assets", []):
                name = str(asset.get("name", "")).lower()
                if name.endswith(".zip") and not name.endswith(".bin.gz"):
                    if any(k in name for k in ("win", "cuda", "trt", "eigen", "opencl", "hex", "katago")):
                        win_asset = asset
                        break
            if win_asset:
                break
        if win_asset:
            break

    if not win_asset:
        return None

    zip_path = bin_dir / win_asset["name"]
    print(f"Downloading KataGomo binary {win_asset['name']} ...")
    urllib.request.urlretrieve(win_asset["browser_download_url"], zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(bin_dir)
    return find_engine_exe(bin_dir)


def idx_to_gtp(idx: int, n: int) -> str:
    """Maps (r, c) on an N x N Hex board to HexGo's doubled GTP coordinates."""
    r, c = divmod(idx, n)
    x_go = 1 + 2 * c + r
    y_go = 2 * n - 2 * r
    col_str = COLS[x_go] if x_go < len(COLS) else f"A{COLS[x_go - len(COLS)]}"
    return f"{col_str}{y_go}"


class KataGomoTeacher:
    """Minimal GTP wrapper around KataGomo/KataHex for querying `kata-raw-nn`."""

    def __init__(self, bin_path: Path, model_path: Path, cfg_path: Optional[Path]):
        cmd = [str(bin_path), "gtp", "-model", str(model_path)]
        if cfg_path is not None:
            cmd.extend(["-config", str(cfg_path)])
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )

    def _send(self, command: str) -> List[str]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(command.strip() + "\n")
        self.proc.stdin.flush()
        lines: List[str] = []
        while True:
            line = self.proc.stdout.readline()
            if not line:
                break
            line = line.rstrip("\r\n")
            if line == "" and lines:
                break
            if line:
                lines.append(line)
        return lines

    def reset_board(self, n: int) -> None:
        self._send(f"boardsize {n}")
        self._send("clear_board")

    def play_move(self, idx: int, n: int, player: int) -> bool:
        color = "B" if player == GREEN else "W"
        resp = self._send(f"play {color} {idx_to_gtp(idx, n)}")
        return any(line.startswith("=") for line in resp)

    def raw_nn_eval(self, n: int, to_move: int) -> Tuple[Optional[float], Optional[List[float]]]:
        resp = self._send("kata-raw-nn 0")
        p_white: Optional[float] = None
        policy_vals: List[float] = []
        in_policy = False

        for line in resp:
            if line.startswith("whiteWin "):
                try:
                    p_white = float(line.split()[1])
                except (IndexError, ValueError):
                    pass
            elif line == "policy":
                in_policy = True
                continue
            elif in_policy:
                if line.startswith("policyPass") or line.startswith("whiteOwnership"):
                    in_policy = False
                else:
                    for tok in line.split():
                        try:
                            policy_vals.append(float(tok))
                        except ValueError:
                            pass

        if p_white is None:
            return None, None
        p_me = (1.0 - p_white) if to_move == GREEN else p_white
        val = max(-1.0, min(1.0, 2.0 * p_me - 1.0))
        if len(policy_vals) != n * n:
            return val, None
        return val, policy_vals

    def eval_position(self, board: List[int], n: int, to_move: int) -> Optional[float]:
        self.reset_board(n)
        for idx, v in enumerate(board):
            if v == GREEN or v == RED:
                self.play_move(idx, n, v)
        val, _ = self.raw_nn_eval(n, to_move)
        return val

    def close(self) -> None:
        try:
            self._send("quit")
        except Exception:
            pass
        self.proc.terminate()


def generate_katagomo_dataset(
    teacher: KataGomoTeacher,
    out_jsonl: Path,
    num_positions: int,
    sizes: Tuple[int, ...] = (9,),
) -> None:
    """Plays policy-guided self-play games via KataGomo `kata-raw-nn 0` and records evaluations."""
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out_jsonl.open("w", encoding="utf-8") as f:
        while written < num_positions:
            n = random.choice(sizes)
            board = [0] * (n * n)
            to_move = GREEN
            teacher.reset_board(n)
            ply = 0

            while written < num_positions:
                val, policy = teacher.raw_nn_eval(n, to_move)
                if val is not None:
                    rec = {"n": n, "to_move": to_move, "board": board.copy(), "value": val}
                    f.write(json.dumps(rec) + "\n")
                    written += 1
                    if written % 500 == 0:
                        print(f"  Labeled {written}/{num_positions} positions via KataGomo")
                    if written >= num_positions:
                        break

                empty = [i for i, v in enumerate(board) if v == 0]
                if not empty:
                    break

                # Sample from KataGomo's policy with strong opening diversity so dataset has balanced positions
                if policy is not None and random.random() > (0.28 if ply < 8 else 0.08):
                    temp = 2.2 if ply < 8 else 0.8
                    weights = [max(0.0, policy[i]) ** (1.0 / temp) for i in empty]
                    total_w = sum(weights)
                    if total_w > 0.0:
                        move = random.choices(empty, weights=weights, k=1)[0]
                    else:
                        move = random.choice(empty)
                else:
                    move = random.choice(empty)

                board[move] = to_move
                if not teacher.play_move(move, n, to_move):
                    break
                ply += 1
                if check_win(board, n, to_move):
                    break
                to_move = RED if to_move == GREEN else GREEN

    print(f"Saved {written} KataGomo teacher positions -> {out_jsonl}")


def train_from_dataset(
    dataset_path: Path,
    ckpt_path: Path,
    out_bin_path: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    resume: bool = False,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    by_size: Dict[int, List[Tuple[torch.Tensor, float]]] = {}

    with dataset_path.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            n = int(rec["n"])
            to_move = int(rec["to_move"])
            board = rec["board"]
            raw_val = float(rec["value"])
            # Blend KataGomo opening/midgame eval with exact 0-1 BFS endgame connectivity
            bfs_val = bfs_value_target(board, n, to_move)
            val = 0.55 * raw_val + 0.45 * bfs_val
            st = encode_board(board, n, to_move)
            t_rot = torch.flip(st, dims=[1, 2])
            t_tr = st.transpose(1, 2).contiguous()
            t_tr_rot = torch.flip(t_tr, dims=[1, 2])
            by_size.setdefault(n, []).extend([
                (st, val),
                (t_rot, val),
                (t_tr, val),
                (t_tr_rot, val),
            ])

    model = HexResNetDual(width=8, num_blocks=1).to(device)
    if resume and ckpt_path.exists():
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        print(f"Resumed from existing checkpoint: {ckpt_path}")
    model.mask_weights()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=5e-5)

    for epoch in range(epochs):
        batches = []
        for s, pool in by_size.items():
            pos = [item for item in pool if item[1] >= 0.0]
            neg = [item for item in pool if item[1] < 0.0]
            if pos and neg:
                target_each = min(len(pos), max(len(neg), len(pos) // 2))
                balanced = random.sample(pos, min(target_each, len(pos))) + random.choices(neg, k=target_each)
            else:
                balanced = list(pool)
            random.shuffle(balanced)
            for b in range(0, len(balanced), batch_size):
                batches.append((s, balanced[b : b + batch_size]))
        random.shuffle(batches)

        model.train()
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
        print(f"  Epoch {epoch + 1}/{epochs} | KataGomo Distill Loss: {total_loss / max(1, len(batches)):.4f}")

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_path)
    export_resnet_bin(model, out_bin_path)
    print(f"Exported KataGomo-distilled weights -> {out_bin_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Distill KataGomo Hex_20250131 into HexResNetDual .bin")
    parser.add_argument("--cache-dir", type=Path, default=Path("models_cache"))
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--katagomo-bin", type=Path, default=None, help="Path to KataGomo katago.exe")
    parser.add_argument("--katagomo-cfg", type=Path, default=None, help="Optional GTP config path")
    parser.add_argument("--auto-download-bin", action="store_true", help="Auto-download Windows katago.exe from KataGomo releases")
    parser.add_argument("--positions", type=int, default=20000)
    parser.add_argument("--dataset", type=Path, default=Path("models_cache/katagomo_evals.jsonl"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--resume", action="store_true", help="Resume from existing --ckpt instead of training fresh")
    parser.add_argument("--ckpt", type=Path, default=Path("public/models/v2_resnet_ckpt.pt"))
    parser.add_argument("--out", type=Path, default=Path("public/models/v2_resnet.bin"))
    args = parser.parse_args()

    model_path = download_hex_20250131(args.cache_dir)
    if args.download_only:
        return

    katagomo_bin = args.katagomo_bin
    if katagomo_bin is not None and not katagomo_bin.exists():
        raise SystemExit(
            f"KataGomo binary not found at: {katagomo_bin}\n"
            "Pass your actual katago.exe path, or run with --auto-download-bin to fetch it into models_cache/katagomo_bin/."
        )

    if katagomo_bin is None and args.auto_download_bin:
        katagomo_bin = ensure_katagomo_bin(args.cache_dir)
        if katagomo_bin is None:
            raise SystemExit("Could not find a Windows katago.exe asset in hzyhhzy/KataGomo releases.")
        print(f"Using KataGomo binary: {katagomo_bin}")

    katagomo_cfg = args.katagomo_cfg
    if katagomo_cfg is not None and not katagomo_cfg.exists():
        raise SystemExit(f"KataGomo config not found at: {katagomo_cfg}")
    if katagomo_cfg is None and katagomo_bin is not None:
        sibling_cfg = katagomo_bin.parent / "engine.cfg"
        if sibling_cfg.exists():
            katagomo_cfg = sibling_cfg
            print(f"Using KataGomo config: {katagomo_cfg}")

    if katagomo_bin is not None:
        teacher = KataGomoTeacher(katagomo_bin, model_path, katagomo_cfg)
        try:
            generate_katagomo_dataset(teacher, args.dataset, args.positions)
        finally:
            teacher.close()

    if not args.dataset.exists():
        raise SystemExit(
            f"Dataset {args.dataset} not found. Pass --katagomo-bin path/to/katago to generate it."
        )

    train_from_dataset(args.dataset, args.ckpt, args.out, args.epochs, args.batch_size, args.lr, resume=args.resume)


if __name__ == "__main__":
    main()
