#!/usr/bin/env python3
"""
Reference script to export a size-agnostic PyTorch Fully Convolutional Network (FCN)
into the binary .bin format consumed by engine/evaluator.hpp.

Binary Format (little-endian):
  Header (32 bytes):
    magic         : uint32 = 0x48455857 ("HEXW")
    version       : uint32 = 1
    arch_id       : uint32 = 1 (FCN_3X3_GAP)
    num_layers    : uint32 = L
    quantization  : uint32 = 0 (float32)
    payload_bytes : uint32 = total byte length of payload
    reserved0     : uint32 = 0
    reserved1     : uint32 = 0

  Payload:
    For each conv layer l in 0..L-1:
      in_channels  : uint32
      out_channels : uint32
      weights      : float32[out_c * in_c * 3 * 3] (row-major: oc, ic, kr, kc)
      bias         : float32[out_c]
    Value head (after Global Average Pooling over N x N):
      head_weights : float32[last_out_c]
      head_bias    : float32[1]
"""

import argparse
import struct
from pathlib import Path
from typing import List, Tuple

WEIGHT_MAGIC = 0x48455857
WEIGHT_VERSION = 1
ARCH_FCN_3X3_GAP = 1
ARCH_HEX_RESNET_DUAL = 2
QUANT_FLOAT32 = 0


def pack_fcn_weights(
    conv_layers: List[Tuple[int, int, bytes, bytes]],
    head_weights_bytes: bytes,
    head_bias_float: float,
    arch_id: int = ARCH_FCN_3X3_GAP,
) -> bytes:
    """Packs conv layers and GAP/Dual linear head into the HEXW binary format."""
    payload = bytearray()
    for in_c, out_c, w_bytes, b_bytes in conv_layers:
        expected_w = out_c * in_c * 9 * 4
        expected_b = out_c * 4
        if len(w_bytes) != expected_w:
            raise ValueError(f"Weight byte mismatch: got {len(w_bytes)}, expected {expected_w}")
        if len(b_bytes) != expected_b:
            raise ValueError(f"Bias byte mismatch: got {len(b_bytes)}, expected {expected_b}")
        payload.extend(struct.pack("<II", in_c, out_c))
        payload.extend(w_bytes)
        payload.extend(b_bytes)

    payload.extend(head_weights_bytes)
    payload.extend(struct.pack("<f", head_bias_float))

    header = struct.pack(
        "<IIIIIIII",
        WEIGHT_MAGIC,
        WEIGHT_VERSION,
        arch_id,
        len(conv_layers),
        QUANT_FLOAT32,
        len(payload),
        0,
        0,
    )
    return bytes(header) + bytes(payload)


def export_from_pytorch(checkpoint_path: Path, output_path: Path) -> None:
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise SystemExit("PyTorch is required to export .pt checkpoints: pip install torch") from exc

    class HexFCN(nn.Module):
        """Reference size-agnostic FCN matching engine/evaluator.hpp."""

        def __init__(self, channels: Tuple[int, ...] = (32, 32, 16)):
            super().__init__()
            layers = []
            in_c = 4
            for out_c in channels:
                layers.append(nn.Conv2d(in_c, out_c, kernel_size=3, padding=0, bias=True))
                in_c = out_c
            self.convs = nn.ModuleList(layers)
            self.head = nn.Linear(in_c, 1, bias=True)

        def forward(self, x):
            # x: (B, 4, N+2, N+2) border-padded board
            for i, conv in enumerate(self.convs):
                x = conv(x)
                if i + 1 < len(self.convs):
                    x = torch.relu(x)
                    x = torch.nn.functional.pad(x, (1, 1, 1, 1), value=0.0)
            gap = x.mean(dim=(-2, -1))
            return torch.tanh(self.head(gap))

    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    # Infer conv layers named convs.0.weight, convs.0.bias, ...
    conv_layers = []
    idx = 0
    while f"convs.{idx}.weight" in state:
        w = state[f"convs.{idx}.weight"].detach().cpu().float().contiguous()
        b = state[f"convs.{idx}.bias"].detach().cpu().float().contiguous()
        out_c, in_c, kh, kw = w.shape
        if (kh, kw) != (3, 3):
            raise ValueError(f"Expected 3x3 kernel at layer {idx}, got {kh}x{kw}")
        conv_layers.append((in_c, out_c, w.numpy().tobytes(), b.numpy().tobytes()))
        idx += 1

    if not conv_layers:
        raise ValueError("No convs.<idx>.weight keys found in checkpoint.")

    head_w = state["head.weight"].detach().cpu().float().reshape(-1).contiguous().numpy().tobytes()
    head_b = float(state["head.bias"].detach().cpu().float().reshape(-1)[0].item())

    blob = pack_fcn_weights(conv_layers, head_w, head_b)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(blob)
    print(f"Exported {len(conv_layers)}-layer FCN ({len(blob)} bytes) -> {output_path}")


def export_demo_weights(output_path: Path) -> None:
    """Generates a valid 3-layer (4->16->16->8) FCN .bin with deterministic Hex-aware priors."""
    import math
    import random

    rng = random.Random(2026)
    channels = [(4, 16), (16, 16), (16, 8)]
    conv_layers = []
    for in_c, out_c in channels:
        scale = math.sqrt(2.0 / (in_c * 9))
        w_floats = [rng.gauss(0.0, scale) for _ in range(out_c * in_c * 9)]
        b_floats = [0.0] * out_c
        w_bytes = struct.pack(f"<{len(w_floats)}f", *w_floats)
        b_bytes = struct.pack(f"<{len(b_floats)}f", *b_floats)
        conv_layers.append((in_c, out_c, w_bytes, b_bytes))

    last_c = channels[-1][1]
    head_floats = [rng.gauss(0.0, math.sqrt(1.0 / last_c)) for _ in range(last_c)]
    head_w = struct.pack(f"<{last_c}f", *head_floats)
    blob = pack_fcn_weights(conv_layers, head_w, 0.0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(blob)
    print(f"Generated demo {len(conv_layers)}-layer FCN ({len(blob)} bytes) -> {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Hex FCN PyTorch weights to .bin")
    parser.add_argument(
        "--init-demo",
        action="store_true",
        help="Generate a valid untrained demo .bin at the output path (no .pt checkpoint needed)",
    )
    parser.add_argument("paths", nargs="+", type=Path, help="[checkpoint.pt] output.bin")
    args = parser.parse_args()

    if args.init_demo:
        if len(args.paths) != 1:
            parser.error("--init-demo expects a single argument: output.bin")
        export_demo_weights(args.paths[0])
    else:
        if len(args.paths) != 2:
            parser.error("Expected two arguments: checkpoint.pt output.bin")
        export_from_pytorch(args.paths[0], args.paths[1])


if __name__ == "__main__":
    main()
