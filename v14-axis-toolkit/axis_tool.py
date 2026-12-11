"""V14-inspired standalone raw-axis controller. No embedded voice assets.
Based on the historical V14 exact-base/raw-addition implementation.
Python 3.10+; NumPy needed only for optional NPZ import.
"""
import argparse
import copy
import json
import math
import struct
from pathlib import Path

SHAPES = {"ttl": (1, 50, 256), "dp": (1, 8, 16)}
SCHEMA = "v14-raw-axis-1"


def finite(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ValueError("numeric value required")
    x = float(x)
    if not math.isfinite(x):
        raise ValueError("non-finite value")
    return x


def f32(x):
    try:
        return finite(struct.unpack("<f", struct.pack("<f", finite(x)))[0])
    except (OverflowError, struct.error) as exc:
        raise ValueError("float32 overflow") from exc


def flatten(data, shape):
    if not shape:
        return [finite(data)]
    if not isinstance(data, list) or len(data) != shape[0]:
        raise ValueError(f"expected nested tensor shape {shape}")
    return [v for row in data for v in flatten(row, shape[1:])]


def nest(values, shape):
    if not shape:
        return next(values)
    return [nest(values, shape[1:]) for _ in range(shape[0])]


def read_json(path):
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f, parse_constant=lambda x: (_ for _ in ()).throw(ValueError("invalid JSON constant: " + x)))


def write_new(path, data):
    # Validate/serialize before creating the output. Never overwrite.
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    with Path(path).open("x", encoding="utf-8") as f:
        f.write(payload + "\n")


def tensor(style, part):
    block = style["style_" + part]
    if tuple(block["dims"]) != SHAPES[part] or block.get("type") != "float32":
        raise ValueError("unexpected style dimensions or dtype")
    vals = flatten(block["data"], SHAPES[part])
    for x in vals:
        f32(x)
    return vals


def norm(values):
    return math.hypot(*values)


def make_axis(part, values, scale=1.0):
    if part not in SHAPES or len(values) != math.prod(SHAPES[part]):
        raise ValueError("axis size/part mismatch")
    values = [finite(x) for x in values]
    scale = finite(scale)
    if norm(values) == 0 or scale <= 0:
        raise ValueError("zero direction or nonpositive scale")
    return {"schema": SCHEMA, "part": part, "dims": list(SHAPES[part]),
            "direction": values, "scale": scale}


def validate_axis(axis):
    if axis.get("schema") != SCHEMA:
        raise ValueError("unknown axis schema")
    part = axis["part"]
    if part not in SHAPES or tuple(axis["dims"]) != SHAPES[part]:
        raise ValueError("axis dimensions mismatch")
    return make_axis(part, axis["direction"], axis["scale"])


def build_axis(pairs, part="ttl"):
    """Mean signed high-minus-low difference from user-authorized style pairs.
    This is a contrast direction, not a guaranteed semantic control.
    """
    if not pairs:
        raise ValueError("at least one low/high pair required")
    deltas = []
    for low, high in pairs:
        a, b = tensor(low, part), tensor(high, part)
        deltas.append([y - x for x, y in zip(a, b)])
    direction = [math.fsum(col) / len(deltas) for col in zip(*deltas)]
    return make_axis(part, direction)


def apply_axes(base, axes, max_relative_step=0.10):
    """Raw V14 addition: base + sum(amount * scale * direction).
    No token normalization. Inactive tensors are copied unchanged.
    The norm cap is a conservative numerical guard, not an acoustic guarantee.
    """
    limit = finite(max_relative_step)
    if not 0 < limit <= 1:
        raise ValueError("max_relative_step must be in (0, 1]")
    values = {p: tensor(base, p) for p in SHAPES}
    result = {f"style_{p}": copy.deepcopy(base[f"style_{p}"]) for p in SHAPES}
    # Strip extra metadata: it may contain personal identifiers or local paths.
    result = {k: {n: v for n, v in b.items() if n in ("data", "dims", "type")}
              for k, b in result.items()}
    steps = {p: [] for p in SHAPES}
    for raw, amount in axes:
        a = validate_axis(raw)
        amount = finite(amount)
        if amount != 0:
            steps[a["part"]].append([amount * a["scale"] * v for v in a["direction"]])
    for part, ds in steps.items():
        if not ds:
            continue
        delta = [finite(math.fsum(col)) for col in zip(*ds)]
        base_norm = norm(values[part])
        delta_norm = norm(delta)
        if not math.isfinite(delta_norm) or not math.isfinite(base_norm):
            raise ValueError("invalid norm")
        if delta_norm > limit * base_norm:
            raise ValueError(f"{part} relative step exceeds cap; reduce amount")
        if delta_norm:
            changed = [f32(x + d) for x, d in zip(values[part], delta)]
            result["style_" + part]["data"] = nest(iter(changed), SHAPES[part])
    return result


def import_npz(path, part, direction_key, scale_key=None):
    """Import only a locally held, authorized numerical axis. No pickle."""
    import numpy as np
    with np.load(path, allow_pickle=False) as bank:
        direction = np.asarray(bank[direction_key], dtype=np.float64)
        scale = float(np.asarray(bank[scale_key]).reshape(())) if scale_key else 1.0
    return make_axis(part, direction.reshape(-1).tolist(), scale)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build", help="build a local contrast axis from authorized style pairs")
    p.add_argument("--pair", nargs=2, action="append", required=True, metavar=("LOW", "HIGH"))
    p.add_argument("--part", choices=SHAPES, default="ttl")
    p.add_argument("--out", required=True)
    p = sub.add_parser("import-npz", help="import a locally authorized historical axis")
    p.add_argument("--npz", required=True)
    p.add_argument("--direction-key", required=True)
    p.add_argument("--scale-key")
    p.add_argument("--part", choices=SHAPES, default="ttl")
    p.add_argument("--out", required=True)
    p = sub.add_parser("apply", help="apply one or more raw axes to a style")
    p.add_argument("--base", required=True)
    p.add_argument("--axis", nargs=2, action="append", required=True, metavar=("FILE", "AMOUNT"))
    p.add_argument("--max-relative-step", type=float, default=0.10)
    p.add_argument("--out", required=True)
    args = parser.parse_args()
    try:
        if args.cmd == "build":
            result = build_axis([(read_json(lo), read_json(hi)) for lo, hi in args.pair], args.part)
        elif args.cmd == "import-npz":
            result = import_npz(args.npz, args.part, args.direction_key, args.scale_key)
        else:
            result = apply_axes(read_json(args.base),
                                [(read_json(p), float(a)) for p, a in args.axis],
                                args.max_relative_step)
        write_new(args.out, result)
        print("Saved:", args.out)
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError, ImportError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
