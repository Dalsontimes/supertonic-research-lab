"""Independent numerical teaching examples; no audio, models or speaker data."""
import argparse
import json
import math


def _vector(values):
    v = tuple(float(x) for x in values)
    if not v or not all(math.isfinite(x) for x in v):
        raise ValueError("expected a nonempty finite vector")
    return v


def cosine(left, right):
    """Cosine of two nonzero finite vectors."""
    a, b = _vector(left), _vector(right)
    if len(a) != len(b):
        raise ValueError("dimension mismatch")
    na, nb = math.hypot(*a), math.hypot(*b)
    if not na or not nb or not math.isfinite(na) or not math.isfinite(nb):
        raise ValueError("invalid norm")
    return max(-1.0, min(1.0, math.fsum(x / na * (y / nb) for x, y in zip(a, b))))


def geometry_report(left, right):
    """V71-inspired: separate row directions from overall geometry."""
    a = tuple(_vector(row) for row in left)
    b = tuple(_vector(row) for row in right)
    if not a or len(a) != len(b) or len({len(row) for row in a+b}) != 1:
        raise ValueError("matrix shape mismatch")
    row_scores = [cosine(x, y) for x, y in zip(a, b)]
    return {
        "mean_row_cosine": math.fsum(row_scores) / len(row_scores),
        "flat_cosine": cosine([x for row in a for x in row],
                              [x for row in b for x in row]),
    }


def apply_direction(base, direction, amount):
    """V14-inspired: an abstract vector update, not a speech-style operation."""
    b, d = _vector(base), _vector(direction)
    amount = float(amount)
    if len(b) != len(d) or not math.isfinite(amount):
        raise ValueError("invalid direction or amount")
    if amount == 0:
        return b
    return _vector(x + amount*y for x, y in zip(b, d))


def evaluation_report(reference, candidate):
    """V4-C-inspired: separate timing and abstract quality indicators."""
    keys = ("duration_s", "clarity", "continuity", "noise")
    if set(reference) != set(keys) or set(candidate) != set(keys):
        raise ValueError("expected exactly the four evaluation fields")
    a, b = (_vector(record[k] for k in keys) for record in (reference, candidate))
    if a[0] <= 0 or b[0] <= 0 or any(not 0 <= x <= 1 for x in a[1:]+b[1:]):
        raise ValueError("positive duration and indicators in [0,1] required")
    return {
        "duration_error_s": abs(b[0]-a[0]),
        "duration_relative_error": abs(b[0]-a[0])/a[0],
        "clarity_change": b[1]-a[1],
        "continuity_change": b[2]-a[2],
        "noise_change": b[3]-a[3],
    }


def demo(which="all"):
    output = {}
    if which in ("all", "v71"):
        output["v71"] = geometry_report(((1, 0), (0, 1)), ((3, 0), (0, 1)))
    if which in ("all", "v14"):
        output["v14"] = {str(a): apply_direction((1, 0), (0, 1), a)
                         for a in (-0.5, 0, 0.5)}
    if which in ("all", "v4c"):
        output["v4c"] = evaluation_report(
            dict(duration_s=4, clarity=.7, continuity=.8, noise=.1),
            dict(duration_s=4.2, clarity=.8, continuity=.7, noise=.15),
        )
    return {"data": "invented numerical examples only", "results": output}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", choices=("all", "v71", "v14", "v4c"),
                        default="all", nargs="?")
    print(json.dumps(demo(parser.parse_args().baseline), indent=2, allow_nan=False))
