import copy
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from axis_tool import SHAPES, apply_axes, build_axis, make_axis, nest, tensor, write_new


def fixture(ttl=1., dp=1.):
    # Artificial numeric tensors only, not usable voice presets.
    return {f"style_{p}": {"dims": list(s), "type": "float32",
                            "data": nest(iter([v]*math.prod(s)), s)}
            for p, s, v in [("ttl", SHAPES["ttl"], ttl), ("dp", SHAPES["dp"], dp)]}


class TestAxes(unittest.TestCase):
    def setUp(self):
        self.base = fixture()
        self.axis = make_axis("ttl", [0.25] + [0.] * 12799, 2.)

    def test_zero(self):
        self.assertEqual(apply_axes(self.base, [(self.axis, 0)]), self.base)

    def test_raw_delta_dp_unchanged(self):
        before = copy.deepcopy(self.base)
        result = apply_axes(self.base, [(self.axis, 0.5)])
        self.assertEqual(tensor(result, "ttl")[0], 1.25)
        self.assertEqual(tensor(result, "ttl")[1:], tensor(self.base, "ttl")[1:])
        self.assertEqual(result["style_dp"], self.base["style_dp"])
        self.assertEqual(self.base, before)

    def test_signed_multiple(self):
        result = apply_axes(self.base, [(self.axis, .5), (self.axis, -.5)])
        self.assertEqual(result, self.base)

    def test_dp_only(self):
        a = make_axis("dp", [.5]+[0.] * 127)
        out = apply_axes(self.base, [(a, .5)])
        self.assertEqual(out["style_ttl"], self.base["style_ttl"])
        self.assertEqual(tensor(out, "dp")[0], 1.25)

    def test_build_pair(self):
        a = build_axis([(fixture(1), fixture(1.125)), (fixture(2), fixture(2.375))])
        self.assertEqual(a["direction"][0], .25)

    def test_wrong_size(self):
        with self.assertRaises(ValueError):
            make_axis("ttl", [1.])

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            apply_axes(self.base, [(self.axis, float("nan"))])

    def test_step_cap(self):
        with self.assertRaises(ValueError):
            apply_axes(self.base, [(self.axis, 1000)])

    def test_metadata_removed(self):
        self.base["metadata"] = {"private": "test"}
        self.assertNotIn("metadata", apply_axes(self.base, [(self.axis, 0)]))

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "out.json"
            write_new(p, self.base)
            old = p.read_bytes()
            with self.assertRaises(FileExistsError):
                write_new(p, {})
            self.assertEqual(p.read_bytes(), old)

    def test_cli_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            write_new(d/"base.json", self.base)
            write_new(d/"high.json", fixture(1.125))
            script = Path(__file__).with_name("axis_tool.py")
            subprocess.run([sys.executable, str(script), "build", "--pair",
                            str(d/"base.json"), str(d/"high.json"), "--out", str(d/"axis.json")],
                           check=True, capture_output=True)
            subprocess.run([sys.executable, str(script), "apply", "--base", str(d/"base.json"),
                            "--axis", str(d/"axis.json"), "0.5", "--out", str(d/"out.json")],
                           check=True, capture_output=True)
            import json
            self.assertEqual(tensor(json.loads((d/"out.json").read_text()), "ttl")[0], 1.0625)


if __name__ == "__main__":
    unittest.main()
