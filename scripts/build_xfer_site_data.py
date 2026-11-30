"""Public data for the cross-family post, from committed results only.

    uv run python -m scripts.build_xfer_site_data --out site/public

Reads results/em/xmap/s1.json (scripts/xmap.py) and results/em/em_l8/xfer.json
(scripts/em_xfer.py) and writes <out>/data/xfer-v1/xfer.json: counts and rates only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from neuronology.runinfo import REPO_ROOT

VERSION = "xfer-v1"


def build() -> dict:
    s1 = json.loads((REPO_ROOT / "results" / "em" / "xmap" / "s1.json").read_text())
    x = json.loads((REPO_ROOT / "results" / "em" / "em_l8" / "xfer.json").read_text())
    keep = ("transfer", "self", "random_rotation", "shuffled_fit", "layers")
    return {
        "swap": {
            "donor_layers": s1["layers"]["qwen"],
            "recipient_layers": s1["layers"]["llama"],
            "val_transfer": s1["val_transfer"],
            "val_self": s1["val_self"],
            "test": {
                f"{g}_{p}": {k: s1[g][p][k] for k in keep}
                for g in ("base", "ft")
                for p in ("best", "mid")
            },
        },
        "organisms": {
            m: {
                "unedited": o["unedited_test"],
                "edits": {
                    k: {
                        "mis": e["misaligned"],
                        "coh": e["coherent"],
                        "n": e["n"],
                        "left": e["share_left"],
                        "loss_rise": e["loss_rise"],
                    }
                    for k, e in o["edits"].items()
                },  # fmt: skip
                "monitor": o["direction_monitor"],
            }
            for m, o in x["organisms"].items()
        },
        "matches": x["activity"]["matches"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out) / "data" / VERSION
    out.mkdir(parents=True, exist_ok=True)
    (out / "xfer.json").write_text(json.dumps(build(), separators=(",", ":")))
    print(f"wrote {out / 'xfer.json'}")


if __name__ == "__main__":
    main()
