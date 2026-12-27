"""Agreement between the bench keys and a blind second annotation of column roles.

    python scripts/role_agreement.py [--second docs/annotations/roles-second.json]

The second annotation labels every column of the fresh 2026 tables from a profile of the raw
values (type, distinct count, empty share and a few examples), without the key. The report
gives raw agreement, Cohen's kappa and Gwet's AC1 on the primary role, the same on columns
neither annotator dropped, and lenient agreement against every role the key accepts, each
with a 95% interval over resampled tables (see src/savant/agreement.py).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from savant.agreement import agreement  # noqa: E402
from savant.clean import clean  # noqa: E402
from savant.realbench import FRESH, SPECS, read_raw  # noqa: E402


def profiles() -> list[dict]:
    """What the second annotator sees for each fresh table, and nothing from the key."""
    out = []
    for s in SPECS:
        if not (s.published and s.published >= FRESH):
            continue
        raw = read_raw(s)
        df, _ = clean(raw, drop_duplicates=False)
        cols = []
        for c in raw.columns:
            x = df[c] if c in df.columns else raw[c]
            ex = raw[c].drop_nulls().unique(maintain_order=True).head(6).to_list()
            cols.append(
                {
                    "column": c,
                    "type": str(x.dtype),
                    "distinct": x.n_unique(),
                    "rows": df.height,
                    "empty_share": round(x.null_count() / max(1, df.height), 3),
                    "examples": [str(e)[:60] for e in ex],
                }
            )
        out.append({"table": s.id, "rows": df.height, "columns": cols})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--second", default="docs/annotations/roles-second.json")
    ap.add_argument("--out", default="results/role-agreement.json")
    ap.add_argument("--write-profiles", metavar="PATH", help="write the annotator's profiles")
    a = ap.parse_args()
    if a.write_profiles:
        Path(a.write_profiles).write_text(json.dumps(profiles(), indent=1))
        return
    second = json.loads(Path(a.second).read_text())
    key = {s.id: s.roles for s in SPECS if s.id in second}
    report = {"second": a.second, "all": agreement(key, second)}
    report["per_table"] = {t: agreement({t: key[t]}, {t: second[t]}, reps=0) for t in key}
    Path(a.out).write_text(json.dumps(report, indent=1))
    r = report["all"]
    print(
        f"{r['n']} columns on {r['tables']} tables. raw {r['raw']} kappa {r['kappa']} "
        f"AC1 {r['ac1']} lenient {r['lenient']}. Kept columns {r['kept']}"
    )


if __name__ == "__main__":
    main()
