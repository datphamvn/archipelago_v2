"""Print the ancestry of a run's best program from its samples.jsonl (`parents` = programs shown in the prompt).

    .venv/bin/python -m method.lineage runs/crew_scheduling/archipelago/<timestamp>
    .venv/bin/python -m method.lineage runs/crew_scheduling/archipelago/<timestamp> --id 430

Lines marked `<- migrant` are parents produced by another island: the record descends from a migrated program.
"""
import argparse
import json
from pathlib import Path

from method.core.workflow import ancestors


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir")
    parser.add_argument("--id", type=int, default=None, help="record id (default: the best record of the run)")
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    records = [json.loads(line) for line in open(run_dir / "samples.jsonl")]
    if "parents" not in records[0]:
        raise SystemExit(f"{run_dir} was recorded before parent logging; no lineage available")
    by_id = {r["id"]: r for r in records}
    record_id = json.loads((run_dir / "summary.json").read_text())["best"]["id"] if args.id is None else args.id

    def show(r, prefix=""):
        score = "failed" if r["failed"] else f"{r['dev_score']:.4f}"
        print(f"{prefix}#{r['id']:<4} {r['operator']:<20} dev={score}")

    show(by_id[record_id])
    lineage = ancestors(records, record_id)
    crossings = 0
    for i in lineage:
        r = by_id[i]
        children = [c for c in [record_id, *lineage] if i in by_id[c]["parents"]]
        migrant = any(by_id[c].get("island") != r.get("island") for c in children)
        crossings += migrant
        show(r, prefix="  ")
        if migrant:
            print(f"        <- migrant: parent of #{', #'.join(map(str, children))} on another island")
    print(f"{len(lineage)} ancestors, {crossings} reached the line through migration")


if __name__ == "__main__":
    main()
