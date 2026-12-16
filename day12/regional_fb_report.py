"""Publish the two Forward–Backward comparisons after every full run finishes."""

import argparse
import csv
import json
from pathlib import Path
import re
from statistics import median

from benchmark_report import SIDE


def read_results(root):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    duration = manifest["training_seconds"]
    rows = []
    for maze, depth, seed, starts in manifest["jobs"]:
        path = root / f"{maze}-{depth}-{starts}-{seed}" / "metrics.csv"
        with path.open(newline="", encoding="utf-8") as stream:
            run = list(csv.DictReader(stream))
        final = [row for row in run if float(row["checkpoint_s"]) == duration]
        if sorted(row["inference"] for row in final) != ["global", "regional"]:
            raise ValueError(f"{path} needs a final evaluation with both task vectors")
        for row in run:
            row["eastward_progress_pct"] = 100 * int(row["furthest_column"]) / (int(row["width"]) - 1)
        rows.extend(run)
    return duration, rows


def result_table(final, minutes):
    title = f"FB ablation results after {minutes} minutes"
    head = "".join(f'<th scope="col">{side} × {side}</th>' for side in SIDE.values())
    rows = []
    for starts, label in (("entrance", "West starts"), ("coverage", "Mixed starts")):
        for inference in ("global", "regional"):
            cells = []
            for width in SIDE:
                group = [row for row in final if row["exploration"] == starts
                         and row["inference"] == inference and int(row["width"]) == width]
                if len(group) != 5 or len({row["seed"] for row in group}) != 5:
                    raise ValueError(f"Expected five seeds for {starts}, {inference}, {width}")
                exits = sum(row["reached_exit"] == "True" for row in group)
                columns = [int(row["furthest_column"]) for row in group]
                css = "pass" if exits else "fail"
                cells.append(f'<td class="{css}" title="Furthest east {max(columns):,} tiles">'
                             f'{exits}/5<span class="moves">{median(columns):,} tiles east</span></td>')
            rows.append(f'<tr><th scope="row">{label} · {inference}</th>{"".join(cells)}</tr>')
    return (
        f'<h3>{title}</h3>\n'
        '  <p class="small">Each cell shows exits out of five seeds and the median number of tiles reached eastward.</p>\n'
        '  <div class="scroll"><table class="matrix" aria-label="Forward–Backward ablation results '
        f'after {minutes} minutes"><thead><tr><th scope="col">Setting</th>{head}</tr></thead>'
        f'<tbody id="fb-ablation-results">{"".join(rows)}</tbody></table></div>'
    )


def publish(root, report, output):
    duration, rows = read_results(root)
    final = [row for row in rows if float(row["checkpoint_s"]) == duration]
    html = report.read_text(encoding="utf-8")
    table = result_table(final, duration // 60)
    pattern = r"(<!-- fb-ablation -->).*?(<!-- /fb-ablation -->)"
    html, count = re.subn(pattern, lambda match: f"{match[1]}\n  {table}\n  {match[2]}", html, flags=re.S)
    if count != 1:
        raise ValueError("Expected one FB ablation section")

    pending = output.with_suffix(".csv.tmp")
    with pending.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(output)
    pending_report = report.with_suffix(".fb.html.tmp")
    pending_report.write_text(html, encoding="utf-8")
    pending_report.replace(report)


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--report", type=Path, default=here.parent / "index.html")
    parser.add_argument("--csv", type=Path, default=here / "artifacts" / "regional-fb.csv")
    args = parser.parse_args()
    publish(args.runs, args.report, args.csv)


if __name__ == "__main__":
    main()
