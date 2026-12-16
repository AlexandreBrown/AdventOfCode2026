"""Publish the two Forward–Backward comparisons after every full run finishes."""

import argparse
import csv
from html import escape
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


def result_table(final, starts, minutes):
    title = "Standard FB at evaluation" if starts == "entrance" else "FB trained from more starting tiles"
    data = [row for row in final if row["exploration"] == starts]
    head = "".join(f"<th scope=\"col\">{side} × {side}</th>" for side in SIDE.values())
    rows = []
    for inference, label in (("global", "One z for the maze"), ("regional", "One z per column band")):
        cells = []
        for width in SIDE:
            group = [r for r in data if r["inference"] == inference and int(r["width"]) == width]
            if len(group) != 5 or len({r["seed"] for r in group}) != 5:
                raise ValueError(f"Expected five seeds for {starts}, {inference}, {width}")
            exits = sum(r["reached_exit"] == "True" for r in group)
            progress = median(int(r["furthest_column"]) for r in group)
            best = max(int(r["furthest_column"]) for r in group)
            cls = "pass" if exits else "fail"
            cells.append(f'<td class="{cls}" title="Furthest east {best:,} tiles">'
                         f'{exits}/5<span class="moves">{progress:,} tiles east</span></td>')
        rows.append(f'<tr><th scope="row">{label}</th>{"".join(cells)}</tr>')
    description = (f"After {minutes} minutes of training, we tested both task vectors on each saved model. "
                   "Each cell shows exits out of five runs and median tiles reached eastward.")
    return (f'<h3>{escape(title)} after {minutes} minutes</h3>\n  <p class="small">{description}</p>\n'
            f'  <div class="scroll"><table class="matrix" aria-label="{escape(title)}">'
            f'<thead><tr><th scope="col">Task vector</th>{head}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>\n'
            '  <p class="small"><a href="artifacts/regional-fb.csv">All FB training results (CSV)</a></p>')


def replace_results(html, starts, results):
    marker = f"fb-full-{starts}"
    pattern = rf"(<!-- {marker} -->).*?(<!-- /{marker} -->)"
    updated, count = re.subn(pattern, lambda m: f"{m[1]}\n  {results}\n  {m[2]}", html, flags=re.S)
    if count != 1:
        raise ValueError(f"Expected one report block for {starts}")
    return updated


def publish(root, report, output):
    duration, rows = read_results(root)
    final = [row for row in rows if float(row["checkpoint_s"]) == duration]
    html = report.read_text(encoding="utf-8")
    for starts in ("entrance", "coverage"):
        html = replace_results(html, starts, result_table(final, starts, duration // 60))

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
    parser.add_argument("--report", type=Path, default=here / "report.html")
    parser.add_argument("--csv", type=Path, default=here / "artifacts" / "regional-fb.csv")
    args = parser.parse_args()
    publish(args.runs, args.report, args.csv)


if __name__ == "__main__":
    main()
