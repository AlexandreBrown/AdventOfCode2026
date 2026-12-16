# Advent of Code 2026

## Day 12 report

**[Open the interactive report](https://alexandrebrown.github.io/AdventOfCode2026/)** for the methods, benchmark plots, maze explorer, and demo replay. To view it offline, open the [report HTML](day12/report.html) in a browser.

Run the original demo maze and the tests from the repository root.

```sh
uv run python day12/recursive_options.py --map demo --expansions 1 --output /tmp/day12-demo-policy.json
uv run python day12/tests.py
```

To reproduce the benchmark, get the example and your own input from [Advent of Code 2026 Day 12](https://adventofcode.com/2026/day/12). Save them locally as `day12/small_test_input.txt` and `day12/puzzle_input.txt`. Then run these commands from the repository root.

```sh
uv run python day12/recursive_options.py --map full --expansions 8 --output day12/artifacts/full-policy.json
uv run python day12/render_policy_social.py day12/artifacts/full-policy.json --output day12/artifacts/full-maze.mp4
uv run python day12/tests.py
```

The input files, saved full-maze policy, and videos that show puzzle layouts are local files. The report includes a synthetic maze for the shareable explorer.
