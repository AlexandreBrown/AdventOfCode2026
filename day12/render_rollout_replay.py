"""Render a greedy rollout from a saved benchmark checkpoint."""

import argparse
import csv
import json
from pathlib import Path

from matplotlib import colormaps
from matplotlib.animation import FFMpegWriter
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from matplotlib.figure import Figure
import numpy as np
import torch

from benchmark_report import LABELS, SIDE
from curriculum import MazeStage
from greedy_evaluation import build_checkpoint_agent, checkpoint_policy, greedy_episode
from maze_rendering import ACTION_NAMES, MazeMap
from render_fb_failure import BACKGROUND, CHOICE, FLOOR, LOOP, MUTED, ROUTE, TEXT, WALL


def timeline(episode):
    last = episode.result["eval_steps"]
    if episode.result["reached_exit"]:
        return list(range(max(0, last - 55), last + 1))
    visible = len(episode.actions)
    lead = range(min(55, visible) + 1)
    first_new_max = episode.furthest.index(episode.furthest[-1])
    approach = range(max(0, first_new_max - 10), min(visible, first_new_max + 15) + 1)
    ending = range(max(0, last - 10), last + 1)
    return sorted(set(lead) | set(approach) | set(ending))


@torch.inference_mode()
def values_for_crop(env, agent, method, crop):
    """Evaluate each visible floor tile as if the agent were standing there."""
    rr, cc = np.meshgrid(crop.rows, crop.cols, indexing="ij")
    floor = crop.floor.astype(bool)
    result = np.full(floor.shape, np.nan)
    if method == "tabular":
        result[floor] = [float(agent.q_values(int(r) * env.max_grid_size + int(c)).max())
                         for r, c in zip(rr[floor], cc[floor], strict=True)]
        return result

    coords = torch.as_tensor(np.stack([rr[floor], cc[floor]], axis=-1), device=env.device)
    positions = env.compute_local_pos_from_global_pos(coords)
    obs = env._observe(positions, env._get_mundane_room_id(positions))
    model = agent.manager if method == "hrl" else agent
    state = model.get_state(env, obs)
    if method == "ppo":
        values = model.get_values(state)
    else:
        q = model.get_q_values(state)
        if method == "hrl" and agent.mask_doorways:
            masks = torch.stack([agent.next_action_mask(env, item) for item in obs])
            mask = masks | ~masks.any(dim=-1, keepdim=True)
            q = q.masked_fill(~mask, -torch.inf)
        values = q.max(dim=-1).values
    result[floor] = values.reshape(-1).cpu().numpy()
    return result


def input_patch(env, encoder, row, col):
    coord = torch.tensor([row, col], device=env.device)
    position = env.compute_local_pos_from_global_pos(coord)
    obs = env._observe(position, env._get_mundane_room_id(position))
    tiles = encoder.visible_grid(obs, env).cpu().numpy()
    offset = int(encoder.offsets[0])
    return (col + offset - .5, row + offset - .5), tiles


def render(env, episode, agent, method, seed, checkpoint, output, route_overview=False):
    base_method = method.removesuffix("-curriculum")
    width, last = env.max_grid_size, episode.result["eval_steps"]
    success = episode.result["reached_exit"]
    side = SIDE[width]
    encoder = getattr(agent, "encoder", None)
    frames = timeline(episode)
    map_view = MazeMap(env, 13 if route_overview else 17)
    camera, heatmaps = {}, {}
    for step in frames:
        position = episode.position(step)
        crop = map_view.camera(position)
        key = (int(crop.rows[0]), int(crop.cols[0]))
        if key not in heatmaps:
            heatmaps[key] = values_for_crop(env, agent, base_method, crop)
        camera[step] = crop, heatmaps[key]
    values = np.concatenate([values[np.isfinite(values)] for values in heatmaps.values()])
    low, high = float(values.min()), float(values.max())
    if low == high:
        low, high = low - 1, high + 1
    fig = Figure(figsize=(12, 7.5), dpi=100, facecolor=BACKGROUND)
    FigureCanvasAgg(fig)
    fig.text(.06, .924, f"{side} × {side} MAZE  /  SEED {seed}  /  {checkpoint:g} s CHECKPOINT",
             color=ROUTE, size=12, weight="bold")
    fig.text(.06, .855, LABELS[method], color=TEXT, size=27, weight="bold")
    overview = fig.add_axes([.055, .27, .33, .51])
    local = fig.add_axes([.42, .27, .32, .51], facecolor=BACKGROUND)
    overview_title = "Entire maze" if width <= 125 else "Entrance region"
    if route_overview:
        overview_title = "Route overview"
    panels = [(overview, overview_title), (local, "Local map")]
    if encoder is not None:
        network_view = fig.add_axes([.805, .395, .155, .275], facecolor=BACKGROUND)
        patch_title = "Door chooser input" if base_method == "hrl" else "Agent input patch"
        panels.append((network_view, patch_title))
    for ax, title in panels:
        ax.set_title(title, loc="left", color=TEXT, size=13, weight="bold")
        ax.set(xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set_color("#58708a")

    r0 = episode.positions[0][0]
    rows = np.arange(max(0, r0 - 62), min(width, r0 + 63))
    cols = np.arange(min(125, width))
    layout = np.zeros((len(rows), len(cols))) if route_overview else map_view.open_tiles(rows, cols)
    overview.imshow(layout, vmin=0, vmax=1, cmap=ListedColormap(["#172a3d", "#7d98ae"]),
                    extent=(-.5, cols[-1]+.5, rows[-1]+.5, rows[0]-.5), interpolation="nearest")
    if width <= 125:
        overview.plot(width-1, r0, marker="D", ms=7, color="#70e3a9")
    local_map = local.imshow(np.zeros((17, 17)), vmin=0, vmax=1, cmap=ListedColormap([WALL, FLOOR]),
                             interpolation="nearest")
    trail = [ax.plot([], [], color=ROUTE, lw=2.5)[0] for ax in (overview, local)]
    dots = [ax.plot([], [], "o", ms=7, color=CHOICE, markeredgecolor=BACKGROUND)[0] for ax in (overview, local)]
    status = fig.text(.06, .16, "", color=TEXT, size=18, weight="bold")
    detail = fig.text(.06, .09, "", color=MUTED, size=12)
    current_value = fig.text(.95, .16, "", ha="right", color=TEXT, size=12)
    palette = colormaps["viridis"].copy()
    palette.set_bad((0, 0, 0, 0))
    heat = local.imshow(np.zeros((17, 17)), cmap=palette, norm=Normalize(low, high),
                        interpolation="nearest", zorder=1)
    bar_ax = fig.add_axes([.751, .319, .010, .405])
    bar = fig.colorbar(heat, cax=bar_ax, ticks=MaxNLocator(5), format="%.3g")
    bar.ax.tick_params(colors=MUTED, labelsize=9)
    bar.outline.set_edgecolor("#58708a")
    label, meaning = {
        "ppo": (r"$V(s)$", "Critic value at each tile"),
        "hrl": (r"$\max_d Q(s,d)$", "Highest Q across door choices"),
    }.get(base_method, (r"$\max_a Q(s,a)$", "Highest Q across moves"))
    bar.ax.set_title(label, color=TEXT, fontsize=9, loc="left", pad=9)
    fig.text(.58, .236, meaning, ha="center", color=MUTED, size=11)

    if encoder is not None:
        patch = Rectangle((0, 0), encoder.view_size, encoder.view_size, fill=False,
                          edgecolor=CHOICE, linewidth=1.6, zorder=5)
        local.add_patch(patch)
        size = encoder.view_size
        raw = network_view.imshow(np.zeros((size, size)), vmin=0, vmax=1,
                                  cmap=ListedColormap([WALL, FLOOR]), interpolation="nearest")
        network_view.plot(size // 2, size // 2, "o", ms=6, color=CHOICE, markeredgecolor=BACKGROUND)
        for spine in network_view.spines.values():
            spine.set_color(CHOICE)
        fig.text(.882, .372, f"{size} × {size} tiles", ha="center", color=MUTED, size=10)
        if base_method == "hrl":
            fig.text(.882, .341, "Read when choosing a door", ha="center", color=MUTED, size=9)
        fig.text(.58, .201, "□  Input patch location", ha="center", color=CHOICE, size=10)
    for line in trail:
        line.set_zorder(3)
    for dot in dots:
        dot.set_zorder(6)

    def frame(step, previous):
        row, col = episode.position(step)
        crop, value_grid = camera[step]
        extent = (crop.cols[0] - .5, crop.cols[-1] + .5, crop.rows[-1] + .5, crop.rows[0] - .5)
        local_map.set_data(crop.floor)
        local_map.set_extent(extent)
        heat.set_data(value_grid)
        heat.set_extent(extent)
        # Keep the entire input outline visible when the patch extends beyond the maze.
        radius = map_view.max_side / 2
        local.set(xlim=(col - radius, col + radius), ylim=(row + radius, row - radius))
        if encoder is not None:
            bounds, tiles = input_patch(env, encoder, row, col)
            patch.set_xy(bounds)
            raw.set_data(tiles)
        ys, xs = zip(*episode.positions[:step + 1], strict=True)
        for line, dot in zip(trail, dots, strict=True):
            line.set_data(xs, ys)
            dot.set_data([col], [row])
        if step == last:
            status.set_text("✓ Exit reached" if success else "✕ Exit unreached")
            status.set_color("#70e3a9" if success else LOOP)
            current_value.set_text("")
        else:
            blocked = episode.position(step + 1) == (row, col)
            action = ACTION_NAMES[episode.action(step + 1)]
            status.set_text(f"Next move  {action}" + (" · blocked" if blocked else ""))
            status.set_color(LOOP if blocked else TEXT)
            score = value_grid[row - crop.rows[0], col - crop.cols[0]]
            if base_method == "ppo":
                current_value.set_text(f"Critic V(s) = {score:.3g}")
            elif base_method == "hrl":
                current_value.set_text(f"Best door Q if chosen here = {score:.3g}")
            else:
                current_value.set_text(f"Chosen move  Q(s, {action}) = {score:.3g}")
        skip = "  /  Sampled playback" if step > previous + 1 else ""
        percent = 100 * episode.furthest_at(step) / (width - 1)
        detail.set_text(f"Move {step:,} / {last:,}  ·  Eastward progress {percent:.4g}%{skip}")

    writer = FFMpegWriter(fps=12, codec="libx264",
                          extra_args=["-threads", "2", "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    with writer.saving(fig, output, fig.dpi):
        previous = 0
        for step in frames:
            frame(step, previous)
            hold = 36 if step == last else 15 if step == frames[0] else 4 if success else 5
            for _ in range(hold):
                writer.grab_frame(facecolor=BACKGROUND)
            previous = step
    frame(frames[0], frames[0])
    fig.savefig(output.with_suffix(".png"), dpi=fig.dpi, facecolor=BACKGROUND)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep", type=Path)
    parser.add_argument("method")
    parser.add_argument("width", type=int)
    parser.add_argument("seed", type=int)
    parser.add_argument("seconds", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--evaluations", type=Path)
    parser.add_argument("--route-overview", action="store_true", help="Show the route with a cropped local map")
    args = parser.parse_args()
    torch.set_num_threads(1)
    jobs = json.loads((args.sweep / "manifest.json").read_text())["jobs"]
    job = next(j for j in jobs if (j["method"], j["width"], j["seed"]) == (args.method, args.width, args.seed))
    relative = job.get("run_dir", f"{args.method}/{args.width}/{args.seed}")
    folder = args.sweep / relative
    evaluation = (args.evaluations or args.sweep) / relative
    with (evaluation / "checkpoints.csv").open(encoding="utf-8", newline="") as stream:
        record = next(row for row in csv.DictReader(stream) if int(row["checkpoint_s"]) == args.seconds)
    checkpoint = torch.load(folder / record["checkpoint"] / "weights.pt",
                            map_location=job["device"], weights_only=True)
    env = MazeStage(job["maze"], job["expansions"]).build_env(job["device"], None)
    base_method = args.method.removesuffix("-curriculum")
    agent = build_checkpoint_agent(env, checkpoint, base_method)
    policy = checkpoint_policy(agent, base_method)
    episode = greedy_episode(env, policy, int(record["eval_budget"]))
    keys = ("reached_exit", "eval_steps", "furthest_column", "wall_hits", "cycle_length")
    if any(str(episode.result[key] if episode.result[key] is not None else "") != record[key] for key in keys):
        raise ValueError("Replay does not match the saved evaluation")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    render(env, episode, agent, args.method, args.seed, args.seconds, args.output, args.route_overview)
    print(f"Verified {args.method} rollout ({record['eval_steps']} moves)")


if __name__ == "__main__":
    main()
