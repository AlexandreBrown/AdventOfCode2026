import argparse
from pathlib import Path

import torch

from batch_env import BatchedWorkshopEnv
from curriculum import MazeStage
from evaluation import MazeEvaluator
from forward_backward import ForwardBackwardAgent, ForwardBackwardTrainer
from solution import _q_heatmap
from training_monitor import TrainingMonitor


def parse_args():
    parser = argparse.ArgumentParser(description="Train a Forward-Backward maze baseline")
    parser.add_argument("--map", choices=("sample", "full"), default="sample")
    parser.add_argument("--expansions", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--encoder", choices=("mlp", "cnn"), default="mlp")
    parser.add_argument("--steps", type=int, default=60_000)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--latent-size", type=int, default=32)
    parser.add_argument("--view-size", type=int, default=9)
    parser.add_argument("--gamma", type=float, default=0.98)
    parser.add_argument("--mask-walls", action="store_true")
    parser.add_argument("--episode-steps", type=int, default=400)
    parser.add_argument("--eval-every", type=int, default=20_000)
    parser.add_argument("--eval-steps", type=int, default=80)
    parser.add_argument("--eval-rollouts", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("runs"))
    return parser.parse_args()


def build_evaluator(args, env, agent):
    def greedy(env, obs):
        return agent.get_action(agent.get_state(env, obs))

    def exploratory(env, obs):
        return agent.get_exploration_action(agent.get_state(env, obs))

    def value(env, obs):
        return agent.get_q_values(agent.get_state(env, obs)).max()

    def heatmap(env, view):
        return _q_heatmap(env, view, agent)

    def view(env, obs):
        return agent.encoder.visible_grid(obs)

    return MazeEvaluator(
        env, greedy, n_eval_rollouts=args.eval_rollouts, max_steps=args.eval_steps,
        max_map_side=40, compare_bfs=args.map == "sample", exploration_policy=exploratory,
        observation_view=view if args.encoder == "cnn" else None, q_values=heatmap,
        entrance_value=value,
    )


def checkpoint_writer(args, agent):
    settings = vars(args).copy()
    settings["output"] = str(args.output)

    def save(path, step, stage):
        pending = path.with_suffix(".tmp")
        torch.save(
            {"step": step, "stage": stage, "settings": settings,
             "model": agent.network.state_dict(), "task": agent.task.detach().cpu()},
            pending,
        )
        pending.replace(path)

    return save


def main():
    args = parse_args()
    stage = MazeStage(args.map, args.expansions)
    env = stage.build_env(torch.device(args.device), args.episode_steps)
    env.set_seed(args.seed)
    agent = ForwardBackwardAgent(
        env.nb_levels, args.view_size, args.encoder, env.device, args.latent_size,
        gamma=args.gamma, batch_size=args.batch_size, mask_walls=args.mask_walls,
    )
    evaluator = build_evaluator(args, env, agent)
    monitor = TrainingMonitor(
        evaluator, args.output, args.eval_every,
        save_weights=checkpoint_writer(args, agent), method="Forward-Backward",
    )
    monitor.start_stage(evaluator, stage.label)
    batch = BatchedWorkshopEnv(env, args.num_envs)
    ForwardBackwardTrainer().train(batch, args.steps, agent, monitor)


if __name__ == "__main__":
    main()
