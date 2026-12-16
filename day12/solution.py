import argparse
from pathlib import Path

import torch
from tensordict import TensorDict

from batch_env import BatchedWorkshopEnv
from curriculum import parse_stages
from dqn import DQNAgent, DQNTrainer
from evaluation import MazeEvaluator, TabularMazeEvaluator
from hierarchical_rl import DoorwayAgent, DoorwayTrainer
from ppo import PPOAgent, PPOTrainer
from tabular_rl import EpsilonGreedyQLearningAgent, TabularStreamingQLearningTrainer
from training_monitor import TrainingMonitor


def _parse_args():
    parser = argparse.ArgumentParser(description="Train and evaluate a Day 12 agent")
    parser.add_argument("--method", choices=("tabular", "dqn", "ppo", "hrl"), default="tabular")
    parser.add_argument("--map", choices=("sample", "full"), default="sample")
    parser.add_argument("--expansions", type=int)
    parser.add_argument("--curriculum", help="Increasing stages, for example sample:0,sample:1,full:0")
    parser.add_argument("--eval-difficulties", help="Extra evaluation stages, for example sample:0,full:8")
    parser.add_argument("--encoder", choices=("mlp", "cnn", "transformer", "lstm"), default="mlp")
    parser.add_argument("--view-size", type=int, default=9, help="Width of the agent's local input")
    parser.add_argument("--view-mode", choices=("room", "neighborhood", "multiscale"), default="room")
    parser.add_argument("--context-stride", type=int, default=3)
    parser.add_argument("--optimizer", choices=("adam", "adamw", "muon"), default="adam")
    parser.add_argument("--muon-lr", type=float)
    parser.add_argument("--progress-weight", type=float, default=1.0)
    parser.add_argument("--step-penalty", type=float, default=-0.25)
    parser.add_argument("--mask-doorways", action="store_true")
    parser.add_argument("--learn-entrances", action="store_true")
    parser.add_argument("--num-envs", type=int, default=4, help="Parallel slots for DQN and PPO")
    parser.add_argument("--steps", type=int, help="Training transitions per curriculum stage")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--entropy-weight", type=float, default=0.01)
    parser.add_argument("--rollout-steps", type=int, default=32)
    parser.add_argument("--minibatch-size", type=int)
    parser.add_argument("--replay-capacity", type=int)
    parser.add_argument("--target-update-interval", type=int, default=100)
    parser.add_argument("--final-epsilon", type=float, default=0.10)
    parser.add_argument("--episode-steps", type=int)
    parser.add_argument("--stall-steps", type=int, help="Cut off an episode after this many steps without eastward progress")
    parser.add_argument("--eval-every", type=int, default=3_000)
    parser.add_argument("--eval-rollouts", type=int)
    parser.add_argument("--eval-steps", type=int)
    parser.add_argument("--map-view", type=int, default=64, help="Maximum rendered maze width")
    parser.add_argument("--no-bfs", action="store_true")
    parser.add_argument("--metrics-only", action="store_true", help="Save evaluation metrics and skip rollout media")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("runs"))
    parser.add_argument("--smoke", action="store_true", help="Use short training and video budgets")
    args = parser.parse_args()

    if args.expansions is None:
        args.expansions = 8 if args.map == "full" else 0
    if args.steps is None:
        args.steps = 64 if args.smoke else 12_000
    if args.episode_steps is None:
        args.episode_steps = 16 if args.smoke else 200
    if args.eval_rollouts is None:
        args.eval_rollouts = 2 if args.smoke else 5
    if args.eval_steps is None:
        args.eval_steps = 10 if args.smoke else 120
    counts = (args.steps, args.episode_steps, args.eval_rollouts, args.eval_steps,
              args.eval_every, args.num_envs, args.view_size, args.map_view)
    if min(counts) < 1:
        parser.error("Step budgets, view sizes, and environment and rollout counts must be positive")
    if args.stall_steps is not None and args.stall_steps < 1:
        parser.error("The stall cutoff must be positive")
    if not 0 < args.gamma <= 1 or not 0 <= args.final_epsilon <= 0.75:
        parser.error("Gamma must be in (0, 1] and final epsilon in [0, 0.75]")
    if args.learning_rate is not None and args.learning_rate <= 0:
        parser.error("Learning rate must be positive")
    if args.method in ("ppo", "tabular") and args.optimizer != "adam":
        parser.error("Optimizer selection is available for DQN and HRL")

    try:
        stages = parse_stages(args.curriculum or str(args.expansions), args.map)
        eval_stages = parse_stages(args.eval_difficulties, args.map) if args.eval_difficulties else []
    except ValueError as error:
        parser.error(str(error))
    if args.method == "tabular" and (len(stages) > 1 or any(stage != stages[0] for stage in eval_stages)):
        parser.error("Use DQN, PPO, or HRL to share a policy across mazes")
    if args.curriculum:
        eval_stages = list(dict.fromkeys(stages + eval_stages))
    return args, stages, eval_stages


def _build_agent(args, env, max_levels):
    if args.method == "tabular":
        return EpsilonGreedyQLearningAgent(
            observation_space=env.max_grid_size**2,
            action_space=4,
            device=env.device,
            exploration_epsilon=0.75,
            step_size=0.90,
            gamma=args.gamma,
        )
    if args.method == "ppo":
        return PPOAgent(
            max_levels, args.view_size, args.encoder, env.device,
            learning_rate=args.learning_rate or 0.0003,
            gamma=args.gamma, entropy_weight=args.entropy_weight,
            minibatch_size=args.minibatch_size or 64,
            view_mode=args.view_mode, context_stride=args.context_stride,
        )

    agent = DQNAgent(
        max_levels,
        args.view_size,
        args.encoder,
        env.device,
        learning_rate=args.learning_rate or 0.001,
        gamma=args.gamma, final_epsilon=args.final_epsilon,
        epsilon_decay_steps=max(1, int(args.steps * 0.8)),
        replay_capacity=args.replay_capacity or (512 if args.smoke else 16_384),
        batch_size=args.minibatch_size or (2 if args.smoke else 32),
        target_update_interval=args.target_update_interval,
        view_mode=args.view_mode, context_stride=args.context_stride,
        optimizer=args.optimizer, muon_lr=args.muon_lr,
    )
    if args.method == "hrl":
        return DoorwayAgent(agent, args.mask_doorways, args.learn_entrances)
    return agent


def _q_heatmap(env, view, agent):
    rows = torch.as_tensor(view.rows, device=env.device)
    cols = torch.as_tensor(view.cols, device=env.device)
    row_grid, col_grid = torch.meshgrid(rows, cols, indexing="ij")
    coords = torch.stack((row_grid.flatten(), col_grid.flatten()), dim=1)
    positions = env.compute_local_pos_from_global_pos(coords)
    room_ids = env._get_mundane_room_id(positions)
    obs = TensorDict(
        {"agent_pos": positions, "local_room": env.rooms_instance[room_ids]},
        batch_size=[len(coords)],
        device=env.device,
    )
    with torch.inference_mode():
        state = agent.get_state(env, obs)
        values = agent.get_q_values(state).amax(dim=-1)
    return values.reshape(row_grid.shape).cpu().numpy()


def _evaluator(args, stage, env, agent):
    compare_bfs = stage.maze == "sample" and not args.no_bfs
    if args.method == "tabular":
        return TabularMazeEvaluator(
            env, agent, n_eval_rollouts=args.eval_rollouts, max_steps=args.eval_steps,
            max_map_side=args.map_view, compare_bfs=compare_bfs, stall_steps=args.stall_steps,
        )

    def greedy(env, obs):
        return agent.get_action(agent.get_state(env, obs))

    def exploratory(env, obs):
        return agent.get_exploration_action(agent.get_state(env, obs))

    def observation_view(env, obs):
        state = agent.encoder.encode(obs, env)
        if "context_grid" in state:
            separator = torch.zeros_like(state["grid"][:, :1])
            return torch.cat((state["grid"], separator, state["context_grid"]), dim=-1)
        return state["grid"]

    q_agent = agent.manager if args.method == "hrl" else agent

    def q_values(env, view):
        return _q_heatmap(env, view, q_agent)

    def entrance_value(env, obs):
        if args.method == "hrl":
            score = agent.entrance_score(env, obs)
            if score is not None:
                return score
        state = q_agent.get_state(env, obs)
        if args.method == "ppo":
            return q_agent.get_values(state)
        return q_agent.get_q_values(state).max()

    if args.method == "hrl":
        greedy = agent.policy()
        exploratory = agent.policy(explore=True)

    return MazeEvaluator(
        env, greedy, n_eval_rollouts=args.eval_rollouts, max_steps=args.eval_steps,
        max_map_side=args.map_view, compare_bfs=compare_bfs,
        exploration_policy=exploratory,
        observation_view=observation_view if args.encoder == "cnn" or args.view_mode != "room" else None,
        q_values=q_values if args.method in ("dqn", "hrl") else None,
        entrance_value=entrance_value, stall_steps=args.stall_steps,
    )


def _train_stage(args, env, agent, monitor, offset):
    if args.method == "tabular":
        trainer = TabularStreamingQLearningTrainer()
        return trainer.train(
            env, args.steps, agent, final_step_size=0.25,
            final_exploration_epsilon=args.final_epsilon, monitor=monitor,
            anneal_steps=getattr(args, "tabular_anneal_steps", None),
        )
    if args.method == "hrl":
        trainer = DoorwayTrainer()
        return trainer.train(env, args.steps, agent, monitor, offset)

    batched_env = BatchedWorkshopEnv(env, min(args.num_envs, args.steps))
    trainer = PPOTrainer(args.rollout_steps) if args.method == "ppo" else DQNTrainer()
    return trainer.train(batched_env, args.steps, agent, monitor, offset)


def _checkpoint_writer(args, agent, max_levels):
    settings = vars(args).copy()
    settings["output"] = str(args.output)
    settings["max_levels"] = max_levels
    model = agent.manager if args.method == "hrl" else agent

    def save(path, step, stage):
        checkpoint = {"step": step, "stage": stage, "settings": settings}
        if args.method == "tabular":
            if isinstance(agent.Q, dict):
                checkpoint["q_states"] = list(agent.Q)
                checkpoint["q_table"] = (
                    torch.stack(list(agent.Q.values())).cpu()
                    if agent.Q else torch.empty((0, agent.action_space))
                )
            else:
                checkpoint["q_table"] = agent.Q.detach().cpu()
        else:
            checkpoint["model"] = model.network.state_dict()
        if args.method == "hrl" and agent.bandits:
            checkpoint["entrances"] = [
                {"input": str(path), "levels": levels, "values": bandit.values,
                 "attempts": bandit.attempts, "crossings": bandit.crossings}
                for (path, levels), bandit in agent.bandits.items()
            ]
        pending = path.with_suffix(".tmp")
        torch.save(checkpoint, pending)
        pending.replace(path)

    return save


def main():
    args, stages, eval_stages = _parse_args()
    if args.smoke:
        torch.set_num_threads(1)
    device = torch.device(args.device)
    train_envs = [stage.build_env(device, args.episode_steps) for stage in stages]
    eval_envs = [stage.build_env(device, args.episode_steps) for stage in eval_stages]
    for env in train_envs + eval_envs:
        env.stall_steps = args.stall_steps
        env.progress_weight = args.progress_weight
        env.step_penalty = args.step_penalty
    sizes = [env.max_grid_size for env in train_envs]
    if any(a >= b for a, b in zip(sizes, sizes[1:])):
        raise ValueError("Curriculum stages must increase the maze width")
    max_levels = max(env.nb_levels for env in train_envs + eval_envs)
    train_envs[0].set_seed(args.seed)
    agent = _build_agent(args, train_envs[0], max_levels)
    evaluators = {
        stage.label: _evaluator(args, stage, env, agent)
        for stage, env in zip(eval_stages, eval_envs)
    }

    monitor = None
    offset = 0
    for stage, env in zip(stages, train_envs):
        evaluator = _evaluator(args, stage, env, agent)
        comparisons = {label: item for label, item in evaluators.items() if label != stage.label}
        if monitor is None:
            monitor = TrainingMonitor(
                evaluator, args.output, args.eval_every,
                save_weights=_checkpoint_writer(args, agent, max_levels), method=args.method,
                media=not args.metrics_only,
            )
        monitor.start_stage(evaluator, stage.label, comparisons)
        if offset and args.method == "hrl":
            agent.manager.clear_replay()
        print(f"Training {args.method} on {stage.label}, width {env.max_grid_size:,}")
        offset += _train_stage(args, env, agent, monitor, offset)


if __name__ == "__main__":
    main()
