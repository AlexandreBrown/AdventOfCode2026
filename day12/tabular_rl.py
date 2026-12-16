import torch
from env import WorkshopEnv
from tensordict import TensorDict
from tqdm import tqdm

from rl_progress import EpisodeReturns


class EpsilonGreedyQLearningAgent:
    def __init__(
        self,
        observation_space: int,
        action_space: int,
        device: str | torch.device,
        exploration_epsilon: float,
        step_size: float,
        gamma: float,
    ):
        self.obs_space = observation_space
        self.action_space = action_space
        self.device = device
        self.Q = (
            torch.zeros(self.obs_space, self.action_space, device=device)
            if observation_space <= 1_000_000 else {}
        )
        self.zero_row = torch.zeros(action_space, device=device)
        self.exploration_epsilon = exploration_epsilon
        self.step_size = step_size
        self.gamma = gamma

    def get_state(self, env: WorkshopEnv, obs: TensorDict) -> int:
        """Encode a workshop observation as a Q-table row."""
        return env.convert_agent_pos_to_global_index(obs["agent_pos"])

    def get_exploration_action(
        self, state: int, exploration_epsilon: float | None = None
    ) -> torch.Tensor:
        if exploration_epsilon is None:
            exploration_epsilon = self.exploration_epsilon

        with torch.device(self.device):
            if torch.rand(()).item() < exploration_epsilon:
                return torch.randint(low=0, high=self.action_space, size=())

            return self.get_action(state)

    def get_action(self, state: int) -> torch.Tensor:
        return self.q_values(state).argmax()

    def q_values(self, state: int) -> torch.Tensor:
        if isinstance(self.Q, dict):
            return self.Q.get(state, self.zero_row)
        return self.Q[state]

    def update(
        self,
        state: int,
        action: torch.Tensor,
        next_state: int,
        reward: torch.Tensor,
        terminated: bool,
        step_size: float | None = None,
    ) -> None:
        if step_size is None:
            step_size = self.step_size

        target = reward + self.gamma * (not terminated) * self.q_values(next_state).max()
        values = self.q_values(state)
        if values is self.zero_row:
            values = self.zero_row.clone()
            self.Q[state] = values
        old_value = values[action]
        values[action] = old_value + step_size * (target - old_value)


class TabularStreamingQLearningTrainer:
    def train(
        self,
        env: WorkshopEnv,
        max_step: int,
        agent: EpsilonGreedyQLearningAgent,
        final_step_size: float | None = None,
        final_exploration_epsilon: float | None = None,
        monitor=None,
        anneal_steps: int | None = None,
    ) -> int:
        """Train online and linearly interpolate the step size and exploration rate."""
        initial_step_size = agent.step_size
        initial_epsilon = agent.exploration_epsilon
        if final_step_size is None:
            final_step_size = initial_step_size
        if final_exploration_epsilon is None:
            final_exploration_epsilon = initial_epsilon
        step_size_change = final_step_size - initial_step_size
        epsilon_change = final_exploration_epsilon - initial_epsilon
        schedule_steps = max(anneal_steps if anneal_steps is not None else max_step - 1, 1)

        td = env.reset()
        state = agent.get_state(env, td["obs"])

        returns = EpisodeReturns(1, env.device)
        progress = tqdm(range(max_step), desc="Tabular Q-learning")
        for step in progress:
            fraction = min(step / schedule_steps, 1.0)
            step_size = initial_step_size + fraction * step_size_change
            epsilon = initial_epsilon + fraction * epsilon_change

            action = agent.get_exploration_action(state, exploration_epsilon=epsilon)
            next_td = env.step(action)
            next_state = agent.get_state(env, next_td["obs"])
            terminated = bool(next_td["terminated"])
            agent.update(
                state,
                action,
                next_state,
                next_td["reward"],
                terminated,
                step_size=step_size,
            )
            running_return = returns.record(next_td)
            if running_return is not None:
                progress.set_postfix(train_return=f"{running_return:.2f}", refresh=False)

            if terminated or next_td["truncated"]:
                td = env.reset()
                state = agent.get_state(env, td["obs"])
            else:
                state = next_state

            if monitor is not None:
                if monitor.record_step(step + 1, next_td, final=step + 1 == max_step) is False:
                    return step + 1
        return max_step
