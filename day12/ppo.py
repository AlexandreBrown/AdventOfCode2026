from statistics import fmean

import torch
import torch.nn.functional as F
from tensordict import TensorDict
from torch import nn
from torch.distributions import Categorical
from tqdm import tqdm

from batch_env import BatchedWorkshopEnv
from networks import ObservationEncoder, WorkshopFeatures
from rl_progress import EpisodeReturns


class ActorCritic(nn.Module):
    def __init__(
        self, encoder: ObservationEncoder, model: str, hidden_size: int, action_space: int
    ):
        super().__init__()
        self.features = WorkshopFeatures(encoder, model, hidden_size)
        self.actor = nn.Linear(hidden_size, action_space)
        self.critic = nn.Linear(hidden_size, 1)

    def forward(self, state: TensorDict) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.features(state)
        return self.actor(features), self.critic(features).squeeze(-1)


class PPOAgent:
    def __init__(
        self,
        max_levels: int,
        view_size: int = 9,
        model: str = "mlp",
        device: str | torch.device = "cpu",
        action_space: int = 4,
        hidden_size: int = 64,
        learning_rate: float = 0.0003,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_ratio: float = 0.2,
        entropy_weight: float = 0.01,
        value_weight: float = 0.5,
        epochs: int = 4,
        minibatch_size: int = 64,
        view_mode: str = "room",
        context_stride: int = 3,
    ):
        if epochs < 1 or minibatch_size < 1:
            raise ValueError("Epoch and minibatch sizes must be positive")

        self.device = torch.device(device)
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_ratio = clip_ratio
        self.entropy_weight = entropy_weight
        self.value_weight = value_weight
        self.epochs = epochs
        self.minibatch_size = minibatch_size
        self.updates = 0
        self.encoder = ObservationEncoder(max_levels, view_size, self.device, view_mode, context_stride)
        self.network = ActorCritic(
            self.encoder, model, hidden_size, action_space
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=learning_rate)

    def get_state(self, env, obs: TensorDict) -> TensorDict:
        return self.encoder.encode(obs, env)

    @torch.no_grad()
    def get_action(self, state: TensorDict) -> torch.Tensor:
        logits, _ = self.network(state)
        return logits.argmax(dim=-1)

    def get_exploration_action(self, state: TensorDict) -> torch.Tensor:
        action, _, _ = self.sample_action(state)
        return action

    @torch.no_grad()
    def sample_action(
        self, state: TensorDict
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, values = self.network(state)
        distribution = Categorical(logits=logits)
        action = distribution.sample()
        return action, distribution.log_prob(action), values

    @torch.no_grad()
    def get_values(self, state: TensorDict) -> torch.Tensor:
        _, values = self.network(state)
        return values

    def _advantages(self, rollout: TensorDict) -> torch.Tensor:
        # A time limit keeps the final value but ends the advantage trace.
        terminated = rollout["terminated"]
        done = terminated | rollout["truncated"]
        next_value = rollout["next_value"].masked_fill(terminated, 0.0)
        deltas = rollout["reward"] + self.gamma * next_value - rollout["value"]
        advantages = torch.empty_like(deltas)
        running = torch.zeros_like(deltas[0])
        for step in range(len(rollout) - 1, -1, -1):
            running = running.masked_fill(done[step], 0.0)
            running = deltas[step] + self.gamma * self.gae_lambda * running
            advantages[step] = running
        return advantages

    def update(self, rollout: TensorDict) -> float:
        advantages = self._advantages(rollout)
        returns = (advantages + rollout["value"]).flatten()
        advantages = advantages.flatten()
        if advantages.numel() > 1:
            deviation = advantages.std(unbiased=False)
            advantages = (advantages - advantages.mean()) / (deviation + 1e-8)

        batch = rollout.reshape(-1)
        losses = []
        for _ in range(self.epochs):
            order = torch.randperm(len(batch), device=self.device)
            for rows in order.split(self.minibatch_size):
                loss = self._minibatch_loss(batch[rows], advantages[rows], returns[rows])
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), 0.5)
                self.optimizer.step()
                losses.append(float(loss.detach()))
                self.updates += 1
        return fmean(losses)

    def _minibatch_loss(
        self, batch: TensorDict, advantages: torch.Tensor, returns: torch.Tensor
    ) -> torch.Tensor:
        logits, values = self.network(batch["state"])
        distribution = Categorical(logits=logits)
        log_prob = distribution.log_prob(batch["action"])
        ratio = (log_prob - batch["log_prob"]).exp()
        clipped_ratio = ratio.clamp(1.0 - self.clip_ratio, 1.0 + self.clip_ratio)
        policy = -torch.minimum(ratio * advantages, clipped_ratio * advantages).mean()
        value = F.mse_loss(values, returns)
        entropy = distribution.entropy().mean()
        return policy + self.value_weight * value - self.entropy_weight * entropy


class PPOTrainer:
    def __init__(self, rollout_steps: int = 32):
        if rollout_steps < 1:
            raise ValueError("The PPO rollout length must be positive")
        self.rollout_steps = rollout_steps

    def train(
        self,
        env: BatchedWorkshopEnv,
        max_steps: int,
        agent: PPOAgent,
        monitor=None,
        step_offset: int = 0,
    ) -> int:
        """Train for as many complete environment batches as fit in the budget."""
        batches = max_steps // env.num_envs
        if batches < 1:
            raise ValueError("The PPO budget must cover at least one environment batch")

        td = env.reset()
        state = agent.get_state(env, td["obs"])
        returns = EpisodeReturns(env.num_envs, env.device)
        rollout = []
        loss = None
        progress = tqdm(range(batches), desc="PPO")
        for batch_index in progress:
            action, log_prob, value = agent.sample_action(state)
            transition = env.step(action.to(env.device))
            final_state = agent.get_state(env, transition["obs"])
            next_value = agent.get_values(final_state)
            rollout.append(
                self._rollout_step(state, action, log_prob, value, next_value, transition)
            )

            final = batch_index + 1 == batches
            if len(rollout) == self.rollout_steps or final:
                loss = agent.update(torch.stack(rollout))
                rollout.clear()

            running_return = returns.record(transition)
            progress.set_postfix(
                loss="collecting" if loss is None else f"{loss:.3f}",
                train_return="pending" if running_return is None else f"{running_return:.2f}",
                refresh=False,
            )
            if monitor is not None:
                step = step_offset + (batch_index + 1) * env.num_envs
                if monitor.record_batch(step, transition, loss=loss, final=final) is False:
                    return step - step_offset

            done = transition["terminated"] | transition["truncated"]
            td = env.reset_done(done)
            state = agent.get_state(env, td["obs"])

        return batches * env.num_envs

    def _rollout_step(
        self,
        state: TensorDict,
        action: torch.Tensor,
        log_prob: torch.Tensor,
        value: torch.Tensor,
        next_value: torch.Tensor,
        transition: TensorDict,
    ) -> TensorDict:
        return TensorDict(
            {
                "state": state,
                "action": action,
                "log_prob": log_prob,
                "value": value,
                "next_value": next_value,
                "reward": transition["reward"],
                "terminated": transition["terminated"],
                "truncated": transition["truncated"],
            },
            batch_size=state.batch_size,
            device=state.device,
        )
