from copy import deepcopy
from math import sqrt

import torch
import torch.nn.functional as F
from tensordict import TensorDict
from torch import nn
from tqdm import tqdm

from dqn import ReplayBuffer
from networks import ObservationEncoder, WorkshopFeatures
from rl_progress import EpisodeReturns


class FBNetwork(nn.Module):
    def __init__(self, encoder, model, hidden_size, latent_size, actions):
        super().__init__()
        self.actions = actions
        self.latent_size = latent_size
        self.forward_features = WorkshopFeatures(encoder, model, hidden_size)
        self.forward_head = nn.Sequential(
            nn.Linear(hidden_size + latent_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, actions * latent_size),
        )
        self.backward_features = WorkshopFeatures(encoder, model, hidden_size)
        self.backward_head = nn.Linear(hidden_size, actions * latent_size)

    def forward_map(self, state, task):
        features = self.forward_features(state)
        task = F.normalize(task, dim=-1) * sqrt(self.latent_size)
        vectors = self.forward_head(torch.cat((features, task), dim=-1))
        return vectors.unflatten(-1, (self.actions, self.latent_size))

    def backward_map(self, state):
        vectors = self.backward_head(self.backward_features(state))
        return vectors.unflatten(-1, (self.actions, self.latent_size))


class ForwardBackwardAgent:
    """Learn an occupancy factorization, then project a reward into its task space."""

    def __init__(
        self,
        max_levels,
        view_size=9,
        model="mlp",
        device="cpu",
        latent_size=32,
        learning_rate=0.0003,
        gamma=0.98,
        replay_capacity=32_768,
        batch_size=64,
        temperature=0.2,
        mask_walls=False,
    ):
        if min(batch_size, latent_size) < 1 or batch_size > replay_capacity:
            raise ValueError("Latent and replay batch sizes must be positive and fit in replay")
        if temperature <= 0 or not 0 < gamma < 1:
            raise ValueError("FB requires a positive temperature and gamma between zero and one")
        self.device = torch.device(device)
        self.gamma = gamma
        self.actions = 4
        self.latent_size = latent_size
        self.batch_size = batch_size
        self.temperature = temperature
        self.mask_walls = mask_walls
        self.encoder = ObservationEncoder(max_levels, view_size, self.device)
        self.network = FBNetwork(self.encoder, model, 64, latent_size, self.actions).to(self.device)
        self.target = deepcopy(self.network).requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=learning_rate)
        self.replay = ReplayBuffer(replay_capacity)
        self.task = torch.zeros(latent_size, device=self.device)

    def get_state(self, env, obs):
        state = self.encoder.encode(obs)
        if self.mask_walls:
            layout = getattr(env, "env", env)
            state["legal"] = self._legal_actions(layout, obs).to(self.device)
        return state

    def _legal_actions(self, env, obs):
        position = env.convert_agent_pos_to_global_pos(obs["agent_pos"])
        candidates = position.unsqueeze(-2) + env.action_deltas
        in_bounds = ((candidates >= 0) & (candidates < env.max_grid_size)).all(dim=-1)
        next_pos = env.compute_local_pos_from_global_pos(candidates.clamp(0, env.max_grid_size - 1))
        room = env._get_mundane_room_id(next_pos)
        row, col = next_pos[..., -1, 0], next_pos[..., -1, 1]
        legal = in_bounds & env.rooms_instance[room, row, col]
        return legal | ~legal.any(dim=-1, keepdim=True)

    def _mask(self, scores, state):
        if self.mask_walls:
            scores = scores.masked_fill(~state["legal"], torch.finfo(scores.dtype).min)
        return scores

    @torch.no_grad()
    def get_q_values(self, state, task=None):
        if task is None:
            task = self.task
        task = task.expand(state.batch_size + (self.latent_size,))
        vectors = self.network.forward_map(state, task)
        return self._mask((vectors * task.unsqueeze(-2)).sum(dim=-1), state)

    def get_action(self, state):
        return self.get_q_values(state).argmax(dim=-1)

    def get_exploration_action(self, state):
        if self.mask_walls:
            return torch.multinomial(state["legal"].float(), 1).squeeze(-1)
        return torch.randint(self.actions, state.batch_size, device=self.device)

    def observe(self, state, action, next_state, td):
        transition = TensorDict(
            {
                "state": state,
                "action": action,
                "next_state": next_state,
                "reward": td["reward"].to(self.device),
                "terminated": td["terminated"].to(self.device),
            },
            batch_size=state.batch_size,
            device=self.device,
        )
        self.replay.add(transition.detach())

    def update(self):
        if len(self.replay) < self.batch_size:
            return None
        batch = self.replay.sample(self.batch_size)
        reference = self.replay.sample(self.batch_size)
        loss = self._representation_loss(batch, reference)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(), 10.0)
        self.optimizer.step()
        self._update_target()
        return float(loss.detach())

    def _representation_loss(self, batch, reference):
        task = torch.randn(self.batch_size, self.latent_size, device=self.device)
        task = F.normalize(task, dim=-1) * sqrt(self.latent_size)
        forward = self._selected(self.network.forward_map(batch["state"], task), batch["action"])
        backward = self._selected(self.network.backward_map(reference["state"]), reference["action"])
        positive = self._selected(self.network.backward_map(batch["state"]), batch["action"])
        density = forward @ backward.T
        target = self._density_bootstrap(batch, reference, task)
        occupancy = 0.5 * (density - target).square().mean() - (forward * positive).sum(-1).mean()
        covariance = backward.T @ backward / self.batch_size
        identity = torch.eye(self.latent_size, device=self.device)
        whitening = (covariance - identity).square().sum() / self.latent_size
        return occupancy + whitening

    @torch.no_grad()
    def _density_bootstrap(self, batch, reference, task):
        forward = self.target.forward_map(batch["next_state"], task)
        scores = self._mask((forward * task[:, None]).sum(-1), batch["next_state"])
        policy = (scores / self.temperature).softmax(dim=-1)
        forward = (forward * policy[..., None]).sum(-2)
        backward = self._selected(self.target.backward_map(reference["state"]), reference["action"])
        discount = self.gamma * (~batch["terminated"]).float()
        return discount[:, None] * (forward @ backward.T)

    def _selected(self, vectors, actions):
        rows = torch.arange(len(actions), device=self.device)
        return vectors[rows, actions]

    @torch.no_grad()
    def _update_target(self):
        for target, source in zip(self.target.parameters(), self.network.parameters(), strict=True):
            target.lerp_(source, 0.01)

    @torch.no_grad()
    def infer_reward(self, samples=2_048):
        if not len(self.replay):
            return
        batch = self.replay.sample(min(samples, len(self.replay)))
        self.task.copy_(self.project_reward(batch))

    @torch.no_grad()
    def project_reward(self, batch):
        backward = self._selected(self.network.backward_map(batch["state"]), batch["action"])
        return (backward * batch["reward"][:, None]).mean(dim=0)


class ForwardBackwardTrainer:
    def train(self, env, max_steps, agent, monitor=None):
        batches = max_steps // env.num_envs
        if batches < 1:
            raise ValueError("FB budget must cover at least one environment batch")
        td = env.reset()
        state = agent.get_state(env, td["obs"])
        returns = EpisodeReturns(env.num_envs, env.device)
        progress = tqdm(range(batches), desc="Forward-Backward")
        for batch in progress:
            action = agent.get_exploration_action(state)
            transition = env.step(action.to(env.device))
            next_state = agent.get_state(env, transition["obs"])
            agent.observe(state, action, next_state, transition)
            loss = agent.update()
            running_return = returns.record(transition)
            progress.set_postfix(
                loss="warmup" if loss is None else f"{loss:.3f}",
                train_return="pending" if running_return is None else f"{running_return:.2f}",
                refresh=False,
            )
            if monitor is not None:
                step = (batch + 1) * env.num_envs
                final = batch + 1 == batches
                if step >= monitor.next_evaluation or final:
                    agent.infer_reward()
                if monitor.record_batch(step, transition, loss=loss, final=final) is False:
                    return step

            done = transition["terminated"] | transition["truncated"]
            td = env.reset_done(done)
            state = agent.get_state(env, td["obs"])
        return batches * env.num_envs
