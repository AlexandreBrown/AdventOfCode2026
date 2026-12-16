from copy import deepcopy

import torch
import torch.nn.functional as F
from tensordict import TensorDict
from torch import nn
from tqdm import tqdm

from batch_env import BatchedWorkshopEnv
from networks import ObservationEncoder, WorkshopFeatures
from rl_progress import EpisodeReturns


class ReplayBuffer:
    """A fixed-size ring of transitions sampled uniformly with replacement."""

    def __init__(self, capacity: int):
        if capacity < 1:
            raise ValueError("Replay capacity must be positive")
        self.capacity = capacity
        self.clear()

    def clear(self) -> None:
        self.storage = None
        self.count = 0
        self.cursor = 0

    def __len__(self) -> int:
        return self.count

    def add(self, transitions: TensorDict) -> None:
        if not transitions.batch_size:
            transitions = transitions.unsqueeze(0)
        if len(transitions) > self.capacity:
            transitions = transitions[-self.capacity:]
        if self.storage is None:
            self.storage = transitions[0].expand(self.capacity).clone()

        count = len(transitions)
        first = min(count, self.capacity - self.cursor)
        self.storage[self.cursor:self.cursor + first] = transitions[:first]
        if first < count:
            self.storage[:count - first] = transitions[first:]
        self.cursor = (self.cursor + count) % self.capacity
        self.count = min(self.count + count, self.capacity)

    def sample(self, batch_size: int) -> TensorDict:
        if self.storage is None or self.count < batch_size:
            raise ValueError("Replay sample requires more stored transitions")
        rows = torch.randint(self.count, (batch_size,), device=self.storage.device)
        return self.storage[rows]


class DQNAgent:
    def __init__(
        self,
        max_levels: int,
        view_size: int = 9,
        model: str = "mlp",
        device: str | torch.device = "cpu",
        action_space: int = 4,
        hidden_size: int = 64,
        learning_rate: float = 0.001,
        gamma: float = 0.99,
        epsilon: float = 0.75,
        final_epsilon: float = 0.10,
        epsilon_decay_steps: int = 12_000,
        replay_capacity: int = 8192,
        batch_size: int = 32,
        target_update_interval: int = 100,
        view_mode: str = "room",
        context_stride: int = 3,
        optimizer: str = "adam",
        muon_lr: float | None = None,
    ):
        if not 1 <= batch_size <= replay_capacity:
            raise ValueError("Batch size must fit in the replay buffer")
        if target_update_interval < 1 or epsilon_decay_steps < 1:
            raise ValueError("Target update and exploration intervals must be positive")

        self.device = torch.device(device)
        self.action_space = action_space
        self.gamma = gamma
        self.epsilon = epsilon
        self.initial_epsilon = epsilon
        self.final_epsilon = final_epsilon
        self.epsilon_decay_steps = epsilon_decay_steps
        self.batch_size = batch_size
        self.target_update_interval = target_update_interval
        self.updates = 0
        self.encoder = ObservationEncoder(
            max_levels, view_size, self.device, view_mode, context_stride
        )
        self.network = nn.Sequential(
            WorkshopFeatures(self.encoder, model, hidden_size),
            nn.Linear(hidden_size, action_space),
        ).to(self.device)
        self.target_network = deepcopy(self.network).requires_grad_(False)
        for module in self.target_network.modules():
            if isinstance(module, nn.LSTM):
                module.flatten_parameters()
        self.optimizer, self.auxiliary_optimizer = self._build_optimizers(
            optimizer, learning_rate, muon_lr
        )
        self.replay = ReplayBuffer(replay_capacity)
        self.replay_layout = None

    def get_state(self, env, obs: TensorDict) -> TensorDict:
        return self.encoder.encode(obs, env)

    def _build_optimizers(self, name: str, learning_rate: float, muon_lr: float | None):
        if name == "adam":
            return torch.optim.Adam(self.network.parameters(), lr=learning_rate), None
        if name == "adamw":
            adamw = torch.optim.AdamW(self.network.parameters(), lr=learning_rate, weight_decay=0.01)
            return adamw, None
        if name != "muon":
            raise ValueError("Optimizer must be adam, adamw, or muon")

        # Muon takes 2D hidden linear weights. AdamW handles the output head,
        # biases, embeddings and convolutional filters.
        hidden_weights = [
            module.weight for module in self.network[0].modules() if isinstance(module, nn.Linear)
        ]
        hidden_ids = {id(parameter) for parameter in hidden_weights}
        other_parameters = [
            parameter for parameter in self.network.parameters() if id(parameter) not in hidden_ids
        ]
        muon = torch.optim.Muon(
            hidden_weights,
            lr=learning_rate if muon_lr is None else muon_lr,
            weight_decay=0.01,
            adjust_lr_fn="match_rms_adamw",
        )
        adamw = torch.optim.AdamW(other_parameters, lr=learning_rate, weight_decay=0.01)
        return muon, adamw

    def set_exploration_step(self, step: int) -> None:
        fraction = min(step / self.epsilon_decay_steps, 1.0)
        epsilon_change = self.final_epsilon - self.initial_epsilon
        self.epsilon = self.initial_epsilon + fraction * epsilon_change

    @torch.no_grad()
    def get_q_values(self, state: TensorDict) -> torch.Tensor:
        return self.network(state)

    def get_action(self, state: TensorDict) -> torch.Tensor:
        return self.get_q_values(state).argmax(dim=-1)

    def get_exploration_action(self, state: TensorDict) -> torch.Tensor:
        greedy = self.get_action(state)
        random_action = torch.randint(self.action_space, greedy.shape, device=self.device)
        explore = torch.rand(greedy.shape, device=self.device) < self.epsilon
        return torch.where(explore, random_action, greedy)

    def clear_replay(self) -> None:
        self.replay.clear()

    def observe(
        self,
        state: TensorDict,
        action: torch.Tensor,
        next_state: TensorDict,
        reward: torch.Tensor,
        terminated: torch.Tensor,
        discount: float | torch.Tensor | None = None,
        next_action_mask: torch.Tensor | None = None,
    ) -> None:
        if discount is None:
            discount = self.gamma
        discount = torch.as_tensor(discount, device=self.device).expand(state.batch_size)
        mask_shape = state.batch_size + (self.action_space,)
        if next_action_mask is None:
            next_action_mask = torch.ones(mask_shape, dtype=torch.bool, device=self.device)
        else:
            next_action_mask = torch.as_tensor(
                next_action_mask, dtype=torch.bool, device=self.device
            ).expand(mask_shape)
        transition = TensorDict(
            {
                "state": state,
                "action": torch.as_tensor(action, dtype=torch.long, device=self.device),
                "next_state": next_state,
                "reward": torch.as_tensor(reward, dtype=torch.float32, device=self.device),
                "terminated": torch.as_tensor(
                    terminated, dtype=torch.bool, device=self.device
                ),
                "discount": discount,
                "next_action_mask": next_action_mask,
            },
            batch_size=state.batch_size,
            device=self.device,
        )
        self.replay.add(transition.detach())

    def update(self) -> float | None:
        if len(self.replay) < self.batch_size:
            return None

        batch = self.replay.sample(self.batch_size)
        values = self.network(batch["state"])
        chosen = values.gather(-1, batch["action"].unsqueeze(-1)).squeeze(-1)
        with torch.no_grad():
            mask = batch["next_action_mask"]
            next_values = self.target_network(batch["next_state"]).masked_fill(~mask, -torch.inf)
            next_best = next_values.amax(dim=-1)
            no_continuation = batch["terminated"] | ~mask.any(dim=-1)
            next_best = next_best.masked_fill(no_continuation, 0.0)
            target = batch["reward"] + batch["discount"] * next_best

        loss = F.smooth_l1_loss(chosen, target)
        self.optimizer.zero_grad()
        if self.auxiliary_optimizer is not None:
            self.auxiliary_optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(), 10.0)
        self.optimizer.step()
        if self.auxiliary_optimizer is not None:
            self.auxiliary_optimizer.step()
        self.updates += 1
        if self.updates % self.target_update_interval == 0:
            self.target_network.load_state_dict(self.network.state_dict())
        return float(loss.detach())


class DQNTrainer:
    def train(
        self,
        env: BatchedWorkshopEnv,
        max_steps: int,
        agent: DQNAgent,
        monitor=None,
        step_offset: int = 0,
    ) -> int:
        """Train for as many complete environment batches as fit in the budget."""
        batches = max_steps // env.num_envs
        if batches < 1:
            raise ValueError("The DQN budget must cover at least one environment batch")

        layout = (env.env.input_path, env.nb_levels)
        if agent.replay_layout != layout:
            agent.clear_replay()
            agent.replay_layout = layout

        td = env.reset()
        state = agent.get_state(env, td["obs"])
        returns = EpisodeReturns(env.num_envs, env.device)
        progress = tqdm(range(batches), desc="DQN")
        for batch_index in progress:
            step = step_offset + (batch_index + 1) * env.num_envs
            agent.set_exploration_step(batch_index * env.num_envs)
            action = agent.get_exploration_action(state)
            transition = env.step(action.to(env.device))
            next_state = agent.get_state(env, transition["obs"])
            agent.observe(
                state, action, next_state, transition["reward"], transition["terminated"]
            )
            loss = agent.update()

            running_return = returns.record(transition)
            progress.set_postfix(
                loss="warmup" if loss is None else f"{loss:.3f}",
                train_return="pending" if running_return is None else f"{running_return:.2f}",
                refresh=False,
            )
            if monitor is not None:
                final = batch_index + 1 == batches
                if monitor.record_batch(step, transition, loss=loss, final=final) is False:
                    return step - step_offset

            done = transition["terminated"] | transition["truncated"]
            td = env.reset_done(done)
            state = agent.get_state(env, td["obs"])

        return batches * env.num_envs
