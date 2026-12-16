import torch
from tensordict import TensorDict
from torch import nn


class ObservationEncoder:
    """Pair hierarchical position digits with a bounded map view."""

    def __init__(
        self, max_levels: int, view_size: int, device: str | torch.device,
        view_mode: str = "room", context_stride: int = 3,
    ):
        if max_levels < 1 or view_size < 1:
            raise ValueError("Maximum levels and view size must be positive")
        if view_mode not in ("room", "neighborhood", "multiscale"):
            raise ValueError("View mode must be room, neighborhood, or multiscale")
        if context_stride < 1:
            raise ValueError("The context view stride must be positive")
        self.max_levels = max_levels
        self.view_size = view_size
        self.device = torch.device(device)
        self.offsets = torch.arange(view_size, device=self.device) - view_size // 2
        self.position_size = 2 * max_levels + 3
        self.view_mode = view_mode
        self.context_stride = context_stride
        self.view_channels = 2 if view_mode == "multiscale" else 1

    def visible_grid(self, obs: TensorDict, env=None) -> torch.Tensor:
        if self.view_mode == "room":
            return self._room_grid(obs)
        return self._maze_grid(obs, env, 1)

    def _room_grid(self, obs: TensorDict) -> torch.Tensor:
        room = obs["local_room"].to(self.device)
        position = obs["agent_pos"][..., -1, :].to(self.device)
        room_size = room.shape[-1]
        rows = position[..., 0, None, None] + self.offsets[:, None]
        cols = position[..., 1, None, None] + self.offsets[None, :]
        inside = (rows >= 0) & (rows < room_size) & (cols >= 0) & (cols < room_size)
        flat_indices = rows.clamp(0, room_size - 1) * room_size
        flat_indices = flat_indices + cols.clamp(0, room_size - 1)
        visible = room.flatten(-2).gather(-1, flat_indices.flatten(-2))
        return visible.reshape(inside.shape) & inside

    def _maze_grid(self, obs: TensorDict, env, stride: int) -> torch.Tensor:
        if env is None:
            raise ValueError("A workshop is required for views that cross room boundaries")
        workshop = getattr(env, "env", env)
        position = obs["agent_pos"].to(workshop.device)
        center = workshop.convert_agent_pos_to_global_pos(position)
        offsets = self.offsets.to(workshop.device) * stride
        last = workshop.max_grid_size - 1
        row, row_inside = self._map_axis(center[..., 0, None, None], offsets[:, None], last)
        col, col_inside = self._map_axis(center[..., 1, None, None], offsets[None, :], last)
        coords = torch.stack(torch.broadcast_tensors(row, col), dim=-1)
        local = workshop.compute_local_pos_from_global_pos(coords)
        rooms = workshop._get_mundane_room_id(local)
        floor = workshop.rooms_instance[rooms, local[..., -1, 0], local[..., -1, 1]]
        return (floor & row_inside & col_inside).to(self.device)

    def _map_axis(self, center: torch.Tensor, offsets: torch.Tensor, last: int):
        inside = (offsets >= -center) & (offsets <= last - center)
        clamped_offsets = torch.minimum(torch.maximum(offsets, -center), last - center)
        return center + clamped_offsets, inside

    def encode(self, obs: TensorDict, env=None) -> TensorDict:
        position = obs["agent_pos"].to(device=self.device, dtype=torch.float32)
        levels = position.shape[-2]
        room_size = obs["local_room"].shape[-1]
        if levels > self.max_levels:
            raise ValueError(
                f"Observation has {levels} position levels, maximum is {self.max_levels}"
            )

        batch_shape = position.shape[:-2]
        digits = position / max(room_size - 1, 1)
        padded = position.new_full(batch_shape + (self.max_levels, 2), -1.0)
        padded[..., : levels - 1, :] = digits[..., :-1, :]
        padded[..., -1, :] = digits[..., -1, :]

        exponents = torch.arange(levels, device=self.device, dtype=position.dtype)
        weights = float(room_size) ** (-exponents)
        global_fraction = (digits * weights[:, None]).sum(dim=-2) / weights.sum()
        scale = position.new_full(batch_shape + (1,), 1.0 / room_size)
        features = torch.cat((padded.flatten(-2), global_fraction, scale), dim=-1)
        state = {"position": features, "grid": self.visible_grid(obs, env)}
        if self.view_mode == "multiscale":
            state["context_grid"] = self._maze_grid(obs, env, self.context_stride)
        return TensorDict(state, batch_size=batch_shape, device=self.device)


class PositionSequence(nn.Module):
    """Read the hierarchy from coarse blueprint coordinates to the leaf tile."""

    def __init__(self, levels: int, model: str, hidden_size: int):
        super().__init__()
        self.levels = levels
        self.model = model
        self.embed = nn.Linear(2, hidden_size)
        if model == "lstm":
            self.sequence = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        else:
            self.level_embedding = nn.Parameter(torch.zeros(levels, hidden_size))
            self.sequence = nn.TransformerEncoderLayer(
                hidden_size, nhead=4, dim_feedforward=2 * hidden_size,
                dropout=0.0, batch_first=True,
            )

    def forward(self, position: torch.Tensor) -> torch.Tensor:
        batch_shape = position.shape[:-1]
        digits = position[..., :-3].reshape(-1, self.levels, 2)
        embedded = self.embed(digits)
        if self.model == "lstm":
            tokens, _ = self.sequence(embedded)
        else:
            padding = (digits < 0).all(dim=-1)
            tokens = self.sequence(embedded + self.level_embedding, src_key_padding_mask=padding)
        leaf = tokens[:, -1].reshape(batch_shape + (tokens.shape[-1],))
        return torch.cat((leaf, position[..., -3:]), dim=-1)


class WorkshopFeatures(nn.Module):
    def __init__(self, encoder: ObservationEncoder, model: str, hidden_size: int):
        super().__init__()
        self.grid_layers = None
        self.position_sequence = None
        position_size = encoder.position_size
        if model in ("transformer", "lstm"):
            self.position_sequence = PositionSequence(encoder.max_levels, model, 32)
            position_size = 35

        if model in ("mlp", "transformer", "lstm"):
            grid_features = encoder.view_channels * encoder.view_size**2
        elif model == "cnn":
            self.grid_layers = nn.Sequential(
                nn.Conv2d(encoder.view_channels, 16, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv2d(16, 16, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((3, 3)),
                nn.Flatten(),
            )
            grid_features = 16 * 3 * 3
        else:
            raise ValueError("Model must be mlp, cnn, transformer, or lstm")

        self.layers = nn.Sequential(
            nn.Linear(position_size + grid_features, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )

    def forward(self, state: TensorDict) -> torch.Tensor:
        grid = state["grid"].unsqueeze(-3)
        if "context_grid" in state:
            context = state["context_grid"].unsqueeze(-3)
            grid = torch.cat((grid, context), dim=-3)
        grid = grid.float()
        if self.grid_layers is None:
            grid_features = grid.flatten(-3)
        else:
            channels, height, width = grid.shape[-3:]
            features = self.grid_layers(grid.reshape(-1, channels, height, width))
            grid_features = features.reshape(grid.shape[:-3] + (features.shape[-1],))

        position = state["position"]
        if self.position_sequence is not None:
            position = self.position_sequence(position)
        return self.layers(torch.cat((position, grid_features), dim=-1))
