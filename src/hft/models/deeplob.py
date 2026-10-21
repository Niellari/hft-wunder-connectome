"""Causal DeepLOB adaptation for two instruments and auxiliary features."""

import math

import torch
from torch import nn


class _IdentityProjection(nn.Linear):
    """Learnable basis change that also starts as identity after a model reset."""

    def reset_parameters(self):
        nn.init.eye_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)


class _CausalConv(nn.Module):
    def __init__(self, channels, kernel_size, negative_slope):
        super().__init__()
        self.history = kernel_size - 1
        self.conv = nn.Conv2d(channels, channels, (kernel_size, 1))
        self.activation = nn.LeakyReLU(negative_slope)

    def forward(self, features, state):
        context = torch.cat((state, features), dim=2)
        return self.activation(self.conv(context)), context[:, :, -self.history :, :]


class _LOBEncoder(nn.Module):
    def __init__(self, width, conv_channels, out_channels, use_projection, negative_slope):
        super().__init__()
        self.projection = _IdentityProjection(width, width) if use_projection else nn.Identity()
        self.spatial = nn.ModuleList(
            [
                nn.Conv2d(1, conv_channels, (1, 2), stride=(1, 2)),
                nn.Conv2d(conv_channels, conv_channels, (1, 2), stride=(1, 2)),
                nn.Conv2d(conv_channels, out_channels, (1, width // 4)),
            ]
        )
        self.temporal = nn.ModuleList(
            [_CausalConv(c, 4, negative_slope) for c in [conv_channels] * 4 + [out_channels] * 2]
        )
        self.activation = nn.LeakyReLU(negative_slope)
        self.state_shapes = [
            (conv_channels, 3, width // 2),
            (conv_channels, 3, width // 2),
            (conv_channels, 3, width // 4),
            (conv_channels, 3, width // 4),
            (out_channels, 3, 1),
            (out_channels, 3, 1),
        ]

    def forward(self, features, state):
        output = self.projection(features)[:, None]
        next_state = []
        for stage, spatial in enumerate(self.spatial):
            output = self.activation(spatial(output))
            for index in range(stage * 2, stage * 2 + 2):
                output, cache = self.temporal[index](output, state[index])
                next_state.append(cache)
        return output, tuple(next_state)


class DeepLOBNetwork(nn.Module):
    """Three independent encoders, joint temporal Inception and a causal LSTM.

    State contains six convolution input caches per encoder, three Inception
    caches, then LSTM h and c. Explicit zero caches make step/chunk startup agree.
    """

    def __init__(
        self,
        conv_channels=16,
        instrument_channels=32,
        auxiliary_channels=16,
        inception_channels=64,
        hidden_size=64,
        use_projection=True,
        negative_slope=0.01,
        input_size=112,
    ):
        super().__init__()
        for name, value in (
            ("conv_channels", conv_channels),
            ("instrument_channels", instrument_channels),
            ("auxiliary_channels", auxiliary_channels),
            ("inception_channels", inception_channels),
            ("hidden_size", hidden_size),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(input_size) is not int or input_size != 112:
            raise ValueError("DeepLOB requires 112 canonical input features")
        if type(use_projection) is not bool:
            raise ValueError("use_projection must be boolean")
        if (
            isinstance(negative_slope, bool)
            or not isinstance(negative_slope, (int, float))
            or not math.isfinite(negative_slope)
            or negative_slope < 0
        ):
            raise ValueError("negative_slope must be finite and nonnegative")
        self.input_size, self.hidden_size = input_size, hidden_size
        order = [v for j in range(11) for v in (j + 11, j + 33, j, j + 22)]
        order += [44, 48, 45, 49, 46, 50, 47, 51]
        self.register_buffer(
            "permutation", torch.tensor(order + [v + 52 for v in order] + list(range(104, 112)))
        )
        self.encoders = nn.ModuleList(
            [
                _LOBEncoder(width, conv_channels, channels, use_projection, negative_slope)
                for width, channels in (
                    (52, instrument_channels),
                    (52, instrument_channels),
                    (8, auxiliary_channels),
                )
            ]
        )
        combined = 2 * instrument_channels + auxiliary_channels
        self.inception_short = nn.Conv2d(combined, inception_channels, 1)
        self.inception_long = nn.Conv2d(combined, inception_channels, 1)
        self.short_conv = _CausalConv(inception_channels, 3, negative_slope)
        self.long_conv = _CausalConv(inception_channels, 5, negative_slope)
        self.pool = nn.MaxPool2d((3, 1), stride=1)
        self.pool_projection = nn.Conv2d(combined, inception_channels, 1)
        self.activation = nn.LeakyReLU(negative_slope)
        self.lstm = nn.LSTM(3 * inception_channels, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, 2)
        self._cache_shapes = [shape for branch in self.encoders for shape in branch.state_shapes]
        self._cache_shapes += [
            (inception_channels, 2, 1),
            (inception_channels, 4, 1),
            (combined, 2, 1),
        ]

    def initial_state(self, batch_size: int) -> tuple[torch.Tensor, ...]:
        """Creates independent, zero-filled states on the network's device/dtype."""
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        parameter = next(self.parameters())
        caches = tuple(parameter.new_zeros(batch_size, *shape) for shape in self._cache_shapes)
        return caches + tuple(
            parameter.new_zeros(1, batch_size, self.hidden_size) for _ in range(2)
        )

    def detach_state(self, state):
        """Preserves all context values while truncating the backward graph."""
        return tuple(value.detach() for value in state)

    def forward(self, features, state):
        features = features.index_select(-1, self.permutation)
        branches, next_state = [], []
        for branch, part, offset in zip(
            self.encoders, features.split((52, 52, 8), dim=-1), (0, 6, 12), strict=True
        ):
            output, caches = branch(part, state[offset : offset + 6])
            branches.append(output)
            next_state.extend(caches)
        combined = torch.cat(branches, dim=1)
        short, short_state = self.short_conv(
            self.activation(self.inception_short(combined)), state[18]
        )
        long, long_state = self.long_conv(self.activation(self.inception_long(combined)), state[19])
        pool_context = torch.cat((state[20], combined), dim=2)
        pooled = self.activation(self.pool_projection(self.pool(pool_context)))
        inception = torch.cat((short, long, pooled), dim=1).squeeze(-1).transpose(1, 2)
        output, (h, c) = self.lstm(inception, (state[21], state[22]))
        return self.head(output), tuple(next_state) + (
            short_state,
            long_state,
            pool_context[:, :, -2:, :],
            h,
            c,
        )
