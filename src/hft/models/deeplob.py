"""Causal DeepLOB adaptation for two instruments and auxiliary features."""

import logging
import math
import re
from collections.abc import Iterable, Iterator, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Self

import numpy as np
import torch
from torch import nn

from hft.data.datasets import SequenceBatch
from hft.utils import FEATURE_COLUMNS

from .base import BasePredictor, PredictionBatch, PyTorchModel
from .training import BatchTrainingResult, TrainingConfig, fit_recurrent_batch

_logger = logging.getLogger(__name__)


class _IdentityProjection(nn.Linear):
    """Learnable basis change that also starts as identity after a model reset."""

    def reset_parameters(self):
        nn.init.eye_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)


class _ZeroInitializedLinear(nn.Linear):
    """Start an additive readout at zero, including after a fresh-fit reset."""

    def reset_parameters(self):
        nn.init.zeros_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)


class _CausalConv(nn.Module):
    def __init__(self, channels, kernel_size, negative_slope, groups=1):
        super().__init__()
        self.history = kernel_size - 1
        self.conv = nn.Conv2d(channels, channels, (kernel_size, 1), groups=groups)
        self.activation = nn.LeakyReLU(negative_slope)

    def forward(self, features, state):
        context = torch.cat((state, features), dim=2)
        return self.activation(self.conv(context)), context[:, :, -self.history :, :]


class _LOBEncoder(nn.Module):
    def __init__(
        self,
        width,
        conv_channels,
        out_channels,
        use_projection,
        negative_slope,
        temporal_layers=(2, 2, 2),
        groups=1,
    ):
        super().__init__()
        self.width, self.groups = width, groups
        projections = [
            _IdentityProjection(width, width) if use_projection else nn.Identity()
            for _ in range(groups)
        ]
        # Preserve all legacy v1 parameter names when groups=1.
        self.projection = projections[0] if groups == 1 else nn.ModuleList(projections)
        conv_channels, out_channels = groups * conv_channels, groups * out_channels
        self.spatial = nn.ModuleList(
            [
                nn.Conv2d(groups, conv_channels, (1, 2), stride=(1, 2), groups=groups),
                nn.Conv2d(conv_channels, conv_channels, (1, 2), stride=(1, 2), groups=groups),
                nn.Conv2d(conv_channels, out_channels, (1, width // 4), groups=groups),
            ]
        )
        self.temporal_layers = temporal_layers
        stages = ((conv_channels, width // 2), (conv_channels, width // 4), (out_channels, 1))
        self.temporal = nn.ModuleList(
            [
                _CausalConv(channels, 4, negative_slope, groups)
                for (channels, _), count in zip(stages, temporal_layers, strict=True)
                for _ in range(count)
            ]
        )
        self.activation = nn.LeakyReLU(negative_slope)
        self.state_shapes = [
            (channels, 3, span)
            for (channels, span), count in zip(stages, temporal_layers, strict=True)
            for _ in range(count)
        ]

    def forward(self, features, state):
        if self.groups == 1:
            output = self.projection(features)[:, None]
        else:
            output = torch.cat(
                [
                    projection(part)[:, None]
                    for projection, part in zip(
                        self.projection, features.split(self.width, dim=-1), strict=True
                    )
                ],
                dim=1,
            )
        next_state = []
        for stage, spatial in enumerate(self.spatial):
            output = self.activation(spatial(output))
            for _ in range(self.temporal_layers[stage]):
                index = len(next_state)
                output, cache = self.temporal[index](output, state[index])
                next_state.append(cache)
        return output, tuple(next_state)


class _AuxiliaryMLP(nn.Module):
    """Encode the eight auxiliary values; temporal processing follows in Inception."""

    def __init__(self, out_channels, negative_slope):
        super().__init__()
        self.linear = nn.Linear(8, out_channels)
        self.activation = nn.LeakyReLU(negative_slope)
        self.state_shapes = []

    def forward(self, features, state):
        return self.activation(self.linear(features)).transpose(1, 2).unsqueeze(-1), ()


class _CausalFeatureBranch(nn.Module):
    """Fixed F2 derivatives with packed history and a small learned embedding."""

    def __init__(self, names: Sequence[str], hidden_size: int = 32, output_size: int = 16) -> None:
        super().__init__()
        if isinstance(names, (str, bytes)) or not isinstance(names, Sequence) or not names:
            raise ValueError("extra feature names must be a nonempty ordered sequence")
        if any(type(size) is not int or size <= 0 for size in (hidden_size, output_size)):
            raise ValueError("extra branch sizes must be positive integers")
        specs = []
        for name in names:
            match = (
                re.fullmatch(r"(p_ema|vt_ema|vt_delta)_(4|16|64)_(i[01]_(?:p|v|dp|dv)\d+)", name)
                if isinstance(name, str)
                else None
            )
            if match is None:
                raise ValueError(f"invalid extra feature: {name!r}")
            family, horizon, source = match.groups()
            if (
                source not in FEATURE_COLUMNS
                or (family == "p_ema") != bool(re.fullmatch(r"i[01]_p\d+", source))
                or (family != "p_ema" and horizon == "64")
            ):
                raise ValueError(f"invalid extra feature: {name!r}")
            specs.append((family, int(horizon), source))
        if len(set(names)) != len(names):
            raise ValueError("duplicate extra feature names")
        self.names = tuple(names)
        sources = sorted({FEATURE_COLUMNS.index(source) for _, _, source in specs})
        self.source_count = len(sources)
        ema = [spec for spec in specs if spec[0] != "vt_delta"]
        delta = [spec for spec in specs if spec[0] == "vt_delta"]
        self.ema_count = len(ema)
        self.state_size = 16 * self.source_count + self.ema_count + 16
        lookup = {FEATURE_COLUMNS[index]: i for i, index in enumerate(sources)}
        self.register_buffer("source_indices", torch.tensor(sources, dtype=torch.long))
        self.register_buffer(
            "ema_indices", torch.tensor([lookup[s] for _, _, s in ema], dtype=torch.long)
        )
        self.register_buffer("alpha", torch.tensor([2 / (h + 1) for _, h, _ in ema]))
        self.register_buffer(
            "delta_indices", torch.tensor([lookup[s] for _, _, s in delta], dtype=torch.long)
        )
        self.register_buffer(
            "delta_lags", torch.tensor([h - 1 for _, h, _ in delta], dtype=torch.long)
        )
        joined = ema + delta
        self.register_buffer("output_indices", torch.tensor([joined.index(spec) for spec in specs]))
        self.mlp = nn.Sequential(
            nn.Linear(len(names), hidden_size),
            nn.LeakyReLU(0.01),
            nn.Linear(hidden_size, output_size),
            nn.LeakyReLU(0.01),
        )

    def initial_state(self, batch_size: int) -> torch.Tensor:
        """Create zero history, zero EMA and explicit unavailable-history flags."""
        return self.alpha.new_zeros(batch_size, 1, 1, self.state_size)

    def features(
        self, features: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorize chunks while preserving the original one-event arithmetic."""
        if features.shape[1] > 1:
            return self._features_chunk(features, state)
        return self._features_sequential(features, state)

    def _features_sequential(
        self, features: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Calculate derivatives before inserting each current observation."""
        with torch.no_grad():
            batch = features.shape[0]
            history_end = 16 * self.source_count
            history = state[:, 0, 0, :history_end].reshape(batch, 16, self.source_count)
            average = state[:, 0, 0, history_end:-16]
            valid = state[:, 0, 0, -16:]
            values = features.index_select(-1, self.source_indices)
            outputs = []
            for current in values.unbind(dim=1):
                change = (current - history[:, 0]) * valid[:, :1]
                average = (
                    self.alpha * change.index_select(1, self.ema_indices)
                    + (1 - self.alpha) * average
                )
                difference = (
                    current.index_select(1, self.delta_indices)
                    - history[:, self.delta_lags, self.delta_indices]
                ) * valid.index_select(1, self.delta_lags)
                outputs.append(
                    torch.cat((average, difference), dim=1).index_select(1, self.output_indices)
                )
                history = torch.cat((current[:, None], history[:, :-1]), dim=1)
                valid = torch.cat((torch.ones_like(valid[:, :1]), valid[:, :-1]), dim=1)
            next_state = torch.cat((history.reshape(batch, -1), average, valid), dim=1)
            return torch.stack(outputs, dim=1), next_state[:, None, None]

    def _features_chunk(
        self, features: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather causal lags and scan EMA without an event-by-event Python loop."""
        with torch.no_grad():
            batch, length, _ = features.shape
            history_end = 16 * self.source_count
            history = state[:, 0, 0, :history_end].reshape(batch, 16, self.source_count)
            average = state[:, 0, 0, history_end:-16]
            valid = state[:, 0, 0, -16:]
            values = features.index_select(-1, self.source_indices)
            # Packed history is newest first; gathering uses chronological context.
            context = torch.cat((history.flip(1), values), dim=1)
            flags = torch.cat((valid.flip(1), valid.new_ones(batch, length)), dim=1)
            positions = torch.arange(length, device=values.device) + 16
            change = (values - context[:, 15 : 15 + length]) * flags[:, 15 : 15 + length, None]
            lag_positions = positions[:, None] - (self.delta_lags[None] + 1)
            difference = (
                values.index_select(-1, self.delta_indices)
                - context[:, lag_positions, self.delta_indices[None]]
            ) * flags[:, lag_positions]
            beta = 1 - self.alpha
            averages = self.alpha * change.index_select(-1, self.ema_indices)
            # Inclusive scan sums alpha*change[i]*beta**(t-i) in log2(T) stages.
            # Multiplying by decaying powers avoids unstable inverse powers.
            offset = 1
            while offset < length:
                averages = torch.cat(
                    (
                        averages[:, :offset],
                        averages[:, offset:] + beta.pow(offset) * averages[:, :-offset],
                    ),
                    dim=1,
                )
                offset *= 2
            powers = beta[None, :].pow(torch.arange(1, length + 1, device=values.device)[:, None])
            averages = averages + powers[None] * average[:, None]
            result = torch.cat((averages, difference), dim=-1).index_select(-1, self.output_indices)
            next_history = context[:, -16:].flip(1).reshape(batch, -1)
            next_valid = flags[:, -16:].flip(1)
            next_state = torch.cat((next_history, averages[:, -1], next_valid), dim=1)
            return result, next_state[:, None, None]

    def forward(
        self, features: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Embed deterministic derivatives while learning only MLP parameters."""
        values, state = self.features(features, state)
        return self.mlp(values), state


def _unsafe_cuda_failure(error: Exception) -> bool:
    """Recognizes device faults even when wrapped by a compiler backend."""
    pending, seen = [error], set()
    while pending:
        current = pending.pop()
        if not isinstance(current, BaseException) or id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, torch.OutOfMemoryError) or any(
            token in str(current).lower()
            for token in (
                "cuda error",
                "device-side assert",
                "illegal memory access",
                "cuda out of memory",
                "cudnn_status",
                "cublas_status",
            )
        ):
            return True
        pending.extend(
            (current.__cause__, current.__context__, getattr(current, "inner_exception", None))
        )
    return False


class _CompiledFeatureChunk:
    """Owns a lazy compiled pure feature calculation, outside the network tree."""

    def __init__(self, branch: _CausalFeatureBranch, mode: str, shape: tuple[int, int, int]):
        self.raw = branch._features_chunk
        self.mode, self.shape = mode, shape
        self.compiled = None
        self.disabled = False

    def __call__(
        self, values: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.disabled or tuple(values.shape) != self.shape:
            return self.raw(values, state)
        first = self.compiled is None
        try:
            if first:
                mode = "reduce-overhead" if self.mode == "compile_cuda_graphs" else "default"
                self.compiled = torch.compile(self.raw, mode=mode, fullgraph=True, dynamic=False)
            if self.mode == "compile_cuda_graphs":
                torch.compiler.cudagraph_mark_step_begin()
            features, next_state = self.compiled(values, state)
            if self.mode == "compile_cuda_graphs":
                # Keep the MLP input and history alive across later graph replays.
                features, next_state = features.clone(), next_state.clone()
        except Exception as error:
            # Backends can raise arbitrary exceptions. Retry only this pure
            # calculation, never the network forward, backward or optimizer.
            if _unsafe_cuda_failure(error):
                raise
            self.disabled, self.compiled = True, None
            _logger.warning(
                "DeepLOB feature_compile requested=%s effective=off: %s: %s",
                self.mode,
                type(error).__name__,
                error,
            )
            return self.raw(values, state)
        if first:
            _logger.info(
                "DeepLOB feature_compile requested=%s effective=%s shape=%s",
                self.mode,
                self.mode,
                self.shape,
            )
        return features, next_state


class DeepLOBNetwork(nn.Module):
    """Configurable instrument encoders, joint temporal Inception and a causal LSTM.

    State contains each active convolution's cache, three Inception caches,
    then LSTM h and c. Constructor defaults retain legacy v1 artifact shapes.
    """

    def __init__(
        self,
        conv_channels: int = 16,
        instrument_channels: int = 32,
        auxiliary_channels: int = 16,
        inception_channels: int = 64,
        hidden_size: int = 64,
        use_projection: bool = True,
        negative_slope: float = 0.01,
        input_size: int = 112,
        early_temporal_layers: int = 2,
        late_temporal_layers: int = 2,
        auxiliary_encoder: str = "cnn",
        grouped_instruments: bool = False,
        extra_feature_names: Sequence[str] = (),
        extra_hidden_size: int = 32,
        extra_output_size: int = 16,
        use_fast_head: bool = False,
        fast_head_hidden_size: int = 32,
    ) -> None:
        super().__init__()
        for name, value in (
            ("conv_channels", conv_channels),
            ("instrument_channels", instrument_channels),
            ("auxiliary_channels", auxiliary_channels),
            ("inception_channels", inception_channels),
            ("hidden_size", hidden_size),
            ("fast_head_hidden_size", fast_head_hidden_size),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(input_size) is not int or input_size != 112:
            raise ValueError("DeepLOB requires 112 canonical input features")
        if type(use_projection) is not bool:
            raise ValueError("use_projection must be boolean")
        if type(use_fast_head) is not bool:
            raise ValueError("use_fast_head must be boolean")
        for name, value in (
            ("early_temporal_layers", early_temporal_layers),
            ("late_temporal_layers", late_temporal_layers),
        ):
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if type(grouped_instruments) is not bool:
            raise ValueError("grouped_instruments must be boolean")
        if type(auxiliary_encoder) is not str or auxiliary_encoder not in ("cnn", "mlp"):
            raise ValueError("auxiliary_encoder must be cnn or mlp")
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
        depths = (early_temporal_layers, early_temporal_layers, late_temporal_layers)
        groups = 2 if grouped_instruments else 1
        encoders = [
            _LOBEncoder(
                52,
                conv_channels,
                instrument_channels,
                use_projection,
                negative_slope,
                depths,
                groups,
            )
            for _ in range(2 // groups)
        ]
        encoders.append(
            _LOBEncoder(
                8, conv_channels, auxiliary_channels, use_projection, negative_slope, depths
            )
            if auxiliary_encoder == "cnn"
            else _AuxiliaryMLP(auxiliary_channels, negative_slope)
        )
        self.encoders = nn.ModuleList(encoders)
        self._branch_widths = (104, 8) if grouped_instruments else (52, 52, 8)
        combined = 2 * instrument_channels + auxiliary_channels
        self.inception_short = nn.Conv2d(combined, inception_channels, 1)
        self.inception_long = nn.Conv2d(combined, inception_channels, 1)
        self.short_conv = _CausalConv(inception_channels, 3, negative_slope)
        self.long_conv = _CausalConv(inception_channels, 5, negative_slope)
        self.pool = nn.MaxPool2d((3, 1), stride=1)
        self.pool_projection = nn.Conv2d(combined, inception_channels, 1)
        self.activation = nn.LeakyReLU(negative_slope)
        if isinstance(extra_feature_names, (str, bytes)) or not isinstance(
            extra_feature_names, Sequence
        ):
            raise ValueError("extra feature names must be an ordered sequence")
        if any(
            type(size) is not int or size <= 0 for size in (extra_hidden_size, extra_output_size)
        ):
            raise ValueError("extra branch sizes must be positive integers")
        self.extra_branch = (
            _CausalFeatureBranch(extra_feature_names, extra_hidden_size, extra_output_size)
            if extra_feature_names
            else None
        )
        self.lstm = nn.LSTM(
            3 * inception_channels + (extra_output_size if self.extra_branch is not None else 0),
            hidden_size,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_size, 2)
        self.fast_head = (
            nn.Sequential(
                nn.Linear(self.lstm.input_size, fast_head_hidden_size),
                nn.LeakyReLU(negative_slope),
                _ZeroInitializedLinear(fast_head_hidden_size, 2),
            )
            if use_fast_head
            else None
        )
        self._cache_shapes = [shape for branch in self.encoders for shape in branch.state_shapes]
        self._cache_shapes += [
            (inception_channels, 2, 1),
            (inception_channels, 4, 1),
            (combined, 2, 1),
        ]
        if self.extra_branch is not None:
            self._cache_shapes.append((1, 1, self.extra_branch.state_size))

    def initial_state(self, batch_size: int) -> tuple[torch.Tensor, ...]:
        """Creates independent, zero-filled states on the network's device/dtype."""
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        parameter = next(self.parameters())
        caches = tuple(parameter.new_zeros(batch_size, *shape) for shape in self._cache_shapes)
        return caches + tuple(
            parameter.new_zeros(1, batch_size, self.hidden_size) for _ in range(2)
        )

    def detach_state(self, state: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        """Preserves all context values while truncating the backward graph."""
        return tuple(value.detach() for value in state)

    def clone_state(self, state: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        """Copies all detached convolution caches and recurrent values."""
        return tuple(value.detach().clone() for value in state)

    def state_isfinite(self, state: tuple[torch.Tensor, ...]) -> torch.Tensor:
        """Checks the architecture-specific state without CPU transfers."""
        return torch.stack([torch.isfinite(value).all() for value in state]).all()

    def forward(
        self, features: torch.Tensor, state: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """Maps [B,T,112] and cached past inputs to [B,T,2] and next states."""
        extra, extra_state = None, None
        if self.extra_branch is not None:
            extra, extra_state = self.extra_branch(features, state[-3])
        features = features.index_select(-1, self.permutation)
        branches, next_state = [], []
        offset = 0
        for branch, part in zip(
            self.encoders, features.split(self._branch_widths, dim=-1), strict=True
        ):
            count = len(branch.state_shapes)
            output, caches = branch(part, state[offset : offset + count])
            offset += count
            branches.append(output)
            next_state.extend(caches)
        combined = torch.cat(branches, dim=1)
        short, short_state = self.short_conv(
            self.activation(self.inception_short(combined)), state[offset]
        )
        long, long_state = self.long_conv(
            self.activation(self.inception_long(combined)), state[offset + 1]
        )
        pool_context = torch.cat((state[offset + 2], combined), dim=2)
        pooled = self.activation(self.pool_projection(self.pool(pool_context)))
        inception = torch.cat((short, long, pooled), dim=1).squeeze(-1).transpose(1, 2)
        if extra is not None:
            inception = torch.cat((inception, extra), dim=-1)
        output, (h, c) = self.lstm(inception, (state[-2], state[-1]))
        next_state = tuple(next_state) + (
            short_state,
            long_state,
            pool_context[:, :, -2:, :],
        )
        if extra_state is not None:
            next_state += (extra_state,)
        prediction = self.head(output)
        if self.fast_head is not None:
            prediction = prediction + self.fast_head(inception)
        return prediction, next_state + (h, c)


class DeepLOBPredictor(BasePredictor):
    """Independent CPU snapshot with all convolution and LSTM states."""

    def __init__(self, network: DeepLOBNetwork) -> None:
        self.network = deepcopy(network).cpu().eval()
        self.reset()

    def reset(self) -> None:
        """Starts a new independent batch with all configured states zeroed."""
        self.state = self.network.initial_state(1)

    def predict_step(self, features: np.ndarray) -> np.ndarray:
        """Processes one canonical feature vector and returns two raw float32 values."""
        features = np.asarray(features, dtype=np.float32)
        if features.shape != (112,) or not np.isfinite(features).all():
            raise ValueError("expected 112 finite canonical features")
        with torch.inference_mode():
            output, state = self.network(torch.from_numpy(features.copy())[None, None], self.state)
        value = output[0, 0].numpy().copy()
        if not np.isfinite(value).all() or not all(torch.isfinite(v).all() for v in state):
            raise ValueError("nonfinite model output or state")
        self.state = state
        return value


class DeepLOBModel(PyTorchModel):
    """Connects causal DeepLOB to shared training, artifacts and prediction.

    The external schema is always the canonical 112 columns. Internal permutation
    and optional identity-initialized projections are saved as network weights.
    """

    model_kind = "deeplob"

    def __init__(
        self,
        conv_channels: int = 16,
        instrument_channels: int = 32,
        auxiliary_channels: int = 16,
        inception_channels: int = 64,
        hidden_size: int = 64,
        use_projection: bool = True,
        negative_slope: float = 0.01,
        input_size: int = 112,
        output_size: int = 2,
        early_temporal_layers: int = 2,
        late_temporal_layers: int = 2,
        auxiliary_encoder: str = "cnn",
        grouped_instruments: bool = False,
        extra_feature_names: Sequence[str] = (),
        extra_hidden_size: int = 32,
        extra_output_size: int = 16,
        feature_compile: str = "compile",
        use_fast_head: bool = False,
        fast_head_hidden_size: int = 32,
    ) -> None:
        if output_size != 2:
            raise ValueError("Connectome requires two outputs")
        architecture = dict(
            conv_channels=conv_channels,
            instrument_channels=instrument_channels,
            auxiliary_channels=auxiliary_channels,
            inception_channels=inception_channels,
            hidden_size=hidden_size,
            use_projection=use_projection,
            negative_slope=negative_slope,
            input_size=input_size,
            early_temporal_layers=early_temporal_layers,
            late_temporal_layers=late_temporal_layers,
            auxiliary_encoder=auxiliary_encoder,
            grouped_instruments=grouped_instruments,
        )
        network = DeepLOBNetwork(
            **architecture,
            extra_feature_names=extra_feature_names,
            extra_hidden_size=extra_hidden_size,
            extra_output_size=extra_output_size,
            use_fast_head=use_fast_head,
            fast_head_hidden_size=fast_head_hidden_size,
        )
        if extra_feature_names:
            architecture.update(
                extra_feature_names=list(extra_feature_names),
                extra_hidden_size=extra_hidden_size,
                extra_output_size=extra_output_size,
            )
        if use_fast_head:
            architecture.update(
                use_fast_head=use_fast_head,
                fast_head_hidden_size=fast_head_hidden_size,
            )
        super().__init__(network, architecture | {"output_size": output_size})
        self.feature_columns = tuple(FEATURE_COLUMNS)
        self.feature_compile = feature_compile

    @property
    def feature_compile(self) -> str:
        """Returns the runtime mode, retaining eager behavior for old artifacts."""
        options = self.resolved_config.get("runtime", {})
        if not isinstance(options, dict):
            raise ValueError("invalid DeepLOB runtime configuration")
        value = options.get("feature_compile", "off")
        if type(value) is not str or value not in {"off", "compile", "compile_cuda_graphs"}:
            raise ValueError("feature_compile must be off, compile or compile_cuda_graphs")
        return value

    @feature_compile.setter
    def feature_compile(self, value: str) -> None:
        if type(value) is not str or value not in {"off", "compile", "compile_cuda_graphs"}:
            raise ValueError("feature_compile must be off, compile or compile_cuda_graphs")
        options = self.resolved_config.get("runtime", {})
        if not isinstance(options, dict):
            raise ValueError("invalid DeepLOB runtime configuration")
        self.resolved_config = {
            **self.resolved_config,
            "runtime": {**options, "feature_compile": value},
        }
        self._feature_compiler = None
        self._feature_compile_failed = False
        self._feature_compile_reported = False

    def fit(
        self,
        train_data: Iterable[SequenceBatch],
        *,
        val_data: Iterable[SequenceBatch] | None = None,
        training: TrainingConfig,
        checkpoint_dir: Path | None = None,
    ) -> Self:
        """Starts a fresh compilation session around the shared training loop."""
        self._feature_compiler = None
        self._feature_compile_failed = self._feature_compile_reported = False
        try:
            return super().fit(
                train_data, val_data=val_data, training=training, checkpoint_dir=checkpoint_dir
            )
        finally:
            self._feature_compiler = None

    def validate_input_schema(
        self, input_size: int, feature_columns: Sequence[str] | None = None
    ) -> None:
        """Rejects incompatible width or named columns before training/loading."""
        if feature_columns is not None and tuple(feature_columns) != tuple(FEATURE_COLUMNS):
            raise ValueError("DeepLOB requires canonical feature column order")
        super().validate_input_schema(input_size, feature_columns)

    def create_predictor(self) -> DeepLOBPredictor:
        """Creates an independent CPU snapshot of fitted or loaded weights."""
        if not self.fitted:
            raise ValueError("fit or load the model before prediction")
        return DeepLOBPredictor(self.network)

    def predict(self, data: Iterable[SequenceBatch]) -> Iterator[PredictionBatch]:
        """Predicts complete batches with independent streaming states."""
        return self._predict_recurrent(data)

    def fit_batch(
        self,
        batches: tuple[SequenceBatch, ...],
        *,
        optimizer: torch.optim.Optimizer,
        training: TrainingConfig,
        collect_predictions: bool = True,
        epoch: int = 0,
    ) -> BatchTrainingResult:
        """Trains one group using the common causal recurrent chunk recipe."""
        branch = self.network.extra_branch
        parameter = next(self.network.parameters())
        mode = self.feature_compile
        eligible = (
            mode != "off"
            and parameter.device.type == "cuda"
            and branch is not None
            and training.chunk_length > 1
            and not self._feature_compile_failed
        )
        if not self._feature_compile_reported:
            _logger.info(
                "DeepLOB feature_compile requested=%s effective=%s",
                mode,
                "pending full chunk" if eligible else "off",
            )
            self._feature_compile_reported = True
        adapter = None
        if eligible and len(batches) == training.batch_size:
            key = (
                id(branch),
                parameter.device,
                parameter.dtype,
                mode,
                training.batch_size,
                training.chunk_length,
            )
            if self._feature_compiler is None or self._feature_compiler[0] != key:
                shape = (training.batch_size, training.chunk_length, self.input_size)
                self._feature_compiler = (key, _CompiledFeatureChunk(branch, mode, shape))
            adapter = self._feature_compiler[1]
        previous = vars(branch).get("_features_chunk") if adapter is not None else None
        if adapter is not None:
            branch._features_chunk = adapter
        try:
            return fit_recurrent_batch(
                getattr(self, "_execution_network", self.network),
                batches,
                optimizer=optimizer,
                training=training,
                collect_predictions=collect_predictions,
                epoch=epoch,
            )
        finally:
            if adapter is not None:
                self._feature_compile_failed = adapter.disabled
                if previous is None:
                    del branch._features_chunk
                else:
                    branch._features_chunk = previous
