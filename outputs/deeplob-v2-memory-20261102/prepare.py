"""Throwaway, exact-weight DeepLOB v2 inference experiments; no training."""

import copy
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from torch.nn import functional as F

from hft.data import SequenceDataset
from hft.models import load_model
from hft.models.deeplob import _CausalConv
from hft.submission.export import _FlatDeepLOB


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
SOURCE = Path('/home/andrey/.cache/connectome-deeplob-check/benchmark-75wwm1vs/v2')


class CachedTemporal(nn.Module):
    """Schedule each input's contributions to current and future causal outputs.

    This keeps future sums instead of past raw inputs. Multiplication count is
    unchanged: different temporal taps have different weights. The experiment
    tests layout and kernel effects, not a promised arithmetic reduction.
    """

    def __init__(self, original):
        super().__init__()
        conv = original.conv
        self.groups = conv.groups
        self.channels = conv.out_channels
        self.kernel = conv.kernel_size[0]
        self.history = self.kernel - 1
        per_group = self.channels // self.groups
        weight = conv.weight.detach().reshape(
            self.groups, per_group, conv.in_channels // self.groups, self.kernel
        )
        packed = weight.flip(-1).permute(0, 3, 1, 2).contiguous()
        self.register_buffer('packed', packed.reshape(
            self.groups * self.kernel * per_group,
            conv.in_channels // self.groups, 1, 1
        ))
        self.register_buffer('bias', conv.bias.detach().reshape(1, self.channels, 1, 1))
        self.activation = copy.deepcopy(original.activation)

    def forward(self, features, state):
        projected = F.conv2d(features, self.packed, groups=self.groups)
        projected = projected.reshape(1, self.groups, self.kernel, self.channels // self.groups)
        projected = projected.permute(0, 1, 3, 2).reshape(1, self.channels, self.kernel, 1)
        output = self.activation(projected[:, :, :1] + state[:, :, :1] + self.bias)
        shifted = torch.cat((state[:, :, 1:], torch.zeros_like(state[:, :, :1])), dim=2)
        return output, shifted + projected[:, :, 1:]


class StepConv(nn.Module):
    """Specialize valid Conv2d for a fixed single-event streaming graph."""

    def __init__(self, original):
        super().__init__()
        self.groups = original.groups
        self.out_channels = original.out_channels
        self.in_group = original.in_channels // self.groups
        self.out_group = self.out_channels // self.groups
        self.kh, self.kw = original.kernel_size
        self.stride = original.stride[1]
        self.register_buffer('packed', original.weight.detach().reshape(
            self.groups, self.out_group, self.in_group * self.kh * self.kw
        ).transpose(1, 2).contiguous())
        self.register_buffer('bias', original.bias.detach().reshape(1, self.groups, 1, self.out_group))

    def forward(self, x):
        if self.kh > 1:
            patches = x.reshape(1, self.groups, 1, self.in_group * self.kh)
            width = 1
        else:
            width = (x.shape[-1] - self.kw) // self.stride + 1
            # Explicit indices avoid legacy ONNX export's incorrect layout for
            # Tensor.unfold on these singleton-time grouped spatial tensors.
            indices = (torch.arange(width, device=x.device)[:, None] * self.stride
                       + torch.arange(self.kw, device=x.device)[None]).flatten()
            patches = x.index_select(-1, indices).reshape(
                1, self.groups, self.in_group, width, self.kw
            ).permute(0, 1, 3, 2, 4)
            patches = patches.reshape(1, self.groups, width, self.in_group * self.kw)
        result = torch.matmul(patches, self.packed) + self.bias
        return result.permute(0, 1, 3, 2).reshape(1, self.out_channels, 1, width)


def replace_modules(parent, kind):
    for name, child in list(parent.named_children()):
        if kind == 'cached' and isinstance(child, _CausalConv):
            setattr(parent, name, CachedTemporal(child))
        elif kind == 'step' and isinstance(child, nn.Conv2d):
            setattr(parent, name, StepConv(child))
        else:
            replace_modules(child, kind)


def export_network(network, path):
    state = network.initial_state(1)
    torch.onnx.export(
        _FlatDeepLOB(network).eval(), (torch.zeros(1, 1, 112), *state), str(path),
        input_names=['features', *[f'state_{i}' for i in range(len(state))]],
        output_names=['prediction', *[f'next_state_{i}' for i in range(len(state))]],
        opset_version=17, dynamo=False, external_data=False,
    )
    onnx.checker.check_model(onnx.load(path))


def runtime_source(name, original):
    if name == 'reuse_masks':
        original = original.replace(
            'self._source = 0',
            'self._input_finite = np.empty((112,), dtype=np.bool_)\n'
            '        self._prediction_finite = np.empty((1, 1, 2), dtype=np.bool_)\n'
            '        self._state_finite = np.empty(self._storage[0].shape, dtype=np.bool_)\n'
            '        self._source = 0',
        )
        original = original.replace(
            'np.isfinite(self.prediction).all()',
            'np.isfinite(self.prediction, out=self._prediction_finite).all()',
        ).replace(
            'np.isfinite(self._storage[target]).all()',
            'np.isfinite(self._storage[target], out=self._state_finite).all()',
        ).replace(
            'np.isfinite(state).all()',
            'np.isfinite(state, out=self._input_finite).all()',
        )
    if name == 'arena_8m':
        registration = (
            '\n_arena_info = ort.OrtMemoryInfo("Cpu", ort.OrtAllocatorType.ORT_ARENA_ALLOCATOR, '
            '0, ort.OrtMemType.DEFAULT)\n'
            'ort.create_and_register_allocator(_arena_info, ort.OrtArenaCfg(67108864, 0, 8388608, -1))\n'
        )
        original = original.replace('\n\nclass PredictionModel:', registration + '\nclass PredictionModel:')
        original = original.replace(
            'options = ort.SessionOptions()',
            'options = ort.SessionOptions()\n'
            '        options.enable_cpu_mem_arena = True\n'
            '        options.enable_mem_pattern = True\n'
            '        options.add_session_config_entry("session.use_env_allocators", "1")',
        )
    if name == 'prepared_ort':
        original = original.replace('root / "model.onnx"', 'root / "model.ort"')
    return original


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    original = (PROJECT / 'src/hft/submission/runtime.py').read_text()
    metadata = (SOURCE / 'extracted/deployment.json').read_text()
    model = load_model(SOURCE / 'artifact')
    assert model.architecture['late_temporal_layers'] == 2
    assert model.architecture['grouped_instruments'] is True
    assert model.architecture['inception_channels'] == 64
    variants = ['baseline', 'reuse_masks', 'arena_8m', 'prepared_ort', 'cached_temporal', 'step_matmul']
    for name in variants:
        folder = ROOT / name
        folder.mkdir(exist_ok=True)
        (folder / 'solution.py').write_text(runtime_source(name, original))
        (folder / 'deployment.json').write_text(metadata)
        if name in ('cached_temporal', 'step_matmul'):
            network = copy.deepcopy(model.network).eval()
            replace_modules(network, 'cached' if name == 'cached_temporal' else 'step')
            export_network(network, folder / 'model.onnx')
        else:
            shutil.copyfile(SOURCE / 'extracted/model.onnx', folder / 'model.onnx')
        if name == 'prepared_ort':
            options = ort.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            options.optimized_model_filepath = str(folder / 'model.ort')
            options.add_session_config_entry('session.save_model_format', 'ORT')
            ort.InferenceSession(str(folder / 'model.onnx'), options, providers=['CPUExecutionProvider'])
        print('Prepared', name, flush=True)
    dataset = SequenceDataset(PROJECT / 'data/valid.parquet', max_sequences=5)
    batches = list(dataset)
    np.save(ROOT / 'features.npy', np.stack([b.features for b in batches]), allow_pickle=False)
    weights = SOURCE / 'artifact/weights.pt'
    manifest = dict(
        purpose='Throwaway inference experiment, no training, no production integration',
        source_weights=str(weights), weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
        weights_provenance='Fixed v2 weights trained on one synthetic batch in previous smoke experiment',
        dataset=str(dataset.path), seq_ids=[b.seq_ix for b in batches],
        input_shape=[5, 20000, 112], variants=variants,
        original_runtime_sha256=hashlib.sha256(original.encode()).hexdigest(),
        cpu='AMD Ryzen 5 5600H', python=os.sys.version, torch=torch.__version__, onnxruntime=ort.__version__,
    )
    (ROOT / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
