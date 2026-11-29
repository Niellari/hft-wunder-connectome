"""Throwaway ablation: postpone reporting copies, preserve all optimizer math."""

import argparse
import ast
import gc
import hashlib
import inspect
import json
import logging
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pyarrow as pa
import torch
from omegaconf import OmegaConf

from hft.data import SequenceDataset
from hft.models import TrainingConfig, deeplob, load_model, training

ROOT = Path(__file__).resolve().parent
ORIGINAL = training.fit_recurrent_batch


def write(name, value):
    path = ROOT / name
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def build_variant(name):
    """Transform only prediction copies and reporting scalar extraction."""
    tree = ast.parse(inspect.getsource(ORIGINAL))
    delay_stats = name in {"deferred_stats", "deferred_both"}
    delay_predictions = name in {"deferred_predictions", "deferred_both"}

    class Change(ast.NodeTransformer):
        def visit_Assign(self, node):
            if delay_predictions and ast.unparse(node.targets[0]) == "predictions":
                return ast.parse("""predictions = (
                    torch.empty(
                        (len(batches), len(batches[0].steps), 2),
                        device=device, dtype=torch.float32
                    )
                    if collect_predictions else None
                )""").body[0]
            return self.generic_visit(node)

        def visit_If(self, node):
            if delay_predictions and ast.unparse(node.test) == "predictions is not None":
                return ast.parse("""if predictions is not None:
                    predictions[:, start:stop].copy_(output.detach())
                """).body[0]
            return self.generic_visit(node)

        def visit_Expr(self, node):
            if (
                delay_stats
                and isinstance(node.value, ast.Call)
                and ast.unparse(node.value.func) == "statistics.add_step"
            ):
                return ast.parse(
                    """deferred.append((loss.detach(), selected.sum(), gradient_norm.detach()))"""
                ).body[0]
            return self.generic_visit(node)

    tree = Change().visit(tree)
    function = tree.body[0]
    function.name = f"fit_{name}"
    if delay_stats:
        function.body.insert(1, ast.parse("deferred = []").body[0])
        finalize = ast.parse("""if deferred:
            losses = torch.stack([value[0] for value in deferred]).cpu().tolist()
            counts = torch.stack([value[1] for value in deferred]).cpu().tolist()
            norms = torch.stack([value[2] for value in deferred]).cpu().tolist()
            for loss_value, count, norm in zip(losses, counts, norms, strict=True):
                statistics.add_step(loss_value, count * 2, norm, training.gradient_clip)
        """).body
        function.body[-1:-1] = finalize
    if delay_predictions:
        finalize = ast.parse("""if predictions is not None:
            host_predictions = predictions.cpu().numpy()
            predictions = tuple(value.copy() for value in host_predictions)
        """).body
        function.body[-1:-1] = finalize
    ast.fix_missing_locations(tree)
    namespace = vars(training).copy()
    exec(compile(tree, str(ROOT / f"{name}.py.snapshot"), "exec"), namespace)
    (ROOT / f"{name}.py.snapshot").write_text(ast.unparse(tree) + "\n")
    return namespace[function.name]


def helpers(cfg):
    return {name: ORIGINAL if name == "original" else build_variant(name) for name in cfg.variants}


def setup():
    cfg = OmegaConf.load(ROOT / "config.yaml")
    torch.set_num_threads(cfg.threads)
    torch.set_num_interop_threads(1)
    pa.set_cpu_count(cfg.arrow_threads)
    pa.set_io_thread_count(1)
    torch.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = cfg.allow_tf32
    torch.backends.cudnn.allow_tf32 = cfg.allow_tf32
    torch.backends.cudnn.benchmark = False
    training._logger.setLevel(logging.WARNING)
    return cfg


def dataset(cfg):
    return SequenceDataset(Path(cfg.project_root) / cfg.data).sample(
        cfg.group_size * cfg.groups, cfg.seed
    )


def model(cfg, device, initial=None):
    result = load_model(Path(cfg.project_root) / cfg.artifact)
    result.feature_compile = cfg.feature_compile
    result.network.to(device).train()
    if initial is not None:
        result.network.load_state_dict(initial)
    return result


def recipe(cfg, device, group_size=None, chunk_length=None):
    return TrainingConfig(
        device=device,
        batch_size=group_size or cfg.group_size,
        chunk_length=chunk_length or cfg.chunk_length,
        learning_rate=cfg.learning_rate,
        gradient_clip=cfg.gradient_clip,
        log_every_sequences=0,
    )


def execute(helper, owner, batches, optimizer, settings):
    previous = deeplob.fit_recurrent_batch
    deeplob.fit_recurrent_batch = helper
    try:
        return owner.fit_batch(
            batches, optimizer=optimizer, training=settings, collect_predictions=True
        )
    finally:
        deeplob.fit_recurrent_batch = previous


def digest_update(owner, optimizer):
    digest = hashlib.sha256()
    values = list(owner.network.state_dict().values())
    values += [p.grad for p in owner.network.parameters() if p.grad is not None]
    for state in optimizer.state.values():
        values += [v for v in state.values() if isinstance(v, torch.Tensor)]
    for value in values:
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def probe(cfg, device):
    """Verify every optimizer step, returned predictions and Python statistics."""
    torch.backends.cudnn.deterministic = True
    variants = helpers(cfg)
    source = dataset(cfg)
    count = 1 if device == "cpu" else cfg.group_size
    batches = tuple(source.select(list(source.sequence_ids[:count])))
    initial_model = model(cfg, device)
    initial = {k: v.detach().cpu().clone() for k, v in initial_model.network.state_dict().items()}
    del initial_model
    reference = None
    report = {}
    for name, helper in variants.items():
        owner = model(cfg, device, initial)
        optimizer = torch.optim.AdamW(
            owner.network.parameters(), lr=cfg.learning_rate, weight_decay=0
        )
        traces = []
        hook = optimizer.register_step_post_hook(
            lambda opt, args, kwargs, current=owner, trace=traces: trace.append(
                digest_update(current, opt)
            )
        )
        result = execute(
            helper,
            owner,
            batches,
            optimizer,
            recipe(
                cfg,
                device,
                group_size=count,
                chunk_length=cfg.probe_cpu_chunk_length if device == "cpu" else cfg.chunk_length,
            ),
        )
        hook.remove()
        observations = dict(
            traces=traces,
            predictions=np.stack(result.predictions),
            statistics=result.statistics.to_state(),
        )
        if reference is None:
            reference = observations
        exact_predictions = np.array_equal(observations["predictions"], reference["predictions"])
        exact_steps = traces == reference["traces"]
        exact_statistics = observations["statistics"] == reference["statistics"]
        report[name] = dict(
            steps=len(traces),
            exact_step_gradients_weights_adamw=exact_steps,
            exact_predictions=exact_predictions,
            exact_statistics=exact_statistics,
            prediction_max_abs=float(
                np.max(np.abs(observations["predictions"] - reference["predictions"]))
            ),
        )
        print("PROBE", device, name, report[name], flush=True)
        if not (exact_steps and exact_predictions and exact_statistics):
            raise AssertionError(f"{name} differs from reference on {device}")
        del observations, owner, optimizer, result
        gc.collect()
    write(
        f"{device}-probe.json",
        dict(passed=True, variants=report, real_batch_ids=list(source.sequence_ids[:count])),
    )


def sync():
    torch.cuda.synchronize()


def benchmark(cfg):
    """Paired rotating-order full-group timings; all reporting flushes included."""
    torch.backends.cudnn.deterministic = False
    variants = helpers(cfg)
    owners = {name: model(cfg, "cuda") for name in variants}
    initial = {
        k: v.detach().cpu().clone()
        for k, v in next(iter(owners.values())).network.state_dict().items()
    }
    source = dataset(cfg)
    ids = list(source.sequence_ids)
    settings = recipe(cfg, "cuda")
    names = list(variants)
    batches = tuple(source.select(ids[: cfg.group_size]))
    for name in names:
        optimizer = torch.optim.AdamW(
            owners[name].network.parameters(), lr=cfg.learning_rate, weight_decay=0
        )
        execute(variants[name], owners[name], batches, optimizer, settings)
        sync()
        if owners[name]._feature_compile_failed:
            raise AssertionError("feature compilation failed")
        print("WARMED", name, flush=True)
    del optimizer, batches
    per_group, totals = [], {name: [] for name in names}
    peak_allocated, peak_reserved = ({name: 0.0 for name in names} for _ in range(2))
    for repeat in range(cfg.repeats):
        optimizers = {}
        for name in names:
            owners[name].network.load_state_dict(initial)
            for parameter in owners[name].network.parameters():
                parameter.grad = None
            optimizers[name] = torch.optim.AdamW(
                owners[name].network.parameters(), lr=cfg.learning_rate, weight_decay=0
            )
        repeat_totals = {name: 0.0 for name in names}
        for group in range(cfg.groups):
            batches = tuple(
                source.select(ids[group * cfg.group_size : (group + 1) * cfg.group_size])
            )
            rotation = (repeat + group) % len(names)
            measured = {}
            for name in names[rotation:] + names[:rotation]:
                gc.collect()
                sync()
                torch.cuda.reset_peak_memory_stats()
                start = perf_counter()
                result = execute(variants[name], owners[name], batches, optimizers[name], settings)
                sync()
                seconds = perf_counter() - start
                measured[name] = seconds
                repeat_totals[name] += seconds
                peak_allocated[name] = max(
                    peak_allocated[name], torch.cuda.max_memory_allocated() / 1024**2
                )
                peak_reserved[name] = max(
                    peak_reserved[name], torch.cuda.max_memory_reserved() / 1024**2
                )
                print("GROUP", repeat, group, name, seconds, flush=True)
                del result
            per_group.append(dict(repeat=repeat, group=group, seconds=measured))
            del batches
        for name in names:
            totals[name].append(repeat_totals[name])
        write("partial.json", dict(seconds=totals, per_group=per_group))
    write(
        "benchmark.json",
        dict(
            seconds=totals,
            medians={n: median(v) for n, v in totals.items()},
            per_group=per_group,
            peak_allocated_mib=peak_allocated,
            peak_reserved_mib=peak_reserved,
            memory_scope="all four models resident; paired transient overhead only",
            events_per_pass=len(ids) * 20000,
            real_batch_ids=ids,
            compilation_failed={n: owners[n]._feature_compile_failed for n in names},
        ),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["cpu-probe", "gpu"])
    args = parser.parse_args()
    cfg = setup()
    paths = [
        "src/hft/models/training.py",
        "src/hft/models/deeplob.py",
        "src/hft/models/progress.py",
        str(Path(__file__).relative_to(Path(cfg.project_root))),
    ]
    hashes = {
        p: hashlib.sha256((Path(cfg.project_root) / p).read_bytes()).hexdigest() for p in paths
    }
    write(
        f"{args.phase}-manifest.json",
        dict(
            torch=torch.__version__,
            source_sha256=hashes,
            configuration=OmegaConf.to_container(cfg, resolve=True),
        ),
    )
    if args.phase == "cpu-probe":
        probe(cfg, "cpu")
    else:
        probe(cfg, "cuda")
        benchmark(cfg)


if __name__ == "__main__":
    main()
