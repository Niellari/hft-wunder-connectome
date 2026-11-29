"""Minimal real-data checks before the long, full-data research series."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import run
import torch
from omegaconf import OmegaConf

OUT = Path(__file__).resolve().parent


def main():
    cfg = OmegaConf.load(OUT / "config.yaml")
    run.setup(cfg)
    root = Path(cfg.project_root)
    batches = tuple(run.SequenceDataset(root / cfg.data.train, max_sequences=2))
    checks = []
    for variant in cfg.variants:
        # Arrange
        context = run.Experiment(cfg, variant, 42, OUT / "smoke" / variant, 2)
        run.CONTEXT = context
        model = run.GRUModel()
        model.reset_parameters(42)
        model.network.to("cuda").train()
        training = run.TrainingConfig(
            **{**OmegaConf.to_container(cfg.training), "chunk_length": context.arm.chunk_length}
        )
        optimizer = torch.optim.AdamW(model.network.parameters(), lr=training.learning_rate)
        before = run.parameter_hash(model)

        # Act
        result = run.fit_group(
            model.network, batches, optimizer=optimizer, training=training, epoch=1
        )

        # Assert
        expected_steps = 79 if context.arm.update_span == 256 else 20
        assert result.statistics.updates == expected_steps
        assert context.steps == expected_steps
        assert run.parameter_hash(model) != before
        assert len(result.predictions) == 2
        assert all(np.isfinite(value).all() for value in result.predictions)
        assert all(torch.isfinite(value).all() for value in model.network.parameters())
        checks.append(dict(variant=variant, optimizer_steps=expected_steps, status="passed"))

    # Arrange: accumulation must normalize once across the whole update window.
    p = torch.tensor([[1.0, 0.4], [-1.0, 2.0], [0.0, 0.2]], requires_grad=True)
    y = torch.tensor([[4.0, 0.5], [-1.0, -1.0], [0.3, 0.0]])
    w = y.clamp(-2, 2).abs()
    denominator = w.sum(0)

    # Act
    full = run.weighted_piece(p, y, w, denominator)
    full_gradient = torch.autograd.grad(full, p, retain_graph=True)[0]
    accumulated = run.weighted_piece(p[:1], y[:1], w[:1], denominator)
    accumulated = accumulated + run.weighted_piece(p[1:], y[1:], w[1:], denominator)
    accumulated_gradient = torch.autograd.grad(accumulated, p)[0]

    # Assert
    torch.testing.assert_close(accumulated, full)
    torch.testing.assert_close(accumulated_gradient, full_gradient)
    assert not torch.isclose(full, run.weighted_piece(p, y.clamp(-2, 2), w, denominator))

    # Arrange: shared input windows preserve state but truncate only gradients.
    model = run.GRUModel()
    model.reset_parameters(42)
    model.network.to("cuda")
    model.fitted = True
    context = run.Experiment(cfg, "baseline", 42, OUT / "smoke" / "reference", 2)
    run.CONTEXT = context
    reference_model = deepcopy(model)
    training = run.TrainingConfig(**OmegaConf.to_container(cfg.training))
    old_optimizer = torch.optim.AdamW(reference_model.network.parameters(), lr=0.001)
    new_optimizer = torch.optim.AdamW(model.network.parameters(), lr=0.001)

    # Act
    old = run.ORIGINAL_FIT_GROUP(
        reference_model.network, batches, optimizer=old_optimizer, training=training
    )
    new = run.fit_group(model.network, batches, optimizer=new_optimizer, training=training, epoch=1)

    # Assert
    assert old.statistics.updates == new.statistics.updates
    max_error = max(
        float((a - b).abs().max())
        for a, b in zip(
            model.network.parameters(), reference_model.network.parameters(), strict=True
        )
    )
    assert max_error < 5e-5, max_error

    # Arrange
    model.network.eval()

    # Act
    grouped = list(run.predict_grouped(model, batches))
    original = list(run.ORIGINAL_PREDICT(model, batches))

    # Assert
    prediction_error = 0.0
    for a, b in zip(grouped, original, strict=True):
        np.testing.assert_allclose(a.predictions, b.predictions, atol=1e-5, rtol=1e-5)
        prediction_error = max(prediction_error, float(np.abs(a.predictions - b.predictions).max()))

    # Arrange
    context = run.Experiment(cfg, "cosine_lr", 42, OUT / "smoke" / "schedule", 10607)

    # Act
    rates = [context.learning_rate(epoch, 0) for epoch in range(1, 8)]
    update_counts = [
        run.Experiment(cfg, name, 42, OUT / "smoke" / name, 10607).steps_per_epoch
        for name in ("chunk256_accum4", "chunk512_accum2", "chunk1024")
    ]

    # Assert
    assert all(a >= b for a, b in zip(rates, rates[1:]))
    assert rates[0] == 0.001 and abs(rates[-1] - 1e-5) < 1e-12
    assert update_counts == [6640, 6640, 6640]

    # Arrange: exercise the actual fit loop, epoch observer and checkpoint resume.
    small = OmegaConf.create(OmegaConf.to_container(cfg))
    small.training.epochs = 2
    small.selection.maximum_epochs = 2
    small.selection.minimum_epochs = 2
    small.selection.patience = 2
    reference = json.loads((root / cfg.reference_report).read_text())
    valid = run.SequenceDataset(root / cfg.data.valid, mask_path=root / cfg.data.valid_mask)
    valid = valid.select(reference["protocol"]["discovery"][:2])
    train = run.SequenceDataset(root / cfg.data.train, max_sequences=2)
    full_path = OUT / "smoke" / "fit-integration"
    context = run.Experiment(small, "baseline", 42, full_path, 2)
    run.CONTEXT = context
    run.training_module._experiment_epoch_end = context.epoch_end
    run.gru_module.fit_recurrent_batch = run.fit_group
    run.GRUModel.predict = run.predict_grouped
    model = run.GRUModel()

    # Act
    model.fit(
        train,
        val_data=valid,
        training=run.TrainingConfig(**OmegaConf.to_container(small.training)),
        checkpoint_dir=full_path / "checkpoints",
    )
    resumed = run.load_model(full_path / "checkpoints" / "batch-0000000002")
    resume_context = run.Experiment(small, "baseline", 42, OUT / "smoke" / "resume", 2)
    resume_context.steps = resumed._resume_state.optimizer_steps
    run.CONTEXT = resume_context
    run.training_module._experiment_epoch_end = resume_context.epoch_end
    resumed.fit(
        train,
        val_data=valid,
        training=run.TrainingConfig(**OmegaConf.to_container(small.training)),
        checkpoint_dir=OUT / "smoke" / "resume" / "checkpoints",
    )

    # Assert
    assert len(model.history) == len(resumed.history) == 2
    assert context.steps == resume_context.steps == 158
    assert run.parameter_hash(model) == run.parameter_hash(resumed)
    assert model.selected_epoch == resumed.selected_epoch
    report = dict(
        status="passed",
        real_train_batches=2,
        checks=checks,
        baseline_weight_max_error=max_error,
        grouped_prediction_max_error=prediction_error,
        accumulated_loss_and_gradient_match=True,
        equal_chunk_optimizer_steps_per_epoch=update_counts,
        fit_epoch_observer_and_exact_resume=True,
    )
    run.write_json(OUT / "preflight.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
