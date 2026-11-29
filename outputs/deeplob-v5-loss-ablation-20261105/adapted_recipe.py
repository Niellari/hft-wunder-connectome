def fit_recurrent_batch(
    network: nn.Module,
    batches: tuple[SequenceBatch, ...],
    *,
    optimizer: torch.optim.Optimizer,
    training: TrainingConfig,
    collect_predictions: bool = True,
    epoch: int = 0,
) -> BatchTrainingResult:
    """Trains causal chunks, flushing CUDA reporting at the group boundary.

    Returned predictions and statistics are CPU values. CUDA buffers contain
    detached observations only; loss, clipping and optimizer updates still run
    on every selected chunk, including their existing finite-value checks.
    """
    from .progress import TrainingStatistics

    if not batches:
        raise ValueError("training requires a nonempty group")
    for batch in batches:
        batch.validate()
        if batch.targets is None:
            raise ValueError("training requires targets")
    device = next(network.parameters()).device
    defer_reporting = device.type == "cuda"
    predictions = (
        tuple(np.empty(batch.targets.shape, np.float32) for batch in batches)
        if collect_predictions and not defer_reporting
        else None
    )
    cuda_predictions = (
        torch.empty(
            (len(batches), len(batches[0].steps), batches[0].targets.shape[-1]),
            device=device,
            dtype=torch.float32,
        )
        if collect_predictions and defer_reporting
        else None
    )
    deferred_statistics = []
    statistics = TrainingStatistics()
    hidden = network.initial_state(len(batches))
    for start in range(0, len(batches[0].steps), training.chunk_length):
        stop = min(start + training.chunk_length, len(batches[0].steps))
        x = torch.from_numpy(np.stack([batch.features[start:stop] for batch in batches])).to(device)
        output, hidden = network(x, hidden)
        if cuda_predictions is not None:
            cuda_predictions[:, start:stop].copy_(output.detach())
        elif predictions is not None:
            values = output.detach().cpu().numpy()
            for prediction, value in zip(predictions, values, strict=True):
                prediction[start:stop] = value
        selected = torch.from_numpy(
            np.stack([batch.need_prediction[start:stop] for batch in batches])
        ).to(device)
        if selected.any():
            target = torch.from_numpy(
                np.stack([batch.targets[start:stop] for batch in batches])
            ).to(device)
            loss = experiment_loss(output[selected], target[selected])
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient_norm = _clip_grad_norm_float64_(network.parameters(), training.gradient_clip)
            if _logger.isEnabledFor(logging.DEBUG):
                _logger.debug(
                    "Recurrent chunk: epoch=%d seq_ix=%s start=%d stop=%d loss=%.6g grad_norm=%.6g",
                    epoch,
                    batches[0].seq_ix if len(batches) == 1 else [batch.seq_ix for batch in batches],
                    start,
                    stop,
                    float(loss.detach()),
                    float(gradient_norm),
                )
            optimizer.step()
            if defer_reporting:
                deferred_statistics.append((loss.detach(), selected.sum(), gradient_norm.detach()))
            else:
                statistics.add_step(
                    float(loss.detach()),
                    int(selected.sum()) * 2,
                    float(gradient_norm),
                    training.gradient_clip,
                )
        hidden = network.detach_state(hidden)
    if deferred_statistics:
        losses = torch.stack([value[0] for value in deferred_statistics]).cpu().tolist()
        counts = torch.stack([value[1] for value in deferred_statistics]).cpu().tolist()
        norms = torch.stack([value[2] for value in deferred_statistics]).cpu().tolist()
        # Preserve the original order and precision of Python accumulation.
        for loss_value, count, norm in zip(losses, counts, norms, strict=True):
            statistics.add_step(loss_value, count * 2, norm, training.gradient_clip)
    if cuda_predictions is not None:
        predictions = tuple(value.copy() for value in cuda_predictions.cpu().numpy())
    return BatchTrainingResult(predictions, statistics)
