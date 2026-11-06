# DeepLOB

`hft.models.deeplob.DeepLOBModel` использует отдельные causal-ветки двух инструментов и дополнительных полей, Inception, LSTM и общую двухтаргетную голову.

v4/v5 добавляют причинные EMA и лаговые разности; v6 — прямую MLP-голову к прогнозу. Реализованы CPU/CUDA training, checkpoint/resume, потоковое состояние, ONNX export и автономный runtime. Метрики отдельных зарегистрированных checkpoints не переносятся в Git без проверенного протокола.
