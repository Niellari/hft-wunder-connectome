# Ансамбли

Проверены постоянная смесь, cross-target linear stacker и причинный router ONNX + A-192. На старых verification-16 stacker дал 0.507076 Global WP; на полном validation полный blend дал 0.673327.

Текущий online-вариант не готов к жёсткому лимиту: полный A-192 медленнее ONNX в 7.31 раза. Концептуальный следующий вариант — ONNX, лёгкий causal confidence и нативно ускоренная residual-поправка boosting только на выбранных строках. До нового holdout и полного benchmark это исследовательская архитектура, а не готовая модель.
