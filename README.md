# Wunder Connectome

Эксперименты и решение соревнования Alfa Connectome от Wunder Fund.

## Установка

Требуются Python 3.11+ и uv. Выполните в корне репозитория:

```powershell
uv sync --locked
```

## Разработка

```powershell
uv run ruff check .
uv run ruff format .
```

Добавляйте зависимости через `uv add <package>` и сохраняйте изменения
`pyproject.toml` и `uv.lock` вместе в Git.
