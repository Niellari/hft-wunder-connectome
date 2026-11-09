"""Package the tested hft source snapshot for the Kaggle offline ablation."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    output = root / "participants/nikita/notebooks/gru_target_lag_hft_code.zip"
    sources = sorted((root / "src/hft").rglob("*.py"))
    sources += sorted((root / "src/hft/configs").rglob("*.yaml"))
    sources.append(root / "participants/nikita/scripts/target_lag.py")
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        for source in sources:
            archive.write(source, source.relative_to(root))
    print(output, output.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
