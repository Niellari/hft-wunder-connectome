"""Check complete disjoint test coverage and immutable compatibility evidence."""

import hashlib
import json
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TARGETS = {
    f"tests/{name}.py"
    for name in (
        "test_deeplob",
        "test_deeplob_features",
        "test_deeplob_training",
        "test_deeplob_export",
        "test_training_resume",
        "test_checkpoints",
    )
}


def junit_nodes(path):
    """Map JUnit testcase keys to pytest module/class/function identities."""
    tree = ET.parse(path)
    cases = tree.findall(".//testcase")
    assert all(case.find("failure") is None and case.find("error") is None for case in cases)
    assert all(case.find("skipped") is None for case in cases)
    return {(case.attrib["classname"], case.attrib["name"]) for case in cases}


def node_key(node):
    parts = node.split("::")
    module = ".".join(Path(parts[0]).with_suffix("").parts)
    return (".".join([module, *parts[1:-1]]), parts[-1])


def main():
    collection = (ROOT / "collection.log").read_text()
    assert "ERROR" not in collection
    nodes = {
        line.strip()
        for line in collection.splitlines()
        if line.startswith("tests/") and "::" in line
    }
    expected_count = int(re.search(r"(\d+) tests collected", collection).group(1))
    assert len(nodes) == expected_count
    targeted = {node for node in nodes if node.split("::")[0] in TARGETS}
    remaining = nodes - targeted
    summary = re.findall(r"(\d+) passed, (\d+) skipped", (ROOT / "targeted.log").read_text())[-1]
    passed, skipped = map(int, summary)
    assert passed + skipped == len(targeted)
    assert junit_nodes(ROOT / "remaining.xml") == {node_key(node) for node in remaining}
    cuda = junit_nodes(ROOT / "cuda.xml")
    expected_cuda = {
        node_key(node) for node in targeted if "::test_epoch_resume_cuda_devices[" in node
    }
    assert cuda == expected_cuda and len(cuda) == skipped
    paths = ["src/hft/models/deeplob.py", "tests/test_deeplob_features.py"]
    assert (
        subprocess.check_output(["git", "diff", "--", *paths])
        == (ROOT / "implementation.diff").read_bytes()
    )
    baseline = json.loads((ROOT / "baseline.json").read_text())
    for name in ("v4", "v5"):
        before, after = ROOT / f"before-{name}.onnx", ROOT / f"after-{name}.onnx"
        assert before.read_bytes() == after.read_bytes()
        assert hashlib.sha256(after.read_bytes()).hexdigest() == baseline["onnx_sha256"][name]
    for name, digest in baseline["artifact_sha256"].items():
        assert hashlib.sha256((ROOT / name / "weights.pt").read_bytes()).hexdigest() == digest
    resume = json.loads((ROOT / "resume-verification.json").read_text())
    assert resume["passed"] and resume["before_adamw_steps"] == [79.0]
    assert resume["after_adamw_steps"] == [158.0] and resume["next_epoch"] == 3
    report = dict(
        cpu_passed=passed + len(remaining),
        cuda_passed=len(cuda),
        collected=expected_count,
        full_coverage=True,
        onnx_byte_identical=baseline["onnx_sha256"],
        resume=resume,
        code_sha256={p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths},
    )
    (ROOT / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(
        f"VERIFIED: {report['cpu_passed']} CPU + {report['cuda_passed']} CUDA; "
        f"{expected_count} collected cases covered; ONNX v4/v5 identical; AdamW79->158"
    )


if __name__ == "__main__":
    main()
