"""The committed notebook must be the one that notebooks/real_logs builds, and every cell must compile."""
import ast
import importlib.util
import json
import pathlib

NOTEBOOKS = pathlib.Path(__file__).resolve().parents[1] / "notebooks"


def test_notebook_is_built_from_the_committed_sources():
    spec = importlib.util.spec_from_file_location("build_real_logs", NOTEBOOKS / "build_real_logs_notebook.py")
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    cells = json.loads((NOTEBOOKS / "real_grpo_fault_logs.ipynb").read_text())["cells"]
    assert ["".join(c["source"]) for c in cells] == [text for _, text in build.cells()]
    for c in cells:
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]))
