from pathlib import Path
from tokenize import open as open_python_source


def test_project_python_syntax():
    """Verify that all project Python source files compile."""

    project_root = Path(__file__).resolve().parents[1]

    source_files = list(project_root.glob("*.py"))

    for directory in ("agents", "environment", "tests"):

        source_files.extend((project_root / directory).rglob("*.py"))

    assert source_files

    for filepath in sorted(source_files):

        with open_python_source(filepath) as source_file:

            source = source_file.read()

        compile(source, str(filepath), "exec")
