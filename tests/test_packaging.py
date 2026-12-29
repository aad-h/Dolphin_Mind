"""Deployment packaging checks: Dockerfile, slim server requirements, no heavy imports (no Docker needed)."""

import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _names(path: Path) -> set:
    out = set()
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line and not line.startswith("-"):
            out.add(re.split(r"[<>=!~\[ ]", line, maxsplit=1)[0].lower())
    return out


def test_server_requirements_are_a_slim_subset_of_runtime():
    server, runtime = _names(ROOT / "requirements-server.txt"), _names(ROOT / "requirements.txt")
    assert {"fastapi", "uvicorn", "httpx", "numpy"} <= server <= runtime
    assert not server & {"torch", "transformers", "bitsandbytes", "sentence-transformers", "faiss-cpu"}


def test_dockerfile_installs_slim_deps_runs_server_and_holds_no_secrets():
    docker = (ROOT / "Dockerfile").read_text()
    assert "COPY requirements-server.txt" in docker and "pip install -r requirements-server.txt" in docker
    assert "COPY dolphinmind/ dolphinmind/" in docker
    assert '"-m", "dolphinmind.server", "--host", "0.0.0.0"' in docker
    assert re.search(r"^USER (?!root)", docker, re.MULTILINE)  # not running as root
    assert "/health" in docker and "EXPOSE 8000" in docker
    assert not re.search(r"(?i)(ENV|ARG)\s+\S*(KEY|TOKEN|SECRET)", docker)
    ignored = (ROOT / ".dockerignore").read_text().split()
    assert {".git", ".env", "notebooks", "tests"} <= set(ignored)
    assert (ROOT / "dolphinmind" / "server" / "static" / "index.html").exists()  # shipped with the package


def test_server_imports_without_gpu_or_retrieval_stack():
    """The image has no torch/faiss/sentence-transformers: the app must build without them."""
    code = (
        "import sys\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in {'torch', 'transformers', 'faiss', 'sentence_transformers',"
        " 'bitsandbytes', 'pandas', 'scipy'}:\n"
        "            raise ImportError('blocked ' + name)\n"
        "sys.meta_path.insert(0, Block())\n"
        "from dolphinmind.server import create_app, ResponseCache\n"
        "from dolphinmind.agent import Tracer\n"
        "create_app(cache=ResponseCache(), tracer=Tracer())\n"
        "print('ok')\n"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "ok"


# --- pyproject.toml: metadata, extras, console scripts ---------------------------------------------

def _pyproject() -> dict:
    try:
        import tomllib  # Python 3.11+
    except ModuleNotFoundError:  # 3.10
        tomllib = __import__("pytest").importorskip("tomli")
    return tomllib.loads((ROOT / "pyproject.toml").read_text())


def _req_names(reqs) -> set:
    return {re.split(r"[<>=!~\[ ]", r, maxsplit=1)[0].lower() for r in reqs if not r.startswith("dolphinmind")}


def test_pyproject_version_python_and_core_dependencies():
    import dolphinmind

    project = _pyproject()["project"]
    assert project["name"] == "dolphinmind" and project["requires-python"] == ">=3.10"
    assert "version" in project["dynamic"] and re.fullmatch(r"\d+\.\d+\.\d+", dolphinmind.__version__)
    # the core install is enough for BM25 retrieval, the agent and the eval harness: no GPU stack
    assert _req_names(project["dependencies"]) == {"numpy", "httpx"}


def test_extras_match_the_requirements_files():
    extras = _pyproject()["project"]["optional-dependencies"]
    assert {"gpu", "server", "eval", "dev", "semantic"} <= set(extras)
    assert _req_names(extras["server"]) == _names(ROOT / "requirements-server.txt") - {"numpy", "httpx"}
    heavy = {"torch", "transformers", "bitsandbytes", "accelerate"}
    assert heavy <= _req_names(extras["gpu"]) and not heavy & _req_names(extras["server"] + extras["eval"])
    runtime = _names(ROOT / "requirements.txt") | _names(ROOT / "requirements-dev.txt")
    for name, reqs in extras.items():
        if name != "dev":
            assert _req_names(reqs) <= runtime, name  # nothing the requirements files don't already pin
    dev = extras["dev"]
    assert "dolphinmind[server,eval]" in dev and {"pytest", "ruff", "mypy"} <= _req_names(dev)


def test_console_scripts_resolve_to_main_functions_and_match_scripts_module():
    import importlib

    from dolphinmind.scripts import SCRIPTS

    scripts = _pyproject()["project"]["scripts"]
    assert scripts == SCRIPTS
    for name, target in scripts.items():
        module, func = target.split(":")
        assert callable(getattr(importlib.import_module(module), func)), name


def test_every_console_script_prints_help_under_its_own_name(monkeypatch, capsys):
    import importlib

    import pytest

    from dolphinmind.scripts import SCRIPTS

    for name, target in SCRIPTS.items():
        module, func = target.split(":")
        main = getattr(importlib.import_module(module), func)
        monkeypatch.setattr(sys, "argv", [f"/venv/bin/{name}", "--help"])
        with pytest.raises(SystemExit) as exit_info:
            main()
        assert exit_info.value.code == 0, name
        assert capsys.readouterr().out.startswith(f"usage: {name}"), name


def test_prog_falls_back_to_the_module_form_when_not_run_as_a_script():
    from dolphinmind.scripts import prog

    assert prog("python -m dolphinmind.agent", ["dolphin-agent"]) == "dolphin-agent"
    assert prog("python -m dolphinmind.agent", [r"C:\venv\Scripts\dolphin-agent.exe"]) == "dolphin-agent"
    assert prog("python -m dolphinmind.agent", ["/x/__main__.py"]) == "python -m dolphinmind.agent"
    assert prog("run_charts.py", ["pytest"]) == "run_charts.py"
    assert prog("run_charts.py", []) == "run_charts.py"


def test_wheel_ships_the_web_ui_and_entry_points(tmp_path):
    """Build a wheel offline (no build isolation, no deps) and look inside it."""
    import zipfile

    import pytest

    setuptools = pytest.importorskip("setuptools")
    if int(setuptools.__version__.split(".")[0]) < 77:  # SPDX license strings; pip's isolated builds get a new one
        pytest.skip(f"setuptools {setuptools.__version__} < 77")
    src, dist = tmp_path / "src", tmp_path / "dist"  # build from a copy so build/ and *.egg-info stay out of the repo
    shutil.copytree(ROOT / "dolphinmind", src / "dolphinmind", ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("pyproject.toml", "README.md", "LICENSE"):
        shutil.copy(ROOT / name, src / name)
    out = subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "-q",
                          "-w", str(dist), str(src)], capture_output=True, text=True, timeout=180)
    if out.returncode != 0 and "No module named pip" in out.stderr:
        pytest.skip("pip not available")
    assert out.returncode == 0, out.stderr
    (wheel,) = dist.glob("dolphinmind-*.whl")
    names = zipfile.ZipFile(wheel).namelist()
    assert "dolphinmind/server/static/index.html" in names
    assert "dolphinmind/agent/cli.py" in names and "dolphinmind/scripts.py" in names
    assert not [n for n in names if n.startswith(("tests/", "notebooks/")) or "__pycache__" in n]
    entry_points = next(n for n in names if n.endswith("entry_points.txt"))
    text = zipfile.ZipFile(wheel).read(entry_points).decode()
    assert "dolphin-agent = dolphinmind.agent.cli:main" in text
    assert "dolphin-serve = dolphinmind.server.__main__:main" in text


# --- lint and type checks ----------------------------------------------------------------------------

def test_ci_runs_ruff_and_mypy_with_the_pyproject_settings():
    tools = _pyproject()["tool"]
    assert tools["ruff"]["line-length"] == 120 and {"E", "F", "B"} <= set(tools["ruff"]["lint"]["select"])
    assert tools["mypy"]["files"] == ["dolphinmind"]
    workflow = (ROOT / ".github" / "workflows" / "tests.yml").read_text()
    assert "ruff check ." in workflow and "\n      - run: mypy\n" in workflow
    assert "pip install --no-deps ." in workflow and "dolphin-agent --help" in workflow


def test_ruff_is_clean():
    """Same check as the CI lint job, run locally when ruff is installed."""
    import pytest

    ruff = shutil.which("ruff")
    if ruff is None:
        pytest.skip("ruff not installed")
    out = subprocess.run([ruff, "check", "--no-cache", "."], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stdout + out.stderr
