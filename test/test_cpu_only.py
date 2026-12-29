"""CPU-only compatibility tests for installing and running hyperseti without CuPy."""
import importlib
import pkgutil
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from astropy import units as u
from astropy.time import Time

import hyperseti
from hyperseti.cli.convert import load_hit_table
from hyperseti.core.data_array import from_metadata
from hyperseti.utils.filter import apply_boxcar
from hyperseti.cli.findET import cmd_tool as findet_cmd_tool
from hyperseti.utils.gpu import HAS_CUPY
from hyperseti.io.hit_db import HitDatabase
from hyperseti.processing.preprocess import normalize
from hyperseti.pipeline import find_et


def test_non_kernel_modules_import_without_cupy():
    from pathlib import Path

    pkg_root = Path(hyperseti.__file__).resolve().parent
    skip = {
        "hyperseti.processing.dedoppler.jetsum",
        "hyperseti.mcp_server",
        "hyperseti.test_data",
    }
    modules = ["hyperseti"]
    for py_file in sorted(pkg_root.rglob("*.py")):
        rel = py_file.relative_to(pkg_root.parent).with_suffix("")
        parts = rel.parts[:-1] if rel.parts[-1] == "__init__" else rel.parts
        mod = ".".join(parts)
        if mod == "hyperseti" or mod.startswith(("hyperseti.kernels", "hyperseti.mcp")) or mod in skip:
            continue
        modules.append(mod)

    assert len(modules) >= 50
    for mod in modules:
        imported = importlib.import_module(mod)
        assert imported is not None


def test_layered_import_dag_and_cupy_boundary():
    """Enforce package layering rules and the CuPy import boundary via static AST inspection."""
    import ast
    from pathlib import Path

    pkg_root = Path(hyperseti.__file__).resolve().parent

    def _resolve_import(mod_parts: tuple[str, ...], node: ast.AST) -> list[str]:
        targets: list[str] = []
        if isinstance(node, ast.Import):
            for alias in node.names:
                targets.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                base = mod_parts[:-node.level] if node.level <= len(mod_parts) else ()
                prefix = ".".join((*base, node.module)) if node.module else ".".join(base)
            else:
                prefix = node.module or ""
            if prefix:
                targets.append(prefix)
                for alias in node.names:
                    targets.append(f"{prefix}.{alias.name}")
        return targets

    def _is_type_checking_if(node: ast.AST) -> bool:
        if not isinstance(node, ast.If):
            return False
        test = node.test
        return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
            isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
        )

    def _top_level_imports(tree: ast.Module) -> list[ast.AST]:
        out: list[ast.AST] = []
        for stmt in tree.body:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                out.append(stmt)
            elif isinstance(stmt, ast.If) and not _is_type_checking_if(stmt):
                for sub in (*stmt.body, *stmt.orelse):
                    if isinstance(sub, (ast.Import, ast.ImportFrom)):
                        out.append(sub)
            elif isinstance(stmt, ast.Try):
                for sub in (*stmt.body, *stmt.orelse, *stmt.finalbody):
                    if isinstance(sub, (ast.Import, ast.ImportFrom)):
                        out.append(sub)
                for h in stmt.handlers:
                    for sub in h.body:
                        if isinstance(sub, (ast.Import, ast.ImportFrom)):
                            out.append(sub)
        return out

    def _runtime_nodes(node: ast.AST):
        if _is_type_checking_if(node):
            return
        yield node
        for child in ast.iter_child_nodes(node):
            yield from _runtime_nodes(child)

    forbidden_top_level = {
        "utils": {"kernels", "processing", "pipeline", "cadence", "viz", "cli"},
        "core": {"kernels", "processing", "pipeline", "cadence", "viz", "cli"},
        "observation": {"kernels", "processing", "pipeline", "cadence", "viz", "cli"},
        "config": {"kernels", "processing", "pipeline", "cadence", "viz", "cli"},
        "io": {"processing", "pipeline", "cadence", "viz", "cli"},
        "processing": {"pipeline", "cadence", "viz", "cli"},
    }
    cupy_allowed = {
        "hyperseti.utils.gpu",
        "hyperseti.processing.dedoppler.jetsum",
    }

    layer_violations: list[str] = []
    cupy_violations: list[str] = []
    private_import_violations: list[str] = []

    for py_file in sorted(pkg_root.rglob("*.py")):
        rel_parts = py_file.relative_to(pkg_root.parent).with_suffix("").parts
        is_init = rel_parts[-1] == "__init__"
        mod_parts = rel_parts[:-1] if is_init else rel_parts
        # For relative import resolution, package context is the directory of the file
        pkg_parts = rel_parts[:-1]
        mod_name = ".".join(mod_parts)
        layer = mod_parts[1] if len(mod_parts) > 1 else ""
        tree = ast.parse(py_file.read_text(), filename=str(py_file))

        # 1. Top-level layered DAG check
        banned = forbidden_top_level.get(layer, set())
        if banned:
            for stmt in _top_level_imports(tree):
                for target in _resolve_import(pkg_parts + ("_",), stmt):
                    tparts = target.split(".")
                    if len(tparts) >= 2 and tparts[0] == "hyperseti" and tparts[1] in banned:
                        layer_violations.append(f"{mod_name}:{stmt.lineno} -> {target}")

        # 2. Direct runtime `cupy` import boundary
        is_cupy_allowed = mod_name in cupy_allowed or mod_name.startswith("hyperseti.kernels")
        if not is_cupy_allowed:
            for node in _runtime_nodes(tree):
                if isinstance(node, ast.Import):
                    if any(a.name == "cupy" or a.name.startswith("cupy.") for a in node.names):
                        cupy_violations.append(f"{mod_name}:{node.lineno}")
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    if node.module == "cupy" or node.module.startswith("cupy."):
                        cupy_violations.append(f"{mod_name}:{node.lineno}")

        # 3. No cross-subpackage imports of `_private` helpers
        for node in _runtime_nodes(tree):
            if isinstance(node, ast.ImportFrom) and node.level >= 2:
                base = (pkg_parts + ("_",))[:-node.level]
                target_pkg = ".".join((*base, node.module)) if node.module else ".".join(base)
                tparts = target_pkg.split(".")
                tlayer = tparts[1] if len(tparts) > 1 else ""
                if tlayer and tlayer != layer:
                    for alias in node.names:
                        if alias.name.startswith("_"):
                            private_import_violations.append(
                                f"{mod_name}:{node.lineno} imports {alias.name} from {target_pkg}"
                            )

    assert layer_violations == [], f"Layering violations: {layer_violations}"
    assert cupy_violations == [], f"Direct cupy imports outside utils.gpu/kernels/jetsum: {cupy_violations}"
    assert private_import_violations == [], f"Cross-subpackage private imports: {private_import_violations}"


def test_apply_boxcar_cpu():
    arr = np.ones((4, 16), dtype="float32")
    out_mean = apply_boxcar(arr.copy(), boxcar_size=4, axis=1, mode="mean")
    out_sum = apply_boxcar(arr.copy(), boxcar_size=4, axis=1, mode="sum")
    out_gauss = apply_boxcar(arr.copy(), boxcar_size=4, axis=1, mode="gaussian")
    assert out_mean.dtype == np.dtype("float32")
    assert np.allclose(out_mean, 1.0)
    assert np.allclose(out_sum[:, 2:-2], 4.0)
    assert float(out_sum[0, 0]) < 4.0 and float(out_sum[0, -1]) < 4.0
    assert np.allclose(out_gauss[:, 2:-2], 2.0)
    assert float(out_gauss[0, 0]) < 2.0 and float(out_gauss[0, -1]) < 2.0


def test_normalize_and_moving_average_cpu():
    rng = np.random.default_rng(123)
    n_t, n_b, n_f = 16, 1, 2048
    x = np.linspace(-1.0, 1.0, n_f, dtype="float64")
    bandpass = (100.0 + 25.0 * x + 15.0 * x**2)[None, None, :]
    noise = (1.0 + 0.1 * rng.normal(0.0, 1.0, size=(n_t, n_b, n_f)))
    raw = (bandpass * noise).astype("float32")

    md = {
        "frequency_start": 1420.0 * u.MHz,
        "time_start": Time("2025-01-01T00:00:00"),
        "time_step": 18.0 * u.s,
        "frequency_step": 2.79 * u.Hz,
        "dims": ("time", "beam_id", "frequency"),
    }

    da_poly = from_metadata(raw.copy(), md)
    normalize(da_poly, poly_fit=2, noise="std")
    pp_poly = da_poly.attrs["preprocess"]
    reconstructed_poly = da_poly.data * pp_poly["scale"][None, :, :] + pp_poly["level"][None, :, :]
    assert np.allclose(reconstructed_poly[:, 0, :], raw[:, 0, :], rtol=1e-4, atol=1e-3)
    assert np.isclose(np.std(da_poly.data), 1.0, atol=0.1)

    da_ma = from_metadata(raw.copy(), md)
    da_ma.data[:, 0, 1000] += 500.0  # narrowband outlier should not corrupt MAD/MA
    normalize(da_ma, bandpass="moving_average", bandpass_window=257, noise="mad")
    pp_ma = da_ma.attrs["preprocess"]
    assert da_ma.data[:, 0, 1000].mean() > 25.0
    bg = np.delete(da_ma.data[:, 0, :], [1000], axis=1)
    assert np.isclose(np.std(bg), 1.0, atol=0.1)
    assert "level" in pp_ma and "scale" in pp_ma


def test_findet_version_and_helpful_cupy_error():
    with pytest.raises(SystemExit) as exc_info:
        findet_cmd_tool(["--version"])
    assert exc_info.value.code == 0

    if not HAS_CUPY:
        with pytest.raises(ImportError, match="cuda12"):
            find_et("nonexistent.h5", {})
        with pytest.raises(ImportError, match="cuda12"):
            _ = hyperseti.find_et


def test_convert_closes_hit_db(tmp_path):
    db_path = tmp_path / "hits.hitdb"
    hits = pd.DataFrame({
        "f_start": [1420.1],
        "drift_rate": [0.2],
        "snr": [25.0],
    })
    with HitDatabase(db_path, mode="w") as db:
        db.add_obs("obs0", hits)

    loaded = load_hit_table(str(db_path))
    assert len(loaded) == 1
    assert np.isclose(loaded["snr"].iloc[0], 25.0)
    # File handle must already be closed so reopening in 'w' succeeds cleanly
    with HitDatabase(db_path, mode="w") as db:
        assert db.list_obs() == []


def test_cpu_imports_without_cupy():
    import hyperseti.io.hit_db
    import hyperseti.utils.timing
    import hyperseti.viz
    from hyperseti.utils.gpu import require_cupy, to_numpy

    assert hasattr(hyperseti, "__version__")
    arr = np.arange(6, dtype="float32")
    assert np.array_equal(to_numpy(arr), arr)
    if not HAS_CUPY:
        with pytest.raises(ImportError, match="CuPy is required"):
            require_cupy("unit test")
        with pytest.raises(ImportError, match="CuPy is required"):
            _ = hyperseti.find_et


def test_top_level_cpu_exports():
    for sym in (
        "DataArray", "from_metadata", "split_metadata", "load_data", "from_h5", "from_fil",
        "HitBrowser", "HitDatabase", "imshow_waterfall", "imshow_dedopp",
        "overlay_hits", "plot_event", "screen_hits", "describe_flags",
        "find_events", "find_et_cadence",
    ):
        assert hasattr(hyperseti, sym), f"Missing top-level export: {sym}"


def test_lazy_test_data_and_cadence_locator():
    td = importlib.import_module("hyperseti.test_data")
    assert Path(td.voyager_h5).exists()
    with pytest.raises(AttributeError):
        _ = td.nonexistent_attr_xyz


def test_star_import_without_cupy():
    import subprocess
    code = ("import sys; sys.modules['cupy'] = None\n"
            "from hyperseti import *\n"
            "import hyperseti\n"
            "assert not hyperseti.HAS_CUPY and 'find_et' not in hyperseti.__all__\n"
            "assert 'find_et' in dir(hyperseti) and callable(load_config)\n")
    res = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_all_lists_gpu_names_with_cupy():
    assert ('find_et' in hyperseti.__all__) == hyperseti.HAS_CUPY


def test_no_package_file_is_ignored():
    """hatchling leaves ignored files out of the wheel, even tracked ones."""
    import subprocess
    repo = Path(__file__).resolve().parent.parent
    if not (repo / '.git').exists():
        pytest.skip('needs a git checkout')
    tracked = subprocess.run(['git', 'ls-files', 'hyperseti'], cwd=repo, capture_output=True, text=True).stdout
    ignored = subprocess.run(['git', 'check-ignore', '--no-index', '--stdin'], cwd=repo, input=tracked,
                             capture_output=True, text=True).stdout
    assert ignored == ''


@pytest.mark.parametrize('order', [
    'import hyperseti.pipeline, hyperseti; f = hyperseti.normalize',
    'import hyperseti; f0 = hyperseti.normalize; import hyperseti.pipeline; f = hyperseti.normalize',
])
def test_normalize_attribute_in_fresh_interpreter(order):
    import subprocess
    code = (f"{order}\n"
            "import types\n"
            "from hyperseti.processing.preprocess import normalize\n"
            "assert not isinstance(f, types.ModuleType), f\n"
            "assert f is normalize\n")
    subprocess.run([sys.executable, '-c', code], check=True)


def test_public_names_are_not_submodules():
    """A submodule named like a public function would replace it as an attribute once imported."""
    submodules = {m.name for m in pkgutil.iter_modules(hyperseti.__path__)}
    functions = {n for n, (_, attr) in {**hyperseti._LAZY, **hyperseti._GPU_ONLY}.items() if attr is not None}
    assert not submodules & functions


def test_other_package_attributes_unaffected():
    importlib.import_module('hyperseti.injection')
    assert isinstance(hyperseti.injection, type(sys))
    hyperseti.some_user_attribute = 1
    assert hyperseti.some_user_attribute == 1
    del hyperseti.some_user_attribute


def test_import_is_lazy():
    import os
    import subprocess

    code = ("import sys, hyperseti; "
            "print(int('sklearn' in sys.modules), int('matplotlib.pyplot' in sys.modules))")
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True,
                         env={**os.environ, 'PYTHONPATH': os.path.dirname(os.path.dirname(__file__))})
    assert out.stdout.split() == ['0', '0']
    assert hyperseti.HitBrowser.__name__ == 'HitBrowser'
    with pytest.raises(AttributeError):
        hyperseti.not_a_name


def test_timeme_preserves_metadata_and_return_value():
    from hyperseti.utils.timing import timeme

    @timeme
    def sample_fn(x, y=2):
        """Sample docstring."""
        return x + y

    assert sample_fn.__name__ == "sample_fn"
    assert sample_fn.__doc__ == "Sample docstring."
    assert sample_fn(3, y=4) == 7
