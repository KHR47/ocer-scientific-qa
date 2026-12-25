import subprocess
import sys

# A new process, so other tests cannot affect which modules are loaded.
CODE = """
import importlib, pkgutil, sys
import ocer
names = [m.name for m in pkgutil.walk_packages(ocer.__path__, "ocer.")]
assert "ocer.io" in names and "ocer.data" in names, names
for name in names:
    importlib.import_module(name)
assert "torch" not in sys.modules, "importing ocer loaded torch"
"""


def test_importing_ocer_does_not_load_torch():
    result = subprocess.run([sys.executable, "-c", CODE], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
