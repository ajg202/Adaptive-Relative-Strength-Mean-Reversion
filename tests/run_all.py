"""Dependency-free runner (for environments without pytest)."""
import sys, traceback, inspect
sys.path.insert(0, "src"); sys.path.insert(0, "tests")
import test_core, test_ledger
fails = 0
for mod in (test_core, test_ledger):
    for name, fn in inspect.getmembers(mod, inspect.isfunction):
        if name.startswith("test_"):
            try:
                fn(); print("PASS", name)
            except Exception:
                fails += 1; print("FAIL", name); traceback.print_exc()
sys.exit(1 if fails else 0)
