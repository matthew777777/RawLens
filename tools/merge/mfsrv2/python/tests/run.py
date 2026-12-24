# SPDX-License-Identifier: Apache-2.0
"""Minimal test runner (no pytest dependency): runs every test_* function in tests/test_*.py.

  python tests/run.py [substring]
"""
import importlib.util
import pathlib
import sys
import time
import traceback

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


def main():
    pick = sys.argv[1] if len(sys.argv) > 1 else ""
    failed = passed = 0
    for path in sorted(HERE.glob("test_*.py")):
        spec = importlib.util.spec_from_file_location(path.stem, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for name in sorted(n for n in dir(mod) if n.startswith("test_")):
            if pick and pick not in f"{path.stem}.{name}":
                continue
            t0 = time.time()
            try:
                getattr(mod, name)()
                passed += 1
                print(f"PASS {path.stem}.{name} ({time.time() - t0:.2f} s)")
            except Exception:
                failed += 1
                print(f"FAIL {path.stem}.{name}")
                traceback.print_exc()
    print(f"{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
