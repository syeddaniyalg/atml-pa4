import importlib
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))


def main():
    mods = sorted(p.stem for p in (ROOT / "tests").glob("test_*.py"))
    ok = fail = skip = 0
    for m in mods:
        mod = importlib.import_module(f"tests.{m}")
        for name in sorted(n for n in dir(mod) if n.startswith("test_")):
            t0 = time.time()
            try:
                getattr(mod, name)()
                ok += 1
                print(f"PASS {m}.{name} ({time.time() - t0:.1f}s)")
            except ModuleNotFoundError as e:
                skip += 1
                print(f"SKIP {m}.{name}: {e}")
            except Exception:
                fail += 1
                print(f"FAIL {m}.{name}")
                traceback.print_exc()
    print(f"\n{ok} passed, {fail} failed, {skip} skipped")
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
