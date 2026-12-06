from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import run_all as pipeline_run_all


if __name__ == "__main__":
    pipeline_run_all.main()
