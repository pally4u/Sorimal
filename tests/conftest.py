import sys
from pathlib import Path

# tests/fakes.py 를 `from fakes import ...` 로 쓸 수 있게 한다.
sys.path.insert(0, str(Path(__file__).parent))
