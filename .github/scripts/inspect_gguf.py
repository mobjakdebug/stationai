"""Print a GGUF's metadata and every tensor -- the first look at a model whose weights the app might take.

  python .github/scripts/inspect_gguf.py <path or URL>
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "pc"))

from gguf import GGUF  # noqa: E402


def main():
    g = GGUF.open(sys.argv[1])
    print("== metadata ==")
    for k in sorted(g.meta):
        v = g.meta[k]
        print((f"  {k}: a list of {len(v)}" if isinstance(v, list) and len(v) > 8 else f"  {k}: {v!r}")[:300])
    print(f"== {len(g.tensors)} tensors ==")
    for name in sorted(g.tensors):
        t = g.tensors[name]
        print(f"  {name}: {t.type_name} {list(t.shape)}")


if __name__ == "__main__":
    main()
