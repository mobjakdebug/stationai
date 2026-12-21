"""Compare a tokenizer.bin with a GGUF's own token list (the app's tokens against the model's).

  python .github/scripts/tok_compare.py <gguf path or URL> <tokenizer.bin>
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "pc"))

from gguf import GGUF  # noqa: E402
from tokenizer_bin import compare, read  # noqa: E402


def main():
    g = GGUF.open(sys.argv[1])
    rep = compare(read(sys.argv[2]), g.token_list(), g.meta.get("tokenizer.ggml.merges"),
                  g.meta.get("tokenizer.ggml.token_type"))
    print(rep.text())
    return 0 if rep.ok else 1


if __name__ == "__main__":
    sys.exit(main())
