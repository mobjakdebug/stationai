"""The three repositories pc/push_to_hf.py can push to, and what each one carries.

The tables have to come after every list they mention (MODEL is defined below MODEL_3B), and a name that is not
defined at import time is only a NameError when the workflow finally runs with a token -- which is the worst place to
find out. This runs the module and reads the table.

    python3 tests/push_to_hf_test.py
"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("push_to_hf", ROOT / "pc" / "push_to_hf.py")
p2h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p2h)

bad = 0


def check(what, got, want):
    global bad
    ok = got == want
    print(f"{'ok  ' if ok else 'FAIL'} {what}: {got!r}" + ("" if ok else f" (wanted {want!r})"))
    bad += not ok


check("the models", sorted(p2h.WHICH), ["3b", "9b", "swarm"])
check("9b goes to", p2h.WHICH["9b"][2], "officialmobai/station-9b")
check("3b goes to", p2h.WHICH["3b"][2], "officialmobai/station-3b")
check("swarm goes to", p2h.WHICH["swarm"][2], "officialmobai/station-9b-swarm")
check("swarm's weights", [d for _, d in p2h.WHICH["swarm"][1]],
      ["model.idx", "tokenizer.bin", "smolswarm-9b-q4s.bin"])
check("3b's weights", [d for _, d in p2h.WHICH["3b"][1]],
      ["model.idx", "tokenizer.bin", "nanbeige-4.3-3b-dense.bin"])
for name, (card, model, _) in p2h.WHICH.items():
    check(f"{name} has a card to push", [d for _, d in card][0], "README.md")
    check(f"{name} pushes a model.idx", model[0][1], "model.idx")

# what the app expects to find in each repository, as chat/dl.c names them
check("the app's default repositories are all covered",
      [r for r in ("officialmobai/station-9b", "officialmobai/station-3b", "officialmobai/station-9b-swarm")
       if r in {v[2] for v in p2h.WHICH.values()}],
      ["officialmobai/station-9b", "officialmobai/station-3b", "officialmobai/station-9b-swarm"])

print("FAILED" if bad else "all three models push where the app looks for them")
sys.exit(1 if bad else 0)
