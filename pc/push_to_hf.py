"""Put the model on Hugging Face: the weights, the two indexes, the card and a screenshot.

    HF_TOKEN=hf_… python pc/push_to_hf.py              # everything (about 4.8 GiB the first time)
    HF_TOKEN=hf_… python pc/push_to_hf.py --card-only  # just README.md, .gitattributes and the images
    HF_TOKEN=hf_… python pc/push_to_hf.py --model 3b   # station-3b: Nanbeige4.3-3B (2.0 GiB) and its card
    HF_TOKEN=hf_… python pc/push_to_hf.py --model swarm # station-9b-swarm: SmolSwarm-9B (4.3 GiB) and its card

The repository is `officialmobai/station-9b` unless HF_REPO says otherwise; it is created if it is not there. The
weights are what `pc/ornith_convert.py` writes into models/, so this has to run after the conversion (in CI it runs in
the package job, after both packages are built).

What it does not do: it never writes the token anywhere, and it refuses to push the weights when they are not there,
rather than creating an empty repository that a console would then fail to download from.
"""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = os.environ.get("HF_REPO") or "officialmobai/station-9b"

# (what is here, what it is called in the repository)
CARD = [
    ("hf/README.md", "README.md"),
    ("hf/.gitattributes", ".gitattributes"),
    ("docs/ui/chat.png", "screenshots/chat.png"),
    ("docs/ui/mark.png", "logo.png"),
]
# Station 3B: the dense model (Nanbeige4.3-3B) in its own repository, with its card and its own index
CARD_3B = [
    ("hf/station-3b.md", "README.md"),
    ("hf/.gitattributes", ".gitattributes"),
    ("docs/ui/chat.png", "screenshots/chat.png"),
    ("docs/ui/mark.png", "logo.png"),
]
MODEL_3B = [
    ("chat/assets_3b/model.idx", "model.idx"),
    ("chat/assets_3b/tokenizer.bin", "tokenizer.bin"),
    ("models/nanbeige-4.3-3b-dense.bin", "nanbeige-4.3-3b-dense.bin"),
]
REPO_3B = os.environ.get("HF_REPO_3B") or "officialmobai/station-3b"
# Station 9B Swarm: SmolSwarm-9B, the 9B's kernels and tokenizer with its own index
CARD_SWARM = [
    ("hf/station-9b-swarm.md", "README.md"),
    ("hf/.gitattributes", ".gitattributes"),
    ("docs/ui/chat.png", "screenshots/chat.png"),
    ("docs/ui/mark.png", "logo.png"),
]
MODEL_SWARM = [
    ("chat/assets_swarm/model.idx", "model.idx"),
    ("chat/assets/tokenizer.bin", "tokenizer.bin"),
    ("models/smolswarm-9b-q4s.bin", "smolswarm-9b-q4s.bin"),
]
REPO_SWARM = os.environ.get("HF_REPO_SWARM") or "officialmobai/station-9b-swarm"
MODEL = [
    ("chat/assets_9b/model.idx", "model.idx"),
    ("chat/assets_9b/mtp.idx", "mtp.idx"),
    ("models/ornith-1.5-9b-q4s.bin", "ornith-1.5-9b-q4s.bin"),
    ("models/ornith-1.5-9b-mtp.bin", "ornith-1.5-9b-mtp.bin"),
]


# --model picks one of the three; kept after the lists above so every name it uses exists
WHICH = {"9b": (CARD, MODEL, REPO), "3b": (CARD_3B, MODEL_3B, REPO_3B), "swarm": (CARD_SWARM, MODEL_SWARM, REPO_SWARM)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--card-only", action="store_true", help="the card and the images, not the weights")
    ap.add_argument("--model", default="9b", choices=["9b", "3b", "swarm"],
                    help="which model: station-9b, station-3b or station-9b-swarm")
    ap.add_argument("--repo", default="", help=f"default: {REPO} (9b), {REPO_3B} (3b), {REPO_SWARM} (swarm)")
    ap.add_argument("--pkg", default="", help="a package to upload too, as pkg/<its name> (the app with the weights)")
    args = ap.parse_args()
    card, model, repo = WHICH[args.model]
    if not args.repo:
        args.repo = repo

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        print("HF_TOKEN is not set: nothing to push with")
        return 0                                    # not an error: the workflow runs without the secret too

    if args.pkg:                      # the all-in-one package: over GitHub's 2 GiB an asset, so it lives here
        pkg = Path(args.pkg)
        if not pkg.exists():
            print(f"--pkg {args.pkg}: not there")
            return 1
        model = model + [(str(pkg), f"pkg/{pkg.name}")]
    wanted = card + ([] if args.card_only else model)
    files = [(ROOT / src, dst) for src, dst in wanted]
    missing = [str(p) for p, _ in files if not p.exists()]
    if missing:
        print("not pushing: these are not here:", *missing, sep="\n  ")
        return 1
    for p, dst in files:
        print(f"  {dst:28s} {p.stat().st_size:>13,d} B  <- {p.relative_to(ROOT)}")

    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("huggingface_hub is not installed: pip install huggingface_hub")
        return 1

    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo, repo_type="model", exist_ok=True, private=False)
    for p, dst in files:
        print(f"uploading {dst} ({p.stat().st_size:,} B)…", flush=True)
        api.upload_file(path_or_fileobj=str(p), path_in_repo=dst, repo_id=args.repo, repo_type="model",
                        commit_message=f"{'Station 3B' if args.model == '3b' else 'Station 9B'}: {dst}")
    print(f"https://huggingface.co/{args.repo}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
