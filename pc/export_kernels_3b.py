"""The 3B's GPU kernels: shaders/chat3b.cl -> chat/assets_3b/kernels.bin.

The 9B's are shaders/chat_lab.cl (chat.cl plus spec.h) into chat/assets_9b; the 4B's shaders/chat.cl into
chat/assets. Same PKRN container (pc/export_chat.py).

Run: python export_kernels_3b.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import export_chat  # noqa: E402

if __name__ == "__main__":
    export_chat.OUT = HERE.parent / "chat" / "assets_3b"
    export_chat.export_kernels("chat3b")
