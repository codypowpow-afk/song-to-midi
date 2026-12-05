"""Download the model weights and sound bank needed to run / build from source.

    python tools/download_assets.py
"""
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEMUCS = "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/"
FILES = {
    ROOT / "models" / "5c90dfd2-34c22ccb.th": DEMUCS + "5c90dfd2-34c22ccb.th",  # htdemucs_6s
    ROOT / "models" / "f7e0c4bc-ba3fe64a.th": DEMUCS + "f7e0c4bc-ba3fe64a.th",  # htdemucs_ft (drums)
    ROOT / "models" / "d12395a8-e57c48e6.th": DEMUCS + "d12395a8-e57c48e6.th",  # htdemucs_ft (bass)
    ROOT / "models" / "92cfc3b6-ef3bcb9c.th": DEMUCS + "92cfc3b6-ef3bcb9c.th",  # htdemucs_ft (other)
    ROOT / "models" / "04573f0d-f3cf25b2.th": DEMUCS + "04573f0d-f3cf25b2.th",  # htdemucs_ft (vocals)
    ROOT / "soundfonts" / "GeneralUser-GS.sf2":
        "https://github.com/mrbumpy409/GeneralUser-GS/raw/main/GeneralUser-GS.sf2",
    ROOT / "soundfonts" / "GeneralUser-GS-LICENSE.txt":
        "https://raw.githubusercontent.com/mrbumpy409/GeneralUser-GS/main/documentation/LICENSE.txt",
}

for dest, url in FILES.items():
    if dest.exists() and dest.stat().st_size > 0:
        print("ok      ", dest.relative_to(ROOT))
        continue
    dest.parent.mkdir(parents=True, exist_ok=True)
    print("download", dest.relative_to(ROOT))
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    tmp.replace(dest)
print("done")
