"""Download the Clothing Dataset, make thumbnails and metadata.csv."""
import subprocess, pathlib
import pandas as pd
from PIL import Image, ImageOps

RAW = pathlib.Path("data/raw"); THUMBS = pathlib.Path("data/thumbs")
if not RAW.exists():
    subprocess.run(["git","clone","--depth","1","https://github.com/alexeygrigorev/clothing-dataset",str(RAW)], check=True)
THUMBS.mkdir(parents=True, exist_ok=True)
rows = []
for r in pd.read_csv(RAW/"images.csv").itertuples():
    if r.label in ("Not sure","Skip","Other"): continue
    try:
        im = ImageOps.exif_transpose(Image.open(RAW/"images"/f"{r.image}.jpg")).convert("RGB")
    except OSError:
        continue
    path = THUMBS/f"{r.image}.jpg"
    ImageOps.fit(im, (192,192)).save(path, quality=88)
    rows.append(dict(id=r.image, category=r.label, sender_id=r.sender_id, kids=r.kids, thumb=path.as_posix()))
pd.DataFrame(rows).to_csv("metadata.csv", index=False)
print(len(rows), "items")
