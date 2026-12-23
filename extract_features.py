import sys
import numpy as np, pandas as pd
from PIL import Image
from features import extract, dominant_colour

df = pd.read_csv("metadata.csv")
feats, colours = {}, []
for p in df.thumb:
    im = Image.open(p).convert("RGB")
    for k,v in extract(im).items(): feats.setdefault(k,[]).append(v)
    colours.append(dominant_colour(im))
for k,v in feats.items(): np.save(f"emb_{k}.npy", np.asarray(v,"float32"))
df["colour"] = colours; df.to_csv("metadata.csv", index=False)

if "--clip" in sys.argv:   # optional: pip install torch transformers
    import torch
    from transformers import CLIPModel, CLIPProcessor
    name = "openai/clip-vit-base-patch32"
    model, proc = CLIPModel.from_pretrained(name).eval(), CLIPProcessor.from_pretrained(name)
    out = []
    for i in range(0, len(df), 64):
        batch = proc(images=[Image.open(p).convert("RGB") for p in df.thumb[i:i+64]], return_tensors="pt")
        with torch.no_grad():
            z = model.visual_projection(model.vision_model(**batch).pooler_output)
        out.append(torch.nn.functional.normalize(z, dim=1).numpy())
    np.save("emb_clip.npy", np.vstack(out))
print("done")
