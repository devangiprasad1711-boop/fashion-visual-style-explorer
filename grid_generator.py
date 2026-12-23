import argparse
from PIL import Image
from visual_analysis import load, arrange

def make_grid(paths, cols=10, size=96):
    g = Image.new("RGB", (cols*size, max(1,-(-len(paths)//cols))*size), "white")
    for i,p in enumerate(paths):
        g.paste(Image.open(p).resize((size,size)), (i%cols*size, i//cols*size))
    return g

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--feature", default="combined"); a.add_argument("-n", type=int, default=100)
    a = a.parse_args(); df, feats = load()
    idx = df.sample(min(a.n,len(df)), random_state=1).index.sort_values()
    for mode in ("original","random","similarity"):
        order = arrange(feats[a.feature], idx, mode)
        make_grid(df.thumb.loc[order].tolist()).save(f"results/grid_{mode}_{a.feature}.png")
