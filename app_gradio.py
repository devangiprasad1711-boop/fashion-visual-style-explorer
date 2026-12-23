import gradio as gr
from PIL import Image
from visual_analysis import load, arrange, similar
from features import extract

df, feats = load()
CATS, COLS = sorted(df.category.unique()), sorted(df.colour.unique())

def items(ids, scores=None):
    return [(df.thumb[i], f"{df.category[i]}, {df.colour[i]}" + (f" ({scores[j]:.2f})" if scores is not None else "")) for j,i in enumerate(ids)]

def pool(cats, cols):
    m = df.category.isin(cats or CATS) & df.colour.isin(cols or COLS)
    return df[m]

def grid(feat, cats, cols, mode, n):
    v = pool(cats, cols)
    ids = v.sample(min(int(n),len(v)), random_state=1).index.sort_values()
    ids = [int(i) for i in arrange(feats[feat], ids, mode)]
    return items(ids), ids

def pick(feat, cats, cols, ids, evt: gr.SelectData):
    i = ids[evt.index]; r = df.loc[i]; X = feats[feat]
    near, sc = similar(X, X[i], 13, pool(cats, cols).index)
    keep = near != i
    return f"**{r.category}**, mainly {r.colour}. Kids item: {r.kids}. ID: `{r.id}`", items(near[keep][:12], sc[keep][:12])

def upload(im, feat, cats, cols):
    v = pool(cats, cols)
    if im is None or v.empty: return []
    if feat == "clip": raise gr.Error("Photo upload works with colour, shape or combined.")
    return items(*similar(feats[feat], extract(im.convert("RGB"))[feat], 12, v.index))

with gr.Blocks(title="Visual Style Explorer") as demo:
    gr.Markdown("# Fashion Intelligence: Visual Style Explorer\nSelect any item to see its closest matches.")
    with gr.Row():
        feat = gr.Dropdown([f for f in ["combined","colour","shape","clip"] if f in feats], value="combined", label="Compare by")
        cats = gr.Dropdown(CATS, multiselect=True, label="Clothing type")
        cols = gr.Dropdown(COLS, multiselect=True, label="Colour")
        mode = gr.Radio(["original","random","similarity"], value="original", label="Arrangement")
        n = gr.Slider(24, 200, 64, step=8, label="Items in grid")
    state = gr.State([])
    g = gr.Gallery(columns=8, height=520, allow_preview=False, label="Grid")
    info = gr.Markdown()
    sim = gr.Gallery(columns=6, label="Similar items")
    with gr.Row():
        photo = gr.Image(type="pil", label="Find items like your photo")
        matches = gr.Gallery(columns=4, label="Matches")
    inputs = [feat, cats, cols, mode, n]
    for c in inputs: c.change(grid, inputs, [g,state])
    demo.load(grid, inputs, [g,state])
    g.select(pick, [feat,cats,cols,state], [info,sim])
    photo.change(upload, [photo,feat,cats,cols], matches)
    for c in (feat, cats, cols): c.change(upload, [photo,feat,cats,cols], matches)

if __name__ == "__main__":
    demo.launch(allowed_paths=["data/thumbs"])
