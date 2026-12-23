import streamlit as st
from PIL import Image, ImageOps
from visual_analysis import load, arrange, similar
from features import extract

st.set_page_config(page_title="Visual Style Explorer", layout="wide")
data = st.cache_resource(load)
df, feats = data()
st.title("Fashion Intelligence: Visual Style Explorer")
s = st.sidebar
feat = s.selectbox("Compare by", ["combined","colour","shape"] + (["clip"] if "clip" in feats else []))
cats = s.multiselect("Clothing type", sorted(df.category.unique()))
cols_ = s.multiselect("Colour", sorted(df.colour.unique()))
mode = s.radio("Arrangement", ["original","random","similarity"])
n = s.slider("Items in grid", 24, 200, 64, 8)
up = s.file_uploader("Find items like your photo", type=["jpg","jpeg","png"])
view = df[(df.category.isin(cats) if cats else True) & (df.colour.isin(cols_) if cols_ else True)] if cats or cols_ else df
X = feats[feat]
if view.empty:
    st.info("No items match these filters. Remove one to continue."); st.stop()

def show(ids, scores=None, key="g"):
    columns = st.columns(8)
    for j,i in enumerate(ids):
        with columns[j%8]:
            st.image(df.thumb[i])
            label = f"{scores[j]:.2f}" if scores is not None else "Select"
            st.button(label, key=f"{key}{i}", on_click=st.session_state.update, kwargs={"sel":int(i)})

if up and feat != "clip":
    q = extract(ImageOps.exif_transpose(Image.open(up)).convert("RGB"))[feat]
    st.subheader("Closest to your photo"); show(*similar(X, q, 8, view.index), key="u")
elif up:
    st.info("Photo upload works with colour, shape or combined.")
sel = st.session_state.get("sel")
if sel is not None:
    r = df.loc[sel]
    a,b = st.columns([1,4])
    a.image(r.thumb, width=192)
    b.write(f"**{r.category}**, mainly {r.colour}. Kids item: {r.kids}. ID: `{r.id}`")
    ids, sc = similar(X, X[sel], 9, view.index)
    keep = ids != sel
    st.subheader("Similar items"); show(ids[keep][:8], sc[keep][:8], key="s")
st.subheader(f"{len(view)} matching items")
sample = view.sample(min(n,len(view)), random_state=1).index.sort_values()
show(arrange(X, sample, mode, sel))
