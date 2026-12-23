# Fashion Intelligence: The Visual Style Explorer
Student: Devangi Prasad, siasug2023-2026-0085

Explore 5,096 clothing photos by colour and shape: filter, arrange, select an item or upload a photo to find look-alikes.

## Data
[Clothing Dataset](https://github.com/alexeygrigorev/clothing-dataset) by Alexey Grigorev and contributors. Its README permits any use; see its LICENSE file.
Preprocessing: removed "Not sure", "Skip", "Other" and unreadable files; 192×192 centre-cropped thumbnails. Images are downloaded by script, not committed.

## Run (Python 3.10+, git)
    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python prepare_dataset.py
    python extract_features.py       # add --clip for CLIP (needs torch transformers)
    python visual_analysis.py        # native Python: experiments, written to results/
    python grid_generator.py         # grid images, written to results/
    python app_gradio.py
    streamlit run app_streamlit.py

## Method
- Colour: 8×4×4 HSV histogram of the central 60%, square-rooted.
- Shape: HOG (128×128 grey, 9 orientations, 16-pixel cells).
- Combined: both, equally weighted. Similarity: cosine.
- Arrangements: original, random (fixed seed), similarity (greedy nearest-neighbour chain).
- Evaluation: precision@10 by category, excluding photos from the same uploader.

## Results (chance level 0.106)
| Feature | Precision@10 |
|---|---|
| Colour | 0.149 |
| Combined | 0.194 |
| Shape | 0.319 |

## Screenshots
![Gradio app](figures/app_gradio.png)
![Streamlit app](figures/app_streamlit.png)
![Similarity order](figures/similarity.png)
![Matches by shape](figures/item_shape.png)
![Category overlap](figures/overlap_shape.png)

[Report](Devangi_Prasad_Report.pdf). Video: [YouTube URL]

## AI and collaboration disclosure
| Tool | How it was used | What was checked or modified |
|---|---|---|
| Claude (Anthropic) | Suggested the dataset; wrote code and README; ran experiments; drafted and revised the report and README; wrote the video plan; captured app screenshots | Ran in Google Colab, produced figures, tested upload with own photo |

Collaborators: none.
