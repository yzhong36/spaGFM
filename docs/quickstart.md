# Quickstart

This page goes from an `AnnData` object to spaGFM embeddings. It assumes spaGFM
is {doc}`installed <installation>` and that your data is single-cell resolution
spatial transcriptomics with one row per cell.

## 1. Download the pretrained models

The checkpoints, the single-cell foundation-model weights used to initialize
cell features, and a demo dataset are hosted on
[Hugging Face](https://huggingface.co/tinywind123/spaGFM).

```python
from huggingface_hub import snapshot_download

model_path = snapshot_download(
    repo_id="tinywind123/spaGFM",
    local_dir="spaGFM_model",
)
```

:::{note}
The full collection is about 12.7 GB. To fetch only what one run needs, pass
`allow_patterns` to `snapshot_download`, for example
`allow_patterns=["spaGFM/human_36M.pt", "scFM/scGPT_human/*"]`.
:::

## 2. Load a checkpoint

```python
import os
import torch
from spaGFM.stRoamer.inference.run_inference import load_checkpoint

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = load_checkpoint(
    path=os.path.join(model_path, "spaGFM/human_317M.pt"),
    device=device,
)
```

`model` is a dictionary holding the weights (`model["model_state"]`) and the
model configuration (`model["params"]`). See the {doc}`model-zoo` for the
available checkpoints.

## 3. Build the cellular graph

{func}`~spaGFM.stRoamer.utils.data_build.initial_pyG_graph` embeds every cell
with a single-cell foundation model and connects neighboring cells with a
Delaunay triangulation of their coordinates.

```python
import scanpy as sc
from spaGFM.stRoamer.utils.data_build import initial_pyG_graph

adata = sc.read_h5ad("my_sample.h5ad")
adata = initial_pyG_graph(
    adata,
    model_dir=os.path.join(model_path, "scFM/scGPT_human"),
    gene_col="index",    # column of adata.var with gene names; "index" uses adata.var_names
    batch_size=256,      # batch size for the cell-feature model
    coord_x="x",         # adata.obs columns with cell coordinates;
    coord_y="y",         # not needed if adata.obsm["spatial"] exists
)
```

The graph is stored in `adata.uns["pyG_graph"]` and the cell features in
`adata.obsm["X_scGPT"]`.

## 4. Run inference

```python
from spaGFM.stRoamer.inference.run_inference import run_inference

model["params"]["walk_length"] = 8
adata = run_inference(
    input_data=adata,
    model=model,
    device=device,
    batch_size=32,
    use_amp=True,        # automatic mixed precision
)
```

`walk_length` controls how far each random walk reaches from its starting cell.
The tutorials use 8; longer walks (32, 64, ...) cover a larger neighborhood and
are worth trying on your task.

## 5. Use the embeddings

Two embeddings are added to `adata.obsm`, named after the walk length:

| Key | Level | What it describes |
| --- | --- | --- |
| `X_node_emb_wl_8` | cell | the cell itself, in its tissue context |
| `X_subgraph_emb_wl_8` | neighborhood | the cellular neighborhood (niche) around the cell |

They work with any downstream tool that takes a cell-by-feature matrix:

```python
sc.pp.neighbors(adata, use_rep="X_subgraph_emb_wl_8")
sc.tl.leiden(adata, key_added="spaGFM_niche")
sc.pl.embedding(adata, basis="spatial", color="spaGFM_niche")
```

## The same thing from the command line

Once an `.h5ad` file contains `adata.uns["pyG_graph"]` (step 3), inference can
be run in batch with {ref}`spagfm-inference <cli-inference>`:

```bash
spagfm-inference \
    --model-pattern spaGFM_model/spaGFM/human_317M.pt \
    --graph-paths sample1.h5ad sample2.h5ad \
    --save-path embeddings/ \
    --walk-length 8 \
    --use-amp
```

## Where to go next

- {doc}`tutorials/index` – label transfer without training, and fine-tuning a
  classifier on top of the pretrained model.
- {doc}`concepts` – what the graph, the random walks and the two embeddings are.
