# How spaGFM works

This page explains the ideas behind the package and the data structures it
reads and writes. For a hands-on introduction, start with the
{doc}`quickstart`.

```{image} _static/img/model.png
:alt: Overview of the spaGFM model
:class: model-figure
:width: 100%
```

## From tissue to embeddings

::::{grid} 1 2 2 4
:gutter: 2

:::{grid-item-card} 1 · Cell features
Each cell's expression profile is embedded with a single-cell foundation model.
:::

:::{grid-item-card} 2 · Cellular graph
Neighboring cells are connected by a Delaunay triangulation.
:::

:::{grid-item-card} 3 · Random walks
Walks starting at each cell serialize its neighborhood.
:::

:::{grid-item-card} 4 · Two encoders
Transformers encode each walk, then the set of walks.
:::
::::

### 1. Cell features

Node features are not raw counts. Every cell is first embedded with a
pretrained single-cell foundation model, selected by the `model_dir` you pass
to {func}`~spaGFM.stRoamer.utils.data_build.initial_pyG_graph`:

| `model_dir` contains | Feature model | Stored in |
| --- | --- | --- |
| `scGPT` | [scGPT](https://github.com/bowang-lab/scGPT) | `adata.obsm["X_scGPT"]` |
| `scConcept` | [scConcept](https://github.com/theislab/scConcept) | `adata.obsm["X_scConcept"]` |

With `preprocess=True`, the expression matrix is first filtered
(`min_counts`, `min_cells`), normalized, log-transformed and reduced to
`n_top_genes` highly variable genes. Counts are taken from `counts_layer`,
`adata.layers["counts"]` or `adata.layers["raw_counts"]` when available.

### 2. Cellular graph

Cells are connected by a Delaunay triangulation of their spatial coordinates
(`adata.obsm["spatial"]`, or the `coord_x` / `coord_y` columns of `adata.obs`).
Unusually long edges are removed: a log-normal distribution is fitted to the
edge lengths, and triangles with an edge above its `threshold` quantile (0.99
by default) are dropped.

### 3. Random walks

For every cell, spaGFM samples `n_total_rw` random walks of `walk_length` steps
on the graph. Each walk is a short sequence of cells that begins at the cell
itself, so a set of walks describes the cell's neighborhood in a form a
transformer can read. This replaces message passing over the whole graph and is
what lets training scale to atlas-sized data.

`walk_length` can be changed at inference time: short walks describe the
immediate surroundings, longer walks a wider tissue context.

### 4. Two encoders

- The **random-walk encoder** reads the cell features along one walk.
- The **subgraph encoder** reads the encoded walks of one cell as a set.

Inference returns one vector per cell at each level:

| Embedding | Level | Computed from |
| --- | --- | --- |
| node embedding | cell | the starting-cell output of the random-walk encoder, averaged over the cell's walks |
| subgraph embedding | neighborhood | the subgraph encoder's output, averaged over the cell's walks |

## Pretraining

The model in {class}`~spaGFM.stRoamer.models.stRoamer.stRoamer` is trained by
masked reconstruction with a teacher–student setup. For each cell, a subset of
its walks is visible (`n_visible_rw`) and the rest are masked. The student
encodes augmented versions of the visible walks (cell features are randomly
masked, and positions along a walk are masked or swapped for random cells), and
a decoder predicts the representations of the masked walks. The targets come from a teacher copy of the encoders that sees all walks
without augmentation and is updated as an exponential moving average of the
student. Optional variance and covariance terms regularize the neighborhood
embeddings.

## Fine-tuning

{class}`~spaGFM.stRoamer.models.stRoamer_ft.stRoamer_ft` loads a pretrained
checkpoint and adds a prediction head for a node-level task:

- **Pooling** over the walks of each cell: `"attn"`, `"mean"` or `"cls"`.
- **Decoder**: a linear layer, or a two-layer MLP.
- **Task**: `"classification"` (cross-entropy loss, validated with macro F1)
  or `"regression"` (mean squared error). When a validation graph is given,
  the checkpoint with the best validation metric is kept as `best_model.pt`.
- **Backbone**: the random-walk encoder stays frozen; the subgraph encoder is
  trained unless `frozen_backbone` is set.

With attention pooling, the model also returns a weight per walk, which shows
how much each walk contributed to the cell's prediction.

:::{note}
{func}`~spaGFM.stRoamer.inference.run_inference_ft.run_inference_ft` currently
supports checkpoints fine-tuned with `subgraph_pooling="attn"` only.
:::

## Data structures

### Inputs

spaGFM accepts either representation of a tissue section:

`AnnData` (`.h5ad`)
: Must contain `adata.uns["pyG_graph"]`, a dictionary with an `edge_index`
  array of shape `[2, n_edges]` and either `x_key` (the name of the
  `adata.obsm` entry with cell features) or `x` (the feature matrix itself).
  {func}`~spaGFM.stRoamer.utils.data_build.initial_pyG_graph` creates it.

PyTorch Geometric `Data` (`.pt`)
: A graph with node features `x` and `edge_index`. For fine-tuning and
  evaluation it also carries labels (`y`, or a named attribute such as
  `niche`). {ref}`spagfm-adata2pyg <cli-adata2pyg>` converts labeled `.h5ad`
  files to this format.

### Outputs

| Input type | Cell embedding | Neighborhood embedding |
| --- | --- | --- |
| `AnnData` | `adata.obsm["X_node_emb_wl_<L>"]` | `adata.obsm["X_subgraph_emb_wl_<L>"]` |
| PyG `Data` | `graph.node_emb` | `graph.subgraph_emb` |

`<L>` is the walk length used for inference.

### Checkpoints

A pretrained checkpoint is a dictionary with the weights under `model_state`
and the model configuration under `params`. Fine-tuned checkpoints additionally
store the fine-tuning configuration under `ft_params`.
