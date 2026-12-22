# Command-line tools

Installing spaGFM adds six commands for running the common steps in batch,
without writing Python. Every command prints its options with `--help`.

| Command | Purpose |
| --- | --- |
| {ref}`spagfm-inference <cli-inference>` | Compute embeddings with a pretrained model. |
| {ref}`spagfm-adata2pyg <cli-adata2pyg>` | Convert labeled `.h5ad` files to PyG graphs for fine-tuning. |
| {ref}`spagfm-finetune <cli-finetune>` | Fine-tune a pretrained model on a labeled graph. |
| {ref}`spagfm-finetune-inference <cli-finetune-inference>` | Predict with fine-tuned checkpoints. |
| {ref}`spagfm-evaluate <cli-evaluate>` | Benchmark embeddings with linear probing, kNN or k-means. |
| {ref}`spagfm-plot-umap <cli-plot-umap>` | Plot a UMAP of embeddings stored in `.h5ad` files. |

The option tables on this page are generated from the code, so they always
match the installed version.

(cli-inference)=
## spagfm-inference

Runs zero-shot inference for one or more checkpoints on one or more inputs.
Inputs are `.pt` graph files, or `.h5ad` files that contain
`adata.uns["pyG_graph"]` (see {doc}`concepts`). For `.h5ad` input the result is
an `.h5ad` file with the embeddings in `.obsm`; for `.pt` input it is a graph
with `node_emb` and `subgraph_emb` attributes.

```bash
spagfm-inference \
    --model-pattern spaGFM_model/spaGFM/human_317M.pt \
    --graph-paths sample1.h5ad sample2.h5ad \
    --save-path embeddings/ \
    --walk-length 8 \
    --batch-size 256 \
    --use-amp
```

```{argparse-cli} spaGFM.stRoamer.inference.CLI_inference
:prog: spagfm-inference
```

(cli-adata2pyg)=
## spagfm-adata2pyg

Builds a Delaunay graph for each `.h5ad` file and saves it as a `.pt` file with
node features taken from `adata.obsm[--repr-key]` and integer labels from
`adata.obs[--label-key]`. The graphs are the input of
{ref}`spagfm-finetune <cli-finetune>`.

```bash
spagfm-adata2pyg data/ \
    --label-key niche \
    --repr-key X_scGPT \
    --output-dir graphs/
```

```{argparse-cli} spaGFM.stRoamer.utils.CLI_adata2pyg
:prog: spagfm-adata2pyg
```

(cli-finetune)=
## spagfm-finetune

Fine-tunes one or more pretrained checkpoints on a training graph, once per
walk length. By default the training folder is expected to contain `train.pt`
and `val.pt`.

```bash
spagfm-finetune splits/ \
    --model-file spaGFM_model/spaGFM/human_36M.pt \
    --walk-lengths 8 \
    --epochs 5 \
    --use-amp
```

Checkpoints are written to
`<save-folder>/<frozen|unfrozen>/<model>/walk_<L>/`, with one `epoch_<N>.pt`
per saved epoch, `best_model.pt` when validation is enabled, and a `train.log`.

```{argparse-cli} spaGFM.stRoamer.training.CLI_run_train_ft
:prog: spagfm-finetune
```

(cli-finetune-inference)=
## spagfm-finetune-inference

Applies fine-tuned checkpoints to test graphs. For each graph it writes
`<graph>_ft_predictions.<format>` with a `<checkpoint>_prediction` and a
`<checkpoint>_confidence` column per checkpoint.

```bash
spagfm-finetune-inference \
    --graph-paths splits/test.pt \
    --checkpoint-root splits/ft_checkpoints \
    --output-dir predictions/ \
    --save-attention
```

```{argparse-cli} spaGFM.stRoamer.inference.CLI_run_inference_ft
:prog: spagfm-finetune-inference
```

(cli-evaluate)=
## spagfm-evaluate

Evaluates saved embeddings on a node-level task. It reads every file in
`--embedding-dir` whose name ends with `--output-suffix`; graphs need a
`dataset` attribute, the label attribute and the embedding attribute.

```bash
spagfm-evaluate \
    --embedding-dir embeddings/ \
    --output-suffix spaGFM.pt \
    --save-path evaluation/ \
    --method linear_probe_node \
    --label-attr niche \
    --embedding-attr subgraph_emb
```

```{argparse-cli} spaGFM.stRoamer.evaluation.CLI_evaluation
:prog: spagfm-evaluate
```

(cli-plot-umap)=
## spagfm-plot-umap

Computes a UMAP from an `adata.obsm` representation across one or more `.h5ad`
files and saves one figure per color key.

```bash
spagfm-plot-umap figures/ embeddings/ X_subgraph_emb_wl_8 \
    --color-keys niche cell_type \
    --max-cells-per-file 50000
```

```{argparse-cli} spaGFM.stRoamer.utils.CLI_plot_UMAP
:prog: spagfm-plot-umap
```
