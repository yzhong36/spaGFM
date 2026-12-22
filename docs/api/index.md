# API reference

The Python API lives in the `spaGFM.stRoamer` package. Import functions from
their modules, for example:

```python
from spaGFM.stRoamer.utils.data_build import initial_pyG_graph
from spaGFM.stRoamer.inference.run_inference import load_checkpoint, run_inference
```

Names in the tables below are relative to `spaGFM.stRoamer`. The pages are
generated from the source code. For task-oriented walkthroughs, see the
{doc}`../quickstart` and the {doc}`../tutorials/index`; for batch jobs, see the
{doc}`command-line tools <../cli>`.

## Data preparation

Build the cellular graph and the cell features that spaGFM takes as input.

```{eval-rst}
.. currentmodule:: spaGFM.stRoamer

.. autosummary::
   :toctree: generated
   :nosignatures:

   utils.data_build.initial_pyG_graph
   utils.training_build.build_training_data
   utils.data_build.build_delaunay_edge_index
   utils.data_build.build_delaunay_graph
   utils.pyg_graph.data_from_adata_pyg_graph
   utils.rw_sampler.get_patterns
```

## Inference

Load a pretrained checkpoint and compute cell and neighborhood embeddings.

```{eval-rst}
.. currentmodule:: spaGFM.stRoamer

.. autosummary::
   :toctree: generated
   :nosignatures:

   inference.run_inference.load_checkpoint
   inference.run_inference.run_inference
   inference.run_inference.graph_from_h5ad
   inference.inference.inference
```

## Fine-tuning

Train a prediction head on top of a pretrained model and apply it to new data.

```{eval-rst}
.. currentmodule:: spaGFM.stRoamer

.. autosummary::
   :toctree: generated
   :nosignatures:

   training.run_train_ft.run_ft
   inference.run_inference_ft.run_inference_ft
   inference.run_inference_ft_attention.run_inference_ft_attention
```

## Models

The pretraining model, its fine-tuning variant and the transformer encoder they share.

```{eval-rst}
.. currentmodule:: spaGFM.stRoamer

.. autosummary::
   :toctree: generated
   :nosignatures:

   models.stRoamer.stRoamer
   models.stRoamer_ft.stRoamer_ft
   models.encoder.Transformer_Encoder
```

## Evaluation

Splits, downstream probes and metrics used to benchmark embeddings.

```{eval-rst}
.. currentmodule:: spaGFM.stRoamer

.. autosummary::
   :toctree: generated
   :nosignatures:

   utils.data_split.get_split
   utils.data_split.fov_group_split
   utils.model_downstream.linear_probe_node
   utils.model_downstream.knn_node
   utils.model_downstream.kmeans_node
   utils.metric_eval.evaluate
```

## Training utilities

Building blocks used during pretraining and fine-tuning.

```{eval-rst}
.. currentmodule:: spaGFM.stRoamer

.. autosummary::
   :toctree: generated
   :nosignatures:

   utils.training_func.mask_feature
   utils.training_func.mask_patterns
   utils.scheduler.get_scheduler
   utils.helper.set_seed
   utils.helper.model_device
   utils.helper.get_model_parameters
```
