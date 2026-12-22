# Tutorials

The tutorials are Jupyter notebooks that run end to end on the demo data shipped
with the {doc}`model zoo <../model-zoo>`: three replicates of human
[CosMx lung tissue](https://brukerspatialbiology.com/products/cosmx-spatial-molecular-imager/ffpe-dataset/nsclc-ffpe-dataset/)
with annotated cell type and niche labels.

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} Zero-shot inference for label transfer
:link: notebooks/01_zeroshot_inference
:link-type: doc

Embed cells with the pretrained spaGFM-317M model, then transfer cell type and
niche labels from one replicate to the others with a kNN classifier. No
training involved.

{bdg-primary-line}`inference` {bdg-secondary-line}`kNN label transfer`
:::

:::{grid-item-card} Fine-tuning for label prediction
:link: notebooks/02_ft_inference
:link-type: doc

Add a classification head to spaGFM-36M, fine-tune it to predict niche labels
with separate training, validation and test replicates, and evaluate per niche.

{bdg-primary-line}`fine-tuning` {bdg-secondary-line}`classification`
:::
::::

:::{note}
The notebooks are shown with the outputs saved in the repository; they are not
re-executed when this site is built. To run them yourself, open them from the
[`tutorials/`](https://github.com/yzhong36/spaGFM/tree/main/tutorials) folder in
an environment where spaGFM is {doc}`installed <../installation>`. A GPU is
recommended.
:::

```{toctree}
:hidden:
:maxdepth: 1

Zero-shot label transfer <notebooks/01_zeroshot_inference>
Fine-tuning for label prediction <notebooks/02_ft_inference>
```
