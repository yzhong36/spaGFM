# Release notes

## 1.0.0

Initial public release.

- Pretrained human and mouse models with 36M and 317M parameters
  ({doc}`model-zoo`).
- Graph construction from `AnnData`, with cell features from scGPT or
  scConcept.
- Zero-shot inference producing cell-level and neighborhood-level embeddings.
- Fine-tuning for node-level classification and regression, with
  attention-based pooling over random walks.
- Command-line tools for inference, fine-tuning, evaluation and plotting
  ({doc}`cli`).
- Tutorials for zero-shot label transfer and fine-tuning
  ({doc}`tutorials/index`).
