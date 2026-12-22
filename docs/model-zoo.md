# Model zoo

Pretrained spaGFM models are hosted on
[Hugging Face](https://huggingface.co/tinywind123/spaGFM).

| Model | Species | Parameters | Checkpoint |
| --- | --- | --- | --- |
| `human_36M` | Human | 36M | [`spaGFM/human_36M.pt`](https://huggingface.co/tinywind123/spaGFM/blob/main/spaGFM/human_36M.pt) |
| `human_317M` | Human | 317M | [`spaGFM/human_317M.pt`](https://huggingface.co/tinywind123/spaGFM/blob/main/spaGFM/human_317M.pt) |
| `mouse_36M` | Mouse | 36M | [`spaGFM/mouse_36M.pt`](https://huggingface.co/tinywind123/spaGFM/blob/main/spaGFM/mouse_36M.pt) |
| `mouse_317M` | Mouse | 317M | [`spaGFM/mouse_317M.pt`](https://huggingface.co/tinywind123/spaGFM/blob/main/spaGFM/mouse_317M.pt) |

The tutorials use `human_317M` for zero-shot inference and `human_36M` as the
backbone for fine-tuning.

## What is in the collection

| Folder | Contents |
| --- | --- |
| `spaGFM/` | The pretrained spaGFM checkpoints listed above. |
| `scFM/` | Weights of the single-cell foundation models used to initialize cell features, for example `scFM/scGPT_human`. |
| `demo_data/` | Processed CosMx human lung samples in `.h5ad` format, used by the {doc}`tutorials <tutorials/index>`. |

## Download

Everything at once (about 12.7 GB):

```python
from huggingface_hub import snapshot_download

model_path = snapshot_download(
    repo_id="tinywind123/spaGFM",
    local_dir="spaGFM_model",
)
```

A single checkpoint:

```python
from huggingface_hub import hf_hub_download

checkpoint = hf_hub_download(
    repo_id="tinywind123/spaGFM",
    filename="spaGFM/human_36M.pt",
    local_dir="spaGFM_model",
)
```

## Load

```python
import torch
from spaGFM.stRoamer.inference.run_inference import load_checkpoint

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = load_checkpoint("spaGFM_model/spaGFM/human_36M.pt", device=device)

model["params"]        # model configuration
model["model_state"]   # weights
```

Continue with the {doc}`quickstart` to build a graph and run inference.
