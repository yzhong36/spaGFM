from spaGFM.stRoamer.inference.inference_ft import inference_ft
import torch
from spaGFM.stRoamer.utils.rw_sampler import get_patterns
from spaGFM.stRoamer.utils.helper import set_seed

def run_inference_ft(graph, model_file, device, batch_size=256, use_amp=False, amp_dtype="bfloat16"):
    """Predict with a fine-tuned spaGFM checkpoint.

    Only checkpoints fine-tuned with ``subgraph_pooling="attn"`` are supported.

    Args:
        graph: PyG ``Data`` object with node features ``x`` and ``edge_index``.
        model_file: Path to a checkpoint written by
            :func:`~spaGFM.stRoamer.training.run_train_ft.run_ft`.
        device: Device to run on.
        batch_size: Number of nodes per batch.
        use_amp: Whether to use automatic mixed precision.
        amp_dtype: ``"bfloat16"`` or ``"float16"``.

    Returns:
        Tuple ``(attn_weights, logits)``. ``attn_weights`` has shape
        ``[num_nodes, n_total_rw, 1]`` and holds the weight of every random walk
        in the node's prediction; ``logits`` has shape
        ``[num_nodes, output_dim]``.
    """

    model_files = torch.load(model_file, weights_only=True, map_location=device)
    params = model_files['ft_params']
    set_seed(2025)
    patterns = get_patterns(graph, params, batch_size=8192)
    params['device'] = device
    params['use_amp'] = use_amp
    params['amp_dtype'] = amp_dtype
    
    attn_weights_output, logits_output = inference_ft(graph, patterns, model_file, params, batch_size=batch_size)
    return attn_weights_output, logits_output
