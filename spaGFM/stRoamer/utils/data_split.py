import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse.csgraph import dijkstra
from sklearn.cluster import KMeans

def get_split(graph, setting, **fov_group_kwargs):
    """Split the nodes of a graph into training, validation and test sets.

    Args:
        graph: PyG ``Data`` object.
        setting: Random node splits with the given train / validation / test
            fractions: ``"low"`` (10 / 10 / 80 %), ``"median"`` (50 / 25 / 25 %),
            ``"high"`` (60 / 20 / 20 %) or ``"very_high"`` (80 / 10 / 10 %).
            ``"fov_group"`` holds out groups of neighboring FOVs instead, see
            :func:`fov_group_split`; the graph then needs ``fov``, ``pos`` and
            ``edge_index``.
        **fov_group_kwargs: Passed to :func:`fov_group_split`.

    Returns:
        Dict with boolean node masks under ``"train"``, ``"val"`` and ``"test"``.
    """
    if setting == 'fov_group':
        missing = [name for name in ('fov', 'pos', 'edge_index') if getattr(graph, name, None) is None]
        if missing:
            raise AttributeError(f"The 'fov_group' split needs graph attribute(s) {missing}.")
        return fov_group_split(graph.fov, graph.pos, graph.edge_index, **fov_group_kwargs)

    if setting == 'low':
        train_split = 0.1
        val_split = 0.1
    elif setting == 'median':
        train_split = 0.5
        val_split = 0.25
    elif setting == 'high':
        train_split = 0.6
        val_split = 0.2
    elif setting == 'very_high':
        train_split = 0.8
        val_split = 0.1
    else:
        raise ValueError("Split setting error!")

    num_nodes = graph.num_nodes
    idx = torch.randperm(num_nodes)

    train_idx = idx[:int(num_nodes * train_split)]
    val_idx = idx[int(num_nodes * train_split):int(num_nodes * (train_split + val_split))]
    test_idx = idx[int(num_nodes * (train_split + val_split)):]

    train_mask = idx2mask(train_idx, num_nodes)
    val_mask = idx2mask(val_idx, num_nodes)
    test_mask = idx2mask(test_idx, num_nodes)

    split = {'train': train_mask, 'val': val_mask, 'test': test_mask}

    return split

def idx2mask(idx, num_instances):
    mask = torch.zeros(num_instances, dtype=torch.bool)
    mask[idx] = 1
    return mask


def fov_group_split(fov, coords, edge_index, n_regions=4, buffer_hops=48, seed=None):
    """Held-out region split: whole groups of neighbouring FOVs are held out.

    The FOVs are grouped into n_regions contiguous regions by k-means on the FOV centroids. About one
    third of the regions is the test set, one sixth (at least one) the validation set and the rest the
    training set (4 regions: 1 / 1 / 2). Training and validation cells within buffer_hops graph hops of a test cell
    are dropped (they are in no mask), so that the walks of a training cell and of a test cell do not
    visit the same cells.

    The defaults hold for walk lengths up to 64, so every walk length is scored on the same cells:
    over the 128 random walks of a cell, the farthest cell reached is within 24 hops for 99% of cells
    at walk length 64 (8 hops at walk length 8), and 48 = 2 * 24.

    fov: FOV id of every cell [N]; coords: cell coordinates [N, 2]; edge_index: cell graph [2, E].
    seed: layout seed; drawn from the torch RNG when None, so repeated calls give different layouts.
    """
    fov, coords, edges = (np.asarray(v.cpu() if torch.is_tensor(v) else v) for v in (fov, coords, edge_index))
    num_nodes = fov.shape[0]
    if seed is None:
        seed = int(torch.randint(0, 2**31 - 1, (1,)))

    # k-means on the FOV centroids -> regions of whole FOVs
    fov_ids, fov_of_cell = np.unique(fov, return_inverse=True)
    cells_per_fov = np.bincount(fov_of_cell)
    centroids = np.stack([np.bincount(fov_of_cell, weights=coords[:, dim]) / cells_per_fov for dim in (0, 1)], axis=1)
    n_regions = min(n_regions, len(fov_ids))
    region = KMeans(n_clusters=n_regions, n_init=10, random_state=seed).fit_predict(centroids)[fov_of_cell]

    order = np.random.default_rng(seed).permutation(n_regions)
    n_test, n_val = max(1, round(n_regions / 3)), max(1, round(n_regions / 6))
    test = np.isin(region, order[:n_test])
    val = np.isin(region, order[n_test:n_test + n_val])

    # buffer: cells within buffer_hops graph hops of a test cell
    adjacency = sp.csr_matrix((np.ones(edges.shape[1], dtype=np.int8), (edges[0], edges[1])), shape=(num_nodes, num_nodes))
    hops_to_test = dijkstra(adjacency, directed=False, indices=np.flatnonzero(test), unweighted=True,
                            min_only=True, limit=buffer_hops)
    near_test = np.isfinite(hops_to_test) & ~test
    train = ~test & ~val & ~near_test
    val = val & ~near_test
    if not (train.any() and val.any()):
        raise ValueError(
            f"The 'fov_group' split left no training or validation cells ({n_regions} regions, "
            f"buffer_hops={buffer_hops}). Use fewer regions or a smaller buffer."
        )

    return {'train': torch.from_numpy(train), 'val': torch.from_numpy(val), 'test': torch.from_numpy(test)}
