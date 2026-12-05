"""Feature-scale matched support generation module (14x14 grid, K_int=4, K_ctx=12).

Provides deterministic support construction for:
- M1*: Fixed central 2x2 proxy (4 interior tokens) + outer 1-cell ring (12 context tokens)
- M2*: Natural footprint top-4 coverage interior + strict exterior (coverage==0) 12 context tokens

Guarantees:
1. Interior tokens count == 4 exactly
2. Context tokens count == 12 exactly
3. Interior and Context are mutually disjoint
4. Context footprint coverage == 0.0 strictly (no target building footprint overlap)
5. Zero-tolerance for empty masks: masks with 0 positive pixels raise ValueError
6. Context selection: Token center to footprint minimum Euclidean distance (dist_map[8::16, 8::16])
7. Fully deterministic across platforms (lexsort with raster order tie-breaking)
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt


def compute_m1_support_14x14() -> np.ndarray:
    """Return fixed M1* support mask of shape (2, 14, 14).
    
    Channel 0: 4 central interior tokens [(6,6), (6,7), (7,6), (7,7)]
    Channel 1: 12 outer ring context tokens
    """
    support = np.zeros((2, 14, 14), dtype=np.float32)
    # interior: center 2x2
    support[0, 6:8, 6:8] = 1.0
    # context: outer ring [5..8]x[5..8] minus center
    support[1, 5:9, 5:9] = 1.0
    support[1, 6:8, 6:8] = 0.0
    return support


def compute_m2_support_14x14(mask_224: np.ndarray) -> np.ndarray:
    """Compute footprint-derived matched support of shape (2, 14, 14).
    
    Args:
        mask_224: 2D binary numpy array of shape (224, 224), dtype float32 or uint8.
        
    Returns:
        support: (2, 14, 14) float32 array where channel 0 is interior (4 tokens)
                 and channel 1 is context (12 tokens).
                 
    Raises:
        ValueError: if mask_224 contains 0 positive pixels (all empty).
    """
    num_positive_pixels = int((mask_224 > 0).sum())
    if num_positive_pixels == 0:
        raise ValueError(
            "Received an empty footprint mask (0 positive pixels). "
            "Empty masks indicate a data/pipeline fault and must not be silently infilled."
        )
        
    support = np.zeros((2, 14, 14), dtype=np.float32)
    
    # 1. Compute 14x14 cell coverage
    coverage = mask_224.reshape(14, 16, 14, 16).mean(axis=(1, 3))
    cov_flat = coverage.ravel()  # shape (196,)
    
    # 2. Interior Selection (4 tokens)
    covered_indices = np.where(cov_flat > 0)[0]
    if len(covered_indices) >= 4:
        # Sort descending by coverage, tie-break by index (raster order)
        order = np.lexsort((np.arange(196), -cov_flat))
        interior_indices = order[:4]
    else:
        # Infill required: only for non-empty masks with < 4 natural tokens (<0.022% in Turkey)
        ys, xs = np.where(mask_224 > 0)
        cy_cell = float(ys.mean()) / 16.0
        cx_cell = float(xs.mean()) / 16.0
            
        grid_r, grid_c = np.indices((14, 14))
        dist_to_center = (grid_r + 0.5 - cy_cell) ** 2 + (grid_c + 0.5 - cx_cell) ** 2
        dist_flat = dist_to_center.ravel()
        
        int_list: list[int] = []
        if len(covered_indices) > 0:
            cov_sorted = covered_indices[np.lexsort((covered_indices, -cov_flat[covered_indices]))]
            int_list.extend(cov_sorted.tolist())
            
        remaining_order = np.lexsort((np.arange(196), dist_flat))
        for idx in remaining_order:
            if idx not in int_list:
                int_list.append(int(idx))
            if len(int_list) == 4:
                break
        interior_indices = np.array(int_list[:4], dtype=int)
        
    for idx in interior_indices:
        r, c = divmod(idx, 14)
        support[0, r, c] = 1.0
        
    # 3. Context Selection (12 tokens, strictly exterior)
    # Candidates: all cells with coverage == 0 and not in interior
    exterior_candidates = np.where((cov_flat == 0) & (support[0].ravel() == 0))[0]
    
    # Minimum Euclidean distance from token center (r*16+8, c*16+8) to nearest footprint pixel
    dist_map = distance_transform_edt(1.0 - (mask_224 > 0).astype(np.float32))
    cell_dists = dist_map[8::16, 8::16].ravel()
        
    ext_dists = cell_dists[exterior_candidates]
    ext_order = np.lexsort((exterior_candidates, ext_dists))
    selected_context = exterior_candidates[ext_order[:12]]
    
    for idx in selected_context:
        r, c = divmod(idx, 14)
        support[1, r, c] = 1.0
        
    return support
