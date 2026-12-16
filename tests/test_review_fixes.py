"""
Regression tests for hierarchy validation, label levels, metadata
coercion, feature reordering and ONNX execution providers.
"""

from pathlib import Path

import anndata
import numpy as np
import onnxruntime as ort
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from panhumanpy import AzimuthNN_base
from panhumanpy import ANNotate_tools as tools

TEST_FILE = Path(__file__).resolve().parent.parent / "queries" / "test_obj.h5ad"
needs_data = pytest.mark.skipif(
    not TEST_FILE.exists(), reason=f"Test file {TEST_FILE} not found"
)


def _run_pipeline(adata, mode="minimal"):
    azimuth = AzimuthNN_base(model_version="v1", eval_batch_size=64)
    azimuth.query_adata(adata)
    azimuth.process_query()
    azimuth.run_inference_model()
    azimuth.calibrate_predictions()
    processed = azimuth.process_outputs(mode=mode)
    return azimuth, processed


# ---- hierarchy consistency -------------------------------------------------


def test_hierarchy_consistent_paths():
    labels = ["A", "A|B", "A|B|C"]
    assert tools.if_full_consistent_hierarchy(labels, 3) is True


def test_hierarchy_rejects_changed_ancestor():
    # same last node "B" but a different parent: not a consistent path
    labels = ["A|B", "C|B|D"]
    assert not tools.if_full_consistent_hierarchy(labels, 2)


def test_hierarchy_rejects_changed_ancestor_with_empty_padding():
    labels = ["A|B|", "X|B||"]
    assert not tools.if_full_consistent_hierarchy(labels, 2)


def test_hierarchy_single_level():
    assert tools.if_full_consistent_hierarchy(["A"], 1)


# ---- per-level labels in detailed output ------------------------------------


@needs_data
def test_detailed_output_levels_match_hierarchy():
    adata = anndata.read_h5ad(TEST_FILE)
    _, processed = _run_pipeline(adata, mode="detailed")
    paths = [str(p).split("|") for p in processed["full_hierarchical_labels"]]
    assert list(processed["level_zero_labels"]) == [p[0] for p in paths]
    for level in range(1, 4):
        got = list(processed[f"level_{level}_labels"])
        for cell, path in enumerate(paths):
            if len(path) > level:
                assert got[cell] == path[level], (level, cell)


# ---- metadata coercion when packaging ---------------------------------------


@needs_data
def test_pack_adata_saves_mixed_type_metadata(tmp_path):
    adata = anndata.read_h5ad(TEST_FILE)
    adata.obs["mixed"] = pd.Series(
        [i if i % 2 else str(i) for i in range(adata.n_obs)],
        index=adata.obs_names,
        dtype=object,
    )
    azimuth, _ = _run_pipeline(adata)
    azimuth.update_cells_meta()
    out = tmp_path / "mixed.h5ad"
    azimuth.pack_adata(save_path=str(out))
    assert anndata.read_h5ad(out).n_obs == adata.n_obs


# ---- feature reordering ------------------------------------------------------


def test_reorder_subset_data_matrix_values_order_and_dtype():
    query_features = ["g3", "extra", "g1", "g5"]
    template = ["g1", "g2", "g3", "g4", "g5"]
    dense = np.array(
        [[1, 9, 2, 3], [0, 8, 4, 0], [5, 7, 0, 6]], dtype=np.float32
    )
    out = tools.reorder_subset_data_matrix(
        csr_matrix(dense), query_features, template
    )
    # columns follow the template; "extra" is dropped; g2 and g4 are zeros
    expected = np.array(
        [[2, 0, 1, 0, 3], [4, 0, 0, 0, 0], [0, 0, 5, 0, 6]], dtype=np.float32
    )
    assert out.shape == (3, 5)
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out.toarray(), expected)


# ---- ONNX execution providers -------------------------------------------------


def test_onnx_providers_prefers_cuda_with_cpu_fallback(monkeypatch):
    monkeypatch.setattr(
        ort,
        "get_available_providers",
        lambda: ["TensorrtExecutionProvider", "CUDAExecutionProvider",
                 "CPUExecutionProvider"],
    )
    assert tools.onnx_providers() == [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]


def test_onnx_providers_cpu_only(monkeypatch):
    monkeypatch.setattr(
        ort, "get_available_providers", lambda: ["CPUExecutionProvider"]
    )
    assert tools.onnx_providers() == ["CPUExecutionProvider"]
