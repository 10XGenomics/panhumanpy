"""
Test annotation functionality in panhumanpy.
"""

import sys
from pathlib import Path

import anndata
import h5py
import numpy as np
import pytest
from scipy.sparse import csr_matrix

from panhumanpy import AzimuthNN_base, annotate_core
from panhumanpy.ANNotate import annotate
from panhumanpy.ANNotate_tools import ReadQueryObj

TEST_FILE = Path(__file__).resolve().parent.parent / "queries" / "test_obj.h5ad"

pytestmark = pytest.mark.skipif(
    not TEST_FILE.exists(), reason=f"Test file {TEST_FILE} not found"
)

MODEL_VERSIONS = ["v0", "v1"]

INFERENCE_KEYS = [
    "hierarchical_label_preds",
    "class_preds",
    "probability_of_preds",
    "softmax_vals_all",
]

OUTPUT_KEYS = [
    "full_hierarchical_labels",
    "level_zero_labels",
    "final_level_labels",
    "final_level_softmax_prob",
    "full_consistent_hierarchy",
]


@pytest.fixture(scope="module")
def test_obj():
    return anndata.read_h5ad(TEST_FILE)


@pytest.mark.parametrize("model_version", MODEL_VERSIONS)
def test_azimuthnn_base_pipeline(model_version):
    """Run the step-by-step pipeline from an h5ad file."""
    azimuth = AzimuthNN_base(model_version=model_version, eval_batch_size=32)
    azimuth.query_h5ad(str(TEST_FILE))
    azimuth.process_query()

    inference_outputs = azimuth.run_inference_model()
    assert isinstance(inference_outputs, dict)
    for key in INFERENCE_KEYS:
        assert key in inference_outputs, f"Missing key '{key}' in inference outputs"

    if model_version != "v0":
        azimuth.calibrate_predictions()

    processed = azimuth.process_outputs()
    assert isinstance(processed, dict)
    for key in OUTPUT_KEYS:
        assert key in processed, f"Missing key '{key}' in processed outputs"
        assert len(processed[key]) == azimuth.num_cells


def test_azimuthnn_base_from_anndata_and_refine(test_obj):
    """Run from an in-memory AnnData object, refine labels, and pack."""
    azimuth = AzimuthNN_base(model_version="v1", eval_batch_size=32)
    azimuth.query_adata(test_obj)
    azimuth.process_query()
    azimuth.run_inference_model()
    azimuth.calibrate_predictions()
    azimuth.process_outputs()
    for level in ["broad", "medium", "fine"]:
        azimuth.refine_labels(refine_level=level)
    cells_meta = azimuth.update_cells_meta()

    for col in ["azimuth_broad", "azimuth_medium", "azimuth_fine"]:
        assert col in cells_meta.columns
    assert cells_meta.shape[0] == test_obj.n_obs

    annotated = azimuth.pack_adata()
    assert annotated.n_obs == test_obj.n_obs
    assert "azimuth_broad" in annotated.obs.columns


def test_pack_adata_saves_file(test_obj, tmp_path):
    """pack_adata writes an h5ad file to the requested path."""
    azimuth = AzimuthNN_base(model_version="v1", eval_batch_size=32)
    azimuth.query_adata(test_obj)
    azimuth.process_query()
    azimuth.run_inference_model()
    azimuth.calibrate_predictions()
    azimuth.process_outputs()
    azimuth.update_cells_meta()

    out_path = tmp_path / "annotated.h5ad"
    azimuth.pack_adata(save_path=str(out_path))
    assert out_path.exists()
    assert anndata.read_h5ad(out_path).n_obs == test_obj.n_obs


@pytest.mark.parametrize("model_version", MODEL_VERSIONS)
def test_annotate_core(test_obj, model_version):
    """annotate_core runs the full pipeline in one call."""
    results = annotate_core(
        X_query=csr_matrix(test_obj.X),
        query_features=test_obj.var_names.tolist(),
        cells_meta=test_obj.obs,
        annotation_pipeline="supervised",
        eval_batch_size=32,
        normalization_override=False,
        norm_check_batch_size=32,
        output_mode="minimal",
        refine_labels=False,
        model_version=model_version,
    )

    assert isinstance(results, dict)
    assert "azimuth_object" in results
    assert "cells_meta" in results
    assert isinstance(results["azimuth_object"], AzimuthNN_base)
    assert "level_zero_labels" in results["cells_meta"].columns
    assert results["cells_meta"].shape[0] == test_obj.n_obs


def test_annotate_core_rejects_bad_output_mode(test_obj):
    """annotate_core validates output_mode."""
    with pytest.raises(ValueError):
        annotate_core(
            X_query=csr_matrix(test_obj.X),
            query_features=test_obj.var_names.tolist(),
            cells_meta=test_obj.obs,
            annotation_pipeline="supervised",
            eval_batch_size=32,
            normalization_override=False,
            norm_check_batch_size=32,
            output_mode="not-a-mode",
            refine_labels=False,
        )


def test_azimuthnn_base_type_checks():
    """Constructor validates argument types."""
    with pytest.raises(TypeError):
        AzimuthNN_base(annotation_pipeline=1)
    with pytest.raises(TypeError):
        AzimuthNN_base(eval_batch_size="big")


@pytest.fixture(scope="module")
def tenx_h5(test_obj, tmp_path_factory):
    """Write the test data as a 10x Genomics filtered_feature_bc_matrix.h5."""
    path = tmp_path_factory.mktemp("tenx") / "sample_filtered_feature_bc_matrix.h5"
    mat = csr_matrix(test_obj.X).T.tocsc().astype(np.int32)  # genes x cells
    genes = test_obj.var_names.astype(str).tolist()
    with h5py.File(path, "w") as f:
        grp = f.create_group("matrix")
        grp.create_dataset("data", data=mat.data)
        grp.create_dataset("indices", data=mat.indices.astype(np.int64))
        grp.create_dataset("indptr", data=mat.indptr.astype(np.int64))
        grp.create_dataset("shape", data=np.array(mat.shape, dtype=np.int32))
        grp.create_dataset(
            "barcodes",
            data=np.array(test_obj.obs_names.astype(str).tolist(), dtype="S"),
        )
        feats = grp.create_group("features")
        feats.create_dataset("id", data=np.array(genes, dtype="S"))
        feats.create_dataset("name", data=np.array(genes, dtype="S"))
        feats.create_dataset(
            "feature_type", data=np.array(["Gene Expression"] * len(genes), dtype="S")
        )
        feats.create_dataset(
            "genome", data=np.array(["GRCh38"] * len(genes), dtype="S")
        )
    return path


def test_read_query_obj_10x_h5(test_obj, tenx_h5):
    """ReadQueryObj reads a 10x Genomics .h5 file."""
    query_obj = ReadQueryObj(str(tenx_h5))
    assert query_obj.X_query().shape == (test_obj.n_obs, test_obj.n_vars)
    assert len(query_obj.query_features()) == test_obj.n_vars


def test_read_query_obj_rejects_other_filetypes(tmp_path):
    """ReadQueryObj only accepts .h5 and .h5ad files."""
    with pytest.raises(ValueError):
        ReadQueryObj(str(tmp_path / "counts.csv"))


def test_azimuthnn_base_query_h5ad_accepts_10x_h5(test_obj, tenx_h5):
    """query_h5ad loads a 10x .h5 file and the pipeline runs on it."""
    azimuth = AzimuthNN_base(model_version="v1", eval_batch_size=32)
    azimuth.query_h5ad(str(tenx_h5))
    assert azimuth.num_cells == test_obj.n_obs
    azimuth.process_query()
    azimuth.run_inference_model()
    azimuth.calibrate_predictions()
    processed = azimuth.process_outputs()
    assert len(processed["level_zero_labels"]) == test_obj.n_obs


def test_annotate_cli_on_10x_h5(test_obj, tenx_h5, monkeypatch):
    """The annotate CLI runs on a 10x .h5 file and writes an .h5ad file."""
    monkeypatch.setattr(sys, "argv", ["annotate", str(tenx_h5), "-mv", "v1"])
    annotate()
    out_path = tenx_h5.parent / "sample_filtered_feature_bc_matrix_ANN.h5ad"
    assert out_path.exists()
    annotated = anndata.read_h5ad(out_path)
    assert annotated.n_obs == test_obj.n_obs
    assert "azimuth_broad" in annotated.obs.columns
