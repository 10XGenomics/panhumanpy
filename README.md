# panhumanpy

Hierarchical cell type annotation for human single-cell RNA-seq data using the
Azimuth Neural Network. Given an expression matrix, `panhumanpy` predicts a
full cell type hierarchy for every cell, provides calibrated confidence
scores, and can refine labels to consistent broad, medium, and fine
granularity levels.

## Acknowledgments

Pan-human Azimuth was developed by the [Satija Lab](https://satijalab.org) at
the New York Genome Center, in collaboration with 10x Genomics and partners
through NIH HuBMAP. The model, training data curation, and original `panhumanpy`
package are the work of the Satija Lab and co-authors; this repository is
maintained with 10x Genomics. We are grateful to Rahul Satija and the Satija
Lab for making this resource available.

## Installation

Requires Python 3.9 to 3.13.

```bash
pip install git+https://github.com/10XGenomics/panhumanpy.git
```

For GPU inference, replace the CPU runtime with the GPU build of ONNX Runtime
(the two packages share files, so install only one of them):

```bash
pip uninstall -y onnxruntime
pip install onnxruntime-gpu
```

panhumanpy uses the CUDA provider automatically when it is available and falls
back to the CPU otherwise.

## Quick start

```python
import panhumanpy as ph
import scanpy as sc

# Raw integer counts from a 10x Genomics filtered_feature_bc_matrix.h5 file
query = sc.read_10x_h5("sample_filtered_feature_bc_matrix.h5")
query.var_names_make_unique()

azimuth = ph.AzimuthNN_base(model_version="v1")
azimuth.query_adata(query)
azimuth.process_query()
azimuth.run_inference_model()
azimuth.calibrate_predictions()
azimuth.process_outputs()
azimuth.refine_labels(refine_level="broad")
azimuth.update_cells_meta()

annotated = azimuth.pack_adata(save_path="annotated.h5ad")
```

The input is a 10x Genomics `filtered_feature_bc_matrix.h5` file, read with
`scanpy.read_10x_h5` as above.

The same can be done from the command line. `annotate` reads a 10x Genomics
`.h5` file (or an `.h5ad` file) and writes the annotated data next to the input
as `<name>_ANN.h5ad`:

```bash
annotate /path/to/sample_filtered_feature_bc_matrix.h5
```

See `annotate --help` for options. `AzimuthNN_base.query_h5ad()` accepts the
same file types.

## Models

Model weights (ONNX), label encoders, and the feature panel ship inside the
package under `src/panhumanpy/_tools/`.

| Version        | Notes                                                              |
|----------------|--------------------------------------------------------------------|
| `v0`           | Initial model                                                      |
| `v1` (default) | Adds calibrated predictions (entropy-informed temperature scaling) |

## Tutorial

See [tutorial_panhumanpy.ipynb](tutorial_panhumanpy.ipynb). Set `query_path` in
the notebook to your own 10x Genomics `filtered_feature_bc_matrix.h5` file;
install the notebook extra with `pip install "panhumanpy[notebook]"`.

## Citation

If you use Pan-human Azimuth, please cite:

> Sarkar, S., Li, Z., Molla, G., Shenoy, A., Zhang, B., Collins, D.,
> Vasilevsky, N., Gaut, J. P., Puig-Barbe, A., Bueckle, A.,
> Osumi-Sutherland, D., Börner, K., Jain, S., & Satija, R.
> *Organism-scale annotation with Pan-human Azimuth.* bioRxiv (2026).
> <https://doi.org/10.64898/2026.07.16.738997>

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT. See [LICENSE](LICENSE).
