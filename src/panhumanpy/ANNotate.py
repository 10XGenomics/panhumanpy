"""
Azimuth Cell Annotation: Neural network-based hierarchical cell type 
annotation for single-cell RNA-seq data.

This module provides tools for hierarchical cell type annotation and 
interpretation based on single-cell RNA-seq data using the Azimuth 
neural network model trained on annotated panhuman scRNA-seq data.

Key Components
-------------
AzimuthNN_base : Class
    Low-level class providing fine-grained control over the annotation 
    process. Suitable for advanced users who need detailed control or 
    are processing data in batches to optimize memory usage.

annotate_core : Function
    Core function for script-based automated annotation. Designed for 
    batch processing and integration into analysis pipelines.

Usage Examples
-------------
Interactive usage with high-level interface:
    >>> import anndata
    >>> from panhumanpy import AzimuthNN
    >>> adata = anndata.read_h5ad('my_data.h5ad')
    >>> azimuth = AzimuthNN(adata) # Run minimal annotation pipeline
    >>> azimuth.azimuth_refine()  # Refine annotations
    >>> adata_annotated = azimuth.pack_adata('output.h5ad')  # Save results

For more detailed documentation on specific classes and functions:
    >>> help(AzimuthNN)
    >>> help(AzimuthNN_base)
    >>> help(annotate_core)

Command-line Usage
-----------------
This module can be run as a standalone script to annotate 10x Genomics
.h5 files (or h5ad files):

    annotate /path/to/filtered_feature_bc_matrix.h5 [options]

Required positional argument:
    filepath               Path to input 10x Genomics .h5 file (or 
                            h5ad file) containing single-cell data

Optional arguments:
    -fn, --feature_names_col
                           Column in query.var containing gene 
                            names (default: None)
    -ap, --annotation_pipeline
                           Annotation pipeline to use 
                           (default: 'supervised')
    -ebs, --eval_batch_size
                           Batch size for model inference 
                           (default: 8192)
    -norm, --normalization_override
                           Skip normalization check (default: False)
    -ncbs, --norm_check_batch_size
                           Number of cells to sample for normalization 
                           check (default: 100)
    -om, --output_mode     Output verbosity, 'minimal' or 'detailed' 
                            (default: 'minimal')
    -rf, --refine_labels   Skip hierarchical label refinement
                           (default: use refinement)

Output:
The annotated data will be saved as a new h5ad file in the same directory
as the input file, with '_ANN' appended to the filename. If a file with 
that name already exists, a timestamp (YYYYMMDD_HHMMSS) will be 
automatically appended to prevent overwriting existing results.

Example command:
    annotate my_cells.h5ad -fn feature_name -ebs 4096 -nc 3
"""



from panhumanpy.ANNotate_tools import *


########################################################################
###### Base class for low level interactive usage ######################
model_version_default = 'v1'

class AzimuthNN_base(AutoloadInferenceTools):
    """
    Base class for low-level interactive usage of the Azimuth neural 
    network annotation pipeline.
    
    This class provides a comprehensive framework for single-cell 
    RNA-seq annotation using neural network models. It handles the 
    complete workflow from data loading and preprocessing to inference, 
    post-processing, and result visualization. This includes functionality 
    for refining annotations at different levels of granularity.
    
    Parameters
    ----------
    annotation_pipeline : str, default='supervised'
        The type of annotation pipeline to use.
    eval_batch_size : int, default=8192
        Batch size for inference.
        
    Attributes
    ----------
    query : anndata.AnnData or None
        The AnnData object if loaded.
    X_query : scipy.sparse.csr_matrix or None
        Expression matrix in CSR format.
    query_features : list or None
        List of feature names.
    features_meta : pandas.DataFrame or None
        Feature metadata.
    cells_meta : pandas.DataFrame or None
        Cell metadata.
    num_cells : int or None
        Number of cells in the query.
    processed_outputs : dict or None
        Processed inference results.
    model_version: str, default set to match package major version.
        Model version to use.
        
    Raises
    ------
    TypeError
        If input parameters are not of the correct type.
    RuntimeError
        If model metadata fails to load.
        
    Notes
    -----
    This class is designed for programmatic use and provides 
    fine-grained control over each step of the annotation pipeline. 
    Consider using a higher-level interface for convenience if a 
    standard workflow is sufficient for your needs.
    """
    def __init__(
        self, 
        annotation_pipeline='supervised',
        model_version=model_version_default,
        eval_batch_size=8192
        ):

        if not isinstance(annotation_pipeline, str):
            raise TypeError("annotation_pipeline must be a string")
            
        if not isinstance(eval_batch_size, int):
            raise TypeError("eval_batch_size must be an integer")

        

        self._annotation_pipeline = annotation_pipeline
        self._eval_batch_size = eval_batch_size
        self._model_version = model_version
       
        super().__init__(annotation_pipeline, model_version)

        if not hasattr(self, 'model_meta'):
            raise RuntimeError("Failed to load model metadata")
        if not isinstance(model_version, str):
            raise TypeError("model_version must be a string")
        for meta_key in self.model_meta.keys():
            if not isinstance(meta_key, str):
                raise TypeError("All model metadata keys must be strings")
            setattr(self, meta_key, self.model_meta[meta_key])

        self.query = None
        self.X_query = None
        self.query_features = None
        self.features_meta = None
        self.cells_meta = None
        self.num_cells = None
        self._inference_input_matrix = None

        self._inference_outputs_unprocessed = None
        self.processed_outputs = None
        self._azimuth_refined_labels = {}

        

    def query_stripped(
        self,
        X_query,
        query_features,
        cells_meta
        ):
        """
        Load query data directly from expression matrix and metadata.
        
        This method allows for direct loading of pre-processed 
        expression data without requiring an AnnData object. This is 
        useful for integration with custom preprocessing pipelines.
        
        Parameters
        ----------
        X_query : scipy.sparse.csr_matrix
            Expression matrix with cells as rows and features as columns.
        query_features : list of str
            List of feature names corresponding to columns in X_query.
        cells_meta : pandas.DataFrame
            Cell metadata with rows corresponding to cells in X_query.
            
        Raises
        ------
        TypeError
            If inputs are not of correct type.
        ValueError
            If dimensions of inputs don't match.
            
        Notes
        -----
        This method creates a minimal features_meta DataFrame based on 
        the provided feature names.
        """
        if not isinstance(X_query, csr_matrix):
            raise TypeError("X_query must be a scipy.sparse.csr_matrix")
            
        if not isinstance(query_features, list) or not all(isinstance(f, str) 
            for f in query_features):
            raise TypeError("query_features must be a list of strings")
            
        if not isinstance(cells_meta, pd.DataFrame):
            raise TypeError("cells_meta must be a pandas DataFrame")
            
        if len(query_features) != X_query.shape[1]:
            raise ValueError(
                f"Number of features ({len(query_features)}) "
                f"does not match X_query columns ({X_query.shape[1]})"
            )
            
        if cells_meta.shape[0] != X_query.shape[0]:
            raise ValueError(
                f"Number of cells in metadata "
                f"({cells_meta.shape[0]}) does not match X_query rows "
                f"({X_query.shape[0]})"
                )

        self.X_query = X_query
        self.query_features = query_features
        self.features_meta = pd.DataFrame(
            {'feature_name':query_features},
            index = query_features
            )
        self.cells_meta = cells_meta
        self.num_cells = X_query.shape[0]


    def query_adata(
        self, 
        query_arg,
        feature_names_col=None
        ):
        """
        Load query data from an AnnData object.
        
        Parameters
        ----------
        query_arg : anndata.AnnData
            AnnData object containing expression data and metadata.
        feature_names_col : str, optional
            Column in var DataFrame to use for feature names.
            If None, uses the var_names index.
            
        Notes
        -----
        This method extracts the expression matrix, feature names,
        and metadata from the provided AnnData object.
        """
        query_obj = QueryObj(query_arg)

        self.X_query = query_obj.X_query()
        self.query_features = query_obj.query_features(
            feature_names_col=feature_names_col
        )
        self.features_meta = query_obj.features_meta()
        self.cells_meta = query_obj.cells_meta()
        self.num_cells = self.X_query.shape[0]

    def query_h5ad(
        self, 
        query_filepath,
        feature_names_col=None
        ):
        """
        Load query data from a 10x Genomics .h5 or an H5AD file on disk.
        
        Parameters
        ----------
        query_filepath : str
            Path to the 10x Genomics .h5 file (e.g.
            filtered_feature_bc_matrix.h5) or H5AD file containing the
            query data.
        feature_names_col : str, optional
            Column in var DataFrame to use for feature names.
            If None, uses the var_names index.
            
        Raises
        ------
        ValueError
            If the file is not in .h5 or H5AD format.
            
        Notes
        -----
        This method reads the file from disk and extracts the
        necessary components for inference.
        """
        query_obj = ReadQueryObj(query_filepath)

        self.X_query = query_obj.X_query()
        self.query_features = query_obj.query_features(
            feature_names_col=feature_names_col
        )
        self.features_meta = query_obj.features_meta()
        self.cells_meta = query_obj.cells_meta()
        self.num_cells = self.X_query.shape[0]

    def process_query(
        self,
        normalization_override=False,
        norm_check_batch_size=100
        ):
        """
        Process the query data to prepare it for inference.
        
        This method prepares the expression data for the inference model 
        according to the specified annotation pipeline. The processing steps
        vary depending on the pipeline type, potentially including 
        normalization, feature selection, dimensionality reduction, or 
        other transformations.
        
        Parameters
        ----------
        normalization_override : bool, default=False
            If True, bypasses normalization entirely regardless of
            whether the values are integers or not.
        norm_check_batch_size : int, default=1000
            Batch size for checking normalization status.
            
        Raises
        ------
        TypeError
            If parameters are not of the correct type.
            
        Notes
        -----
        This method must be called after loading query data and before
        running inference. The specific processing
        steps depend on the annotation_pipeline specified during 
        initialization.
        
        Currently, only the 'supervised' annotation pipeline is implemented,
        which normalizes the expression data and aligns it with a reference
        feature panel.
        """

        if not isinstance(normalization_override, bool):
            raise TypeError("normalization override must be a bool")

        if not isinstance(norm_check_batch_size, int):
            raise TypeError("norm_check_batch_size must be an integer")
        
        query_processing_class = InferenceInputData(
            self.X_query,
            self.query_features,
            self.inference_feature_panel,
            normalization_override = normalization_override,
            norm_check_batch_size = norm_check_batch_size
        )

        self._inference_input_matrix = query_processing_class.inference_input(
            annotation_pipeline = self._annotation_pipeline
        )
        

    def run_inference_model(self):
        """
        Run the inference model on the processed query data.
        
        This method executes the neural network inference to generate
        cell type predictions.
        
        Returns
        -------
        dict
            Dictionary of raw inference outputs including hierarchical
            label predictions and probabilities.
            
        Raises
        ------
        AssertionError
            If input matrix has not been initialized by calling 
            process_query().
            
        Notes
        -----
        The raw outputs should typically be processed using the 
        process_outputs() method before further use downstream.
        """

        assert self._inference_input_matrix is not None, (
            "Input matrix not initialized. Call process_query() first."
        )

        inference_class = Inference(
            self._inference_input_matrix,
            self.inference_model,
            self.inference_encoders,
            self._eval_batch_size,
            self.max_depth,
            self._model_version
        )

        self._inference_outputs_unprocessed = inference_class.run_inference()

        return self._inference_outputs_unprocessed

    def calibrate_predictions(self):
        """
        Apply calibration to softmax outputs using trained calibrators.
        
        This method calibrates the softmax probability outputs from each 
        hierarchical level using the corresponding trained calibration models, 
        if available. Calibration improves the reliability and trustworthiness 
        of prediction confidence scores by adjusting for overconfidence or 
        underconfidence in the original model outputs.
        
        Returns
        -------
        dict
            Updated inference outputs dictionary with calibrated results. 
            Contains the same keys as the original inference outputs but with
            calibrated values:
            
            - 'softmax_vals_all': List of calibrated softmax probability arrays,
            one per hierarchical level
            - 'probability_of_preds': Updated maximum probability values from
            the calibrated softmax distributions
            - Other keys remain unchanged from the original inference outputs
            
        Notes
        -----
        - Only applies calibration if calibration method is specified in model 
        metadata and calibrator models are available
        - If no calibration is configured (calibration method is None), the 
        method returns the original inference outputs unchanged
        - Each hierarchical level is calibrated independently using its own
        trained calibrator model
        - Memory management is applied during processing to handle large datasets
        efficiently by cleaning up intermediate results after each level
        
        Raises
        ------
        AssertionError
            If calibration method is not None but the number of available
            calibrator models doesn't match the expected number of hierarchical
            levels (max_depth).
            
        Examples
        --------
        The method is typically called as part of the inference pipeline:
        
        >>> azimuth = AzimuthNN_base()
        >>> # ... load data and run inference ...
        >>> raw_outputs = azimuth.run_inference_model()
        >>> calibrated_outputs = azimuth.calibrate_predictions()
        >>> # Calibrated outputs now have adjusted confidence scores
        
        The calibration process transforms prediction confidence scores:
        
        - Before calibration: Model might be over(/under)-confident 
        (high probabilities for uncertain predictions or vice-versa)
        - After calibration: Probabilities better reflect true prediction
        confidence and uncertainty

        """

        calibration_method = self.model_meta['calibration']
        if calibration_method is not None:
            assert len(self.calibrators)==self.max_depth, (
                "Calibration method is not None, expected number of "
                f"calibrator models: {self.max_depth}, number of "
                f"calibrator models found: {len(self.calibrators)}"
            )

            softmax_all = self._inference_outputs_unprocessed[
                'softmax_vals_all'
            ]

            calibrated_levels_cache = []
            max_probs_levels_cache = []

            for level in range(self.max_depth):
                with MemoryContext():
                    sm_array = softmax_all[level]
                    calibrator_model = self.calibrators[level]

            
                    calibration_obj = CalibrationSingleClassifier(
                        softmax = sm_array,
                        eval_batch_size = self._eval_batch_size
                    )

                    calibrated_sm = calibration_obj.calibrate(
                        calibration_method,
                        calibrator_model
                    )

                    calibrated_levels_cache.append(calibrated_sm)
                    max_probs_levels_cache.append(
                        np.max(calibrated_sm, axis=-1)
                    )

            max_probs = np.column_stack(max_probs_levels_cache)

            self._inference_outputs_unprocessed[
                'softmax_vals_all'
            ] = calibrated_levels_cache

            self._inference_outputs_unprocessed[
                'probability_of_preds'
            ] = max_probs

        return self._inference_outputs_unprocessed

    def process_outputs(self, mode='minimal'):
        """
        Process raw inference outputs into usable predictions.
        
        This method organizes the raw inference outputs into a structured
        dictionary of predictions at various hierarchical levels.
        
        Parameters
        ----------
        mode : str, default='minimal'
            Processing mode: 'minimal' provides essential outputs,
            'detailed' includes additional information for all levels.
            
        Returns
        -------
        dict
            Dictionary of processed outputs including hierarchical labels,
            level-specific labels, and confidence scores.
            
        Raises
        ------
        AssertionError
            If mode is not 'minimal' or 'detailed'.
            
        Notes
        -----
        This method should be called after run_inference_model().
        """

        assert mode in ['minimal','detailed'], (
            "mode for output processing should be either "
            "'minimal' or 'detailed'"
        )

        labels_pred = self._inference_outputs_unprocessed[
            'hierarchical_label_preds'
            ]
        labels_prob = self._inference_outputs_unprocessed[
            'probability_of_preds'
            ]

        output_processing_class = OutputLabels(
            labels_pred,
            labels_prob,
            self.max_depth,
            self.num_cells
        )

        combined_labels = output_processing_class.combined_labels
        level_zero_labels = output_processing_class.level_zero_labels
        final_level_labels = output_processing_class.final_level_labels
        final_level_softmax_prob = (
            output_processing_class.final_level_softmax_prob
        )
        full_consistent_hierarchy = (
            output_processing_class.full_consistent_hierarchy
        )

        self.processed_outputs = {
            'full_hierarchical_labels': combined_labels,
            'level_zero_labels': level_zero_labels,
            'final_level_labels': final_level_labels,
            'final_level_softmax_prob': final_level_softmax_prob,
            'full_consistent_hierarchy': full_consistent_hierarchy
        }

        if mode=='detailed':
            for i in range(1, self.max_depth):
                self.processed_outputs[f'level_{i}_labels'] = (
                output_processing_class.all_level_labels()[i]
            )

        return self.processed_outputs

    def refine_labels(self, refine_level):
        """
        Refine hierarchical labels to a consistent level of granularity.
        
        This method applies post-processing rules to standardize 
        annotations at the specified level of granularity (broad, 
        medium, or fine).
        
        Parameters
        ----------
        refine_level : str
            Level of refinement: 'broad', 'medium', or 'fine'.
            
        Returns
        -------
        list
            List of refined labels at the specified level.
            
        Raises
        ------
        AssertionError
            If refine_level is not valid or inference hasn't been run.
            
        Notes
        -----
        For 'broad' level, this returns the top-level annotations.
        For 'medium' and 'fine' levels, specialized refinement is 
        applied.
        """

        assert refine_level in ['broad','medium','fine'], (
            "refine_level should be 'broad', 'medium', or 'fine'."
        )

        assert self._inference_outputs_unprocessed is not None, (
            "Labels can be refined only after inference model has been run."
        )

        print(
            "Interpreting label predictions for consistent granularity "
            f"at {refine_level} level.\n")

        if refine_level in ['medium', 'fine']:

            labels_pred = self._inference_outputs_unprocessed[
                'hierarchical_label_preds'
            ]
            labels_prob = self._inference_outputs_unprocessed[
                'probability_of_preds'
            ]
            softmax_probs = self._inference_outputs_unprocessed[
                'softmax_vals_all'
            ]

            refine_class = PostprocessingAzimuthLabels(
                labels_pred,
                labels_prob,
                self.max_depth,
                self.num_cells,
                softmax_probs,
                self.inference_encoders,
                refine_level,
                self._model_version
            )

            results = refine_class.refine_labels()
        
        else:
            results = self.processed_outputs['level_zero_labels']

        (
            self._azimuth_refined_labels[f'azimuth_{refine_level}']
         ) = results

        return  results

    def update_cells_meta(self):
        """
        Update cells_meta DataFrame with inference results.
        
        This method adds or updates columns in the cell metadata DataFrame
        with inference results, including predictions and refined labels.
        
        Returns
        -------
        pandas.DataFrame
            Updated cell metadata DataFrame.
            
        Raises
        ------
        TypeError
            If cells_meta is not a pandas DataFrame.
        RuntimeError
            If num_cells attribute is not set.
        ValueError
            If the number of values doesn't match the number of cells.
            
        Notes
        -----
        If both broad level annotations and level_zero_labels exist,
        the latter is dropped to avoid duplication.
        """

        if not isinstance(self.cells_meta, pd.DataFrame):
            raise TypeError(
                "Query cell meta is not available as pandas dataframe"
                )
            
        if not hasattr(self, 'num_cells'):
            raise RuntimeError("num_cells not found")

        if self.processed_outputs and len(self.processed_outputs) > 0:
            for col_idx, (meta_col, values) in enumerate(
                self.processed_outputs.items()
            ):
                if len(values) != self.num_cells:
                    raise ValueError(
                        f"Column {meta_col} has {len(values)} values but "
                        f"expected {self.num_cells}"
                    )
                self.cells_meta = insert_col(
                    self.cells_meta, 
                    col_idx,
                    meta_col,
                    values
                )

        if (
            len(self._azimuth_refined_labels)
         ) > 0:
            start_idx = len(self.processed_outputs or [])
            for col_idx, (refine_col, values) in enumerate(
                self._azimuth_refined_labels.items(), start=start_idx
            ):
                if len(values) != self.num_cells:
                    raise ValueError(
                        f"Column {refine_col} has {len(values)} values but "
                        f"expected {self.num_cells}"
                    )
                self.cells_meta = insert_col(
                    self.cells_meta,
                    col_idx,
                    refine_col,
                    values
                )

            if (
                (
                    "azimuth_broad" in self.cells_meta.keys()
                ) and (
                    "level_zero_labels" in self.cells_meta.keys()
                    )
                ):
                self.cells_meta.drop('level_zero_labels', axis=1, inplace=True)


        return self.cells_meta


    def pack_adata(self, save_path = None):
        """
        Create an AnnData object with all results and optionally save to
         disk.
        
        This method packages all results (expression data, metadata) 
        into a unified AnnData object 
        for further analysis or visualization.
        
        Parameters
        ----------
        save_path : str, optional
            Path to save the AnnData object as an H5AD file.
            If None, the object is created but not saved.
            
        Returns
        -------
        anndata.AnnData
            AnnData object containing all query data and results.
            
        Notes
        -----
        If the specified save_path already exists, a timestamp is 
        appended to the filename to prevent overwriting.
        """

        adata_obj = create_anndata(
            self.X_query,
            coerce_metadata_types(self.cells_meta),
            coerce_metadata_types(self.features_meta),
        )

        if save_path:
            if os.path.exists(save_path):
                
                base_path, ext = os.path.splitext(save_path)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                save_path = f"{base_path}_{timestamp}{ext}"
                print(
                    f"File {save_path} already exists. Adding timestamp "
                    "suffix to prevent overwrite.",
                )
                print(f"Saving to: {save_path}")
            adata_obj.write(save_path)

        self.query = adata_obj

        return adata_obj


################################################################################
########### functions for python and R script ##################################
################################################################################
################################################################################





########### annotate_core, core of python/R scripts ############################



def annotate_core(
    X_query,
    query_features,
    cells_meta,
    annotation_pipeline,
    eval_batch_size,
    normalization_override,
    norm_check_batch_size,
    output_mode,
    refine_labels,
    model_version=model_version_default   
    ):
    """
    Core function for cell type annotation using the Azimuth neural 
    network, designed primarily for script-based usage.
    
    While AzimuthNN and AzimuthNN_base classes provide interactive 
    functionality for exploratory analysis, this function offers a 
    one-step method for automated annotation via Python or R scripts. It
      performs the complete annotation workflow in a single function 
      call: data preprocessing, model inference, label generation, 
    optional label refinement.
    
    Parameters
    ----------
    X_query : scipy.sparse.csr_matrix
        Expression matrix with cells as rows and genes as columns.
    query_features : list of str
        List of feature names (gene identifiers) corresponding to 
        columns in X_query.
    cells_meta : pandas.DataFrame
        Metadata for cells, with rows corresponding to cells in X_query.
    annotation_pipeline : str, default='supervised'
        Type of annotation pipeline to use for cell type prediction.
    eval_batch_size : int, default=8192
        Batch size to use during model inference.
    normalization_override : bool, default=False
        If True, skips normalization check and forces processing to 
        continue.
    norm_check_batch_size : int, default=1000
        Number of cells to sample for normalization check.
    output_mode : str, default='minimal'
        Controls the verbosity of output in the cell meta dataframe.
        Options are 'minimal' or 'detailed'.
    refine_labels : bool, default=True
        Whether to perform label refinement at broad, medium, and fine 
        levels.
        
    Returns
    -------
    dict
        A dictionary containing:
        - 'azimuth_object': The instantiated AzimuthNN_base object
        - 'cells_meta': Updated cell metadata with annotations
        
    Raises
    ------
    TypeError
        If normalization_override,
        or refine_labels are not boolean values, or if 
        norm_check_batch_size is not an integer.
    ValueError
        If output_mode is not 'minimal' or 'detailed'.
        
    Notes
    -----
    This function is designed to be the core engine for script-based
    automated annotation workflows. Unlike the interactive AzimuthNN and
    AzimuthNN_base classes which allow step-by-step exploration and 
    visualization, this function executes the entire annotation pipeline
      in one call.
    
    It's particularly useful for:
    - Batch processing of multiple datasets
    - Integration into automated analysis pipelines
    - Creating wrappers for other languages (like R)
    
    Examples
    --------
    >>> from scipy.sparse import csr_matrix
    >>> import pandas as pd
    >>> import numpy as np
    >>> 
    >>> # Example data (normally this would be your scRNA-seq data)
    >>> X = csr_matrix(np.random.rand(100, 1000))
    >>> features = [f"gene_{i}" for i in range(1000)]
    >>> meta = pd.DataFrame(index=range(100))
    >>> 
    >>> # Run annotation
    >>> results = annotate_core(X, features, meta)
    >>> 
    >>> # Access results
    >>> annotated_meta = results['cells_meta']
    """

    if not isinstance(normalization_override, bool):
            raise TypeError("normalization override must be a bool")

    if not isinstance(norm_check_batch_size, int):
        raise TypeError("norm_check_batch_size must be an integer")

    if output_mode not in ['minimal','detailed']:
        raise ValueError(
            "mode for output processing should be either "
            "'minimal' or 'detailed'"
        )
    
    azimuth = AzimuthNN_base(
        annotation_pipeline = annotation_pipeline,
        model_version = model_version,
        eval_batch_size = eval_batch_size
    )

    azimuth.query_stripped(
        X_query,
        query_features,
        cells_meta
    )

    print("Reference model and parameters:")
    print(f"    Model name: {azimuth.model_meta['inference_model_name']}")
    print(f"    Evaluation batch size: {eval_batch_size}")
    print(f"    Refine labels in postprocessing: {refine_labels}")



    azimuth.process_query(
            normalization_override = normalization_override,
            norm_check_batch_size = norm_check_batch_size
        )

    _ = azimuth.run_inference_model()
    _ = azimuth.calibrate_predictions()
    print("running calibrated predictions...")
    _ = azimuth.process_outputs(mode=output_mode)

    if refine_labels:
        _ = azimuth.refine_labels(refine_level='broad')
        _ = azimuth.refine_labels(refine_level='medium')
        _ = azimuth.refine_labels(refine_level='fine')

    _ = azimuth.update_cells_meta()

    core_outputs = {
        'azimuth_object' : azimuth,
        'cells_meta' : azimuth.cells_meta
    }

    return core_outputs





############################ arg parsing ###############################

def arg_parse_in():
    """
    Parse command line arguments for the Azimuth cell annotation tool.
    
    Sets up argument parser with all parameters required for the annotation
    pipeline, including input file handling, model configuration, and 
    visualization options.
    
    Returns
    -------
    argparse.Namespace
        Parsed command line arguments
    """

    print("Parsing arguments... \n")
    print("\n")


    parser = argparse.ArgumentParser()
    parser.add_argument(
                        "filepath", 
                        help=(
                            "enter abs file path to the query."
                                " Query should be a 10x Genomics .h5"
                                " file or an h5ad file."
                        ), 
                        type=str
                        )        
    
    
    parser.add_argument(
                        "-fn",
                        "--feature_names_col",
                        default=None,
                        help=(
                            "enter the column name where the "
                                "feature names are stored in query.var"
                                " where query is the anndata object read "
                                "from the h5ad."
                        ),
                        type=str
                        )

    parser.add_argument(
                        "-ap",
                        "--annotation_pipeline", 
                        default='supervised',
                        help=(
                            "enter annotation pipeline"
                        ), 
                        type=str
                        )
    parser.add_argument(
                        "-mv",
                        "--model_version", 
                        default=model_version_default,
                        help=(
                            "enter model version to use"
                        ), 
                        type=str
                        )
    
    parser.add_argument(
                        "-ebs",
                        "--eval_batch_size", 
                        default=8192,
                        help=(
                            "enter the evaluation batch size suitable to "
                            "your hardware, defaults to 8192"
                        ), 
                        type=int
                        )
    
    parser.add_argument(
                        "-norm",
                        "--normalization_override", 
                        action = "store_true",
                        help="Override normalisation."
                        )

    parser.add_argument(
                        "-ncbs",
                        "--norm_check_batch_size", 
                        default=100,
                        help=(
                            "enter the number of cells over which "
                            "normalization will be verified, defaults "
                            "to 1000"
                        ), 
                        type=int
                        )

    parser.add_argument(
                        "-om",
                        "--output_mode", 
                        default='minimal',
                        help=(
                            "enter output mode, must be either 'minimal'"
                            " or 'detailed'."
                        ), 
                        type=str
                        )

    parser.add_argument(
                        "-rf",
                        "--refine_labels",
                        action = "store_false",
                        help="Skip label refinement."
                        )
        
    parser.set_defaults(
        normalization_override=False,
        refine_labels=True,
    )
    
    
    args = parser.parse_args()

    return args




def arg_parse_out(args):
    """
    Convert parsed arguments to a dictionary for the annotation pipeline.
    
    Takes the parsed command line arguments and transforms them into a
    structured dictionary that can be passed to the annotation functions.
    
    Parameters
    ----------
    args : argparse.Namespace
        Parsed command line arguments from arg_parse_in()
    
    Returns
    -------
    dict
        Dictionary of arguments ready for use in annotation functions
    """
    print("Reading arguments... \n")
    print("\n")



    query_filepath = args.filepath
    feature_names_col = args.feature_names_col
    annotation_pipeline = args.annotation_pipeline
    model_version = args.model_version
    eval_batch_size = args.eval_batch_size
    normalization_override = args.normalization_override
    norm_check_batch_size = args.norm_check_batch_size
    output_mode = args.output_mode
    refine_labels = args.refine_labels
    
    arguments={
        'query_filepath' : query_filepath,
        'feature_names_col' : feature_names_col,
        'annotation_pipeline' : annotation_pipeline,
        'model_version': model_version,
        'eval_batch_size' : eval_batch_size,
        'normalization_override' : normalization_override,
        'norm_check_batch_size' : norm_check_batch_size,
        'output_mode' : output_mode,
        'refine_labels' : refine_labels,
    }

    return arguments


############## annotate, executable python function ####################


def annotate():
    """
    Main entry point for command-line execution of the Azimuth cell 
    annotation pipeline.
    
    Parses command line arguments, loads the specified h5ad file, runs 
    the annotation pipeline via annotate_core(), and saves the results 
    as a new h5ad file in the same directory as the input file with 
    '_ANN' appended to the filename.
    
    This function is intended to be called when the module is executed 
    directly as a script and provides a complete workflow from argument 
    parsing to saving results.
    
    No parameters or return values as this function is designed to be
    the executable entry point for command-line usage.
    """
    
    args = arg_parse_in()
    arguments = arg_parse_out(args)

    for key, value in arguments.items():
        globals()[key] = value

    query_obj = ReadQueryObj(query_filepath)
    X_query = query_obj.X_query()
    query_features = query_obj.query_features(
        feature_names_col=feature_names_col
        )
    features_meta = query_obj.features_meta()
    cells_meta = query_obj.cells_meta()

    core_outputs = annotate_core(
        X_query,
        query_features,
        cells_meta,
        annotation_pipeline,
        eval_batch_size,
        normalization_override,
        norm_check_batch_size,
        output_mode,
        refine_labels,
        model_version = model_version,
        )

    azimuth_object = core_outputs['azimuth_object']
    azimuth_object.features_meta = features_meta

    dir_path = os.path.dirname(query_filepath)
    filename = os.path.basename(query_filepath)
    filename, _ = os.path.splitext(filename)
    out_path = os.path.join(dir_path, f'{filename}_ANN.h5ad')

    azimuth_object.pack_adata(save_path=out_path)


    #################################################################### 

if __name__=="__main__":
    annotate()
