""" 
Module with inference tools using Azimuth Neural Network trained on 
annotated panhuman scRNA-seq data.
"""

import argparse
import os
from pathlib import Path
import numpy as np
import onnxruntime as ort
import pickle
import anndata
import pandas as pd
from scipy.sparse import csr_matrix, coo_matrix, hstack
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder
import umap
import warnings
from datetime import datetime

import sys
import importlib
from importlib.resources import files

import warnings
import gc
#warnings.filterwarnings("ignore")  make this optional in script






#######################################################################
################## functions ##########################################
#######################################################################
#######################################################################



def is_valid_anndata_obj(obj):
    """
    Check if an object is a valid AnnData object with required 
    attributes.
    
    Parameters
    ----------
    obj : The object to check.
    
    Returns
    -------
    bool : True if the object is a valid AnnData object with X, obs, 
            and var attributes.
    """
    return (
        isinstance(obj, anndata.AnnData) and
        hasattr(obj, "X") and obj.X is not None and
        hasattr(obj, "obs") and isinstance(obj.obs, pd.DataFrame) and
        hasattr(obj, "var") and isinstance(obj.var, pd.DataFrame)
    )


def onnx_providers():
    """
    Execution providers for ONNX Runtime sessions.

    Prefers CUDA when the installed onnxruntime build provides it, and
    always falls back to the CPU provider.
    """
    available = ort.get_available_providers()
    return [
        provider
        for provider in ("CUDAExecutionProvider", "CPUExecutionProvider")
        if provider in available
    ]


def check_normalization(
        matrix, 
        normalization_override, 
        norm_check_batch_size
        ):
    '''
    Check if a matrix is normalized based on examining a subset of 
    values.
    
    This function determines if a matrix has been normalized by checking
     if any values are non-integer, which would indicate normalization 
     has occurred.
    
    Parameters
    ----------
    matrix : array-like
        The matrix to check for normalization.
    normalization_override : bool
        If True, bypass the normalization check and return True.
    norm_check_batch_size : int
        Maximum number of rows to check for efficiency.
    
    Returns
    -------
    bool
        True if the matrix is normalized (contains non-integer values)
        or if normalization_override is True, False otherwise.
    '''
    if matrix.shape[0] > norm_check_batch_size:
        mat = matrix[:norm_check_batch_size,:]
    else:
        mat = matrix

    mat = mat.toarray()
    mat_floor = np.floor(mat)

    integer_counts_detect = (not np.any((mat_floor-mat) != 0.))
    print(
        "Integer counts detected by panhumanpy.ANNotate : "
        f"{integer_counts_detect}"
        )

    if normalization_override:
        return True
    else:
        return not integer_counts_detect

def normalize(
        matrix, 
        normalization_override, 
        norm_check_batch_size
        ):
    """
    Normalizes a gene expression count matrix using log1p transformation.

    This function first checks whether the provided matrix is already
    normalized by inspecting a batch of cells (specified by
    norm_check_batch_size). If the matrix is not normalized and 
    normalization_override is False, the function scales each cell to 
    10,000 total counts and applies a log1p transformation to the data.
    The input matrix is assumed to be a sparse matrix (e.g., CSR format)
    that supports the operations .sum(), .multiply(), and .tocsr().

    A caveat of the current formulation of this function is that it
    merely checks if a certain batch of cells (as specified) has 
    integer counts data or not, and if not it assumes that the data is 
    log1p normalized, which need not be the case.

    Parameters
    ----------
    matrix : scipy.sparse matrix
        Gene expression count matrix with shape (num_cells, num_genes).
    normalization_override : bool
        If True, assumes that the matrix is already normalized and 
        bypasses the scaling and log1p transformation.
    norm_check_batch_size : int, optional
        The number of cells used to determine whether the matrix is 
        normalized.

    Returns
    -------
    scipy.sparse.csr_matrix
        The normalized gene expression matrix.
    bool
        Whether the provided matrix was normalized initially.
    """

    check_norm = check_normalization(
        matrix, 
        normalization_override, 
        norm_check_batch_size
        )

    if not check_norm:
        total_counts = matrix.sum(axis=1)
        total_counts = np.array(total_counts).reshape(-1, 1)

        if 0 in total_counts.flatten():
            warnings.warn(
                "Cells with 0 counts across the entire feature "
                "panel found."
                )
        total_counts[total_counts == 0] = 1
        
        scaled_matrix = matrix.multiply(10000 / total_counts)
        scaled_matrix.data = np.log1p(scaled_matrix.data)
        matrix = scaled_matrix.tocsr()

    print(
        f"Log-normalization performed by panhumanpy.ANNotate: {not check_norm}"
        )
    if not check_norm:
        print("To override log-normalization, set normalization_override=False")

        
    return matrix, check_norm


def reorder_subset_data_matrix(
        data_matrix,
        query_features,
        feature_panel_template,
        common_features=None
        ):
    """
    Reorders, subsets, and extends a sparse data matrix to match a 
    template feature order.
    
    This function takes a data matrix with features defined by 
    query_features and transforms it to match the feature order 
    specified in feature_panel_template. If features in 
    feature_panel_template are missing from query_features, the
    function adds zero columns for these features. Extra query features 
    not present in the feature_panel_template are dropped. 
    
    Parameters
    ----------
    data_matrix : scipy.sparse.csr_matrix
        The input data matrix to be reordered.
    query_features : list
        List of feature names corresponding to the columns in 
        data_matrix.
    feature_panel_template : list
        List of feature names defining the target order for output.
    common_features : set, optional
        Set of features present in both query_features and 
        feature_panel_template. If None, will be computed as the 
        intersection of both lists.
    
    Returns
    -------
    scipy.sparse.csr_matrix
        A reordered, subsetted, and possibly extended data matrix with 
        the same number of rows (cells) as the input, but with columns 
        matching the order and features of feature_panel_template.
    
    Notes
    -----
    - The function assumes that data_matrix is a scipy sparse matrix in 
        CSR format.
    - Zero columns are added for features that are in 
        feature_panel_template but not in query_features.
    - Columns are reordered to match the exact order in 
        feature_panel_template.
    - As of v0.3.0, the function drops unneeded columns first to 
        reduce the matrix to only common features before any 
        further operations. This avoids creating a large 
        intermediate matrix of shape (n_cells, n_query_features), 
        reducing peak memory from O(n_cells × n_query_features) to 
        O(n_cells × n_template_features).
    """

    if not common_features:
        common_features = set(
            query_features
            ).intersection(set(feature_panel_template))

    extra_features = set(feature_panel_template) - common_features

    # O(1) lookup for query feature indices
    feature_to_idx = {
        name: idx for idx, name in enumerate(query_features)
    }

    # step 1: drop columns not in the template by selecting
    # only common features from the original matrix.
    # this reduces the matrix from (n_cells × n_query_features)
    # to (n_cells × n_common_features).
    common_indices = [
        feature_to_idx[name] for name in common_features
    ]
    common_names = [
        query_features[idx] for idx in common_indices
    ]
    data_matrix_subset = data_matrix[:, common_indices]

    # release reference to the original full-width matrix
    del data_matrix

    # step 2: add zero columns for features in the template
    # that are missing from the query. the matrix is now small 
    # so this is cheap.
    if len(extra_features) > 0:
        zero_columns = csr_matrix(
            (data_matrix_subset.shape[0], len(extra_features)),
            dtype=data_matrix_subset.dtype,
        )
        data_matrix_subset = hstack(
            [data_matrix_subset, zero_columns], format='csr'
        )
        common_names.extend(extra_features)

    # step 3: reorder columns to match the template order.
    # the matrix is now (n_cells × n_template_features) so
    # this operation is on the small output-sized matrix.
    subset_feature_to_idx = {
        name: idx for idx, name in enumerate(common_names)
    }
    reordered_indices = [
        subset_feature_to_idx[name] 
        for name in feature_panel_template
    ]
    reordered_data_matrix = data_matrix_subset[:, reordered_indices]

    del data_matrix_subset

    return reordered_data_matrix



def if_full_consistent_hierarchy(cell_label, max_depth):
    '''
    Returns a boolean indicating whether the hierarchical 
    predictions returned by the model for a given cell form an 
    internally consistent hierarchy or not.
    '''
    if max_depth==1:
        return True
        
    for i in range(max_depth-1):
        res = (
            cell_label[i].split("|") == (
                cell_label[i+1].split("|")[:-1]
            )
        )

        # Note that the hierarchical ontology of cell labels does not 
        # have closed faces, but as soon as we tree the empty label ''
        # as a node, as we do the empty '' between two pipes '||' in this
        # function, we are introducing a node that can be shared by
        # multiple parents including itself.

        if res==False:
            break
    
    return res



def comb_label(array_label, depth, max_depth):
    """
    Combine hierarchical label components from a list of hierarchically
    split label strings.

    This function takes a list of label strings, passed through the 
    argument 'array_label', each expected to contain hierarchical 
    components separated by the '|' character in a cumulative manner, 
    and produces a single concatenated label. Each list corresponds to a 
    hierarchical label for a cell split into components in a cumulative 
    manner.
     
    The i-th element (0-indexed) of the label is anticipated to have i 
    '|' characters and none of the strings are anticipated to begin with
     '|'. For each hierarchy level (from 0 to depth-1), the function  
    looks for the first non-empty component between two the '|' characters 
     approproite for that level among a subset of the labels in the 
     `array_label` argument. The search for each level starts at index i
     and considers up to (max_depth - i) subsequent elements. Once a 
     non-empty component is found, it is appended to the output string,
     followed by a '|' delimiter. This process is iterated up to the 
     specified depth. 'depth' is also anticipated to be less than or 
     or equal to 'max_depth'. After processing all levels, the trailing 
     delimiter is removed.

    Example 1: an internally consistent tree.
        array_label = ["A", "A|B", "A|B|C", "A|B|C|D","A|B|C|D|", 
                        "A|B|C|D||"]
        depth = 5
        max_depth = 6
        
        Level 0: Search for non-empty at positions [0, 1, 2, 3, 4, 5] 
                (buffer = 6)
                - For j = 0: from array_label[0] ("A"), split yields 
                    ["A"]. Index 0 is "A" → out = "A|"

        Level 1: Search for non-empty at positions [1, 2, 3, 4, 5] 
                (buffer = 5)
                - For j = 0: from array_label[1] ("A|B"), split yields 
                    ["A", "B"]. Index 1 is "B" → out = "A|B|"

        Level 2: Search for non-empty at positions [2, 3, 4, 5] 
                (buffer = 4)
                - For j = 0: from array_label[2] ("A|B|C"), split yields
                 ["A", "B", "C"]. Index 2 is "C" → out = "A|B|C|"

        Level 3: Search for non-empty at positions [3, 4, 5] 
                (buffer = 3)
                - For j = 0: from array_label[3] ("A|B|C|D"), split 
                yields ["A", "B", "C", "D"]. 
                Index 3 is "D" → out = "A|B|C|D|"

        Level 4: Search for non-empty at positions [4, 5] (buffer = 2)
                - For j = 0: from array_label[4] ("A|B|C|D|"), split 
                    yields ["A", "B", "C", "D", ""]. Index 4 is empty.
                - For j = 1: from array_label[5] ("A|B|C|D||"), split 
                    yields ["A", "B", "C", "D", "", ""]. Index 4 is 
                    still empty.
                → No non-empty component found; out remains "A|B|C|D|"

        After processing all levels, the trailing delimiter is removed.

        Result: "A|B|C|D"

    Example 2: an internally inconsistent tree (that can still be output)
                by the model.
        array_label = ["A", "A|B", "A|B|C", "A|B|C1|","A|B|C|D|", 
                        "A|B|C1|||"]
        depth = 6
        max_depth = 6
        
        Level 0: Search for non-empty at positions [0, 1, 2, 3, 4, 5] 
                (buffer = 6)
                - For j = 0: from array_label[0] ("A"), splitting yields
                 ["A"]. Index 0 is "A" (non-empty) → out becomes "A|"

        Level 1: Search for non-empty at positions [1, 2, 3, 4, 5] 
                (buffer = 5)
                - For j = 0: from array_label[1] ("A|B"), splitting 
                    yields ["A", "B"]. Index 1 is "B" (non-empty) → out 
                    becomes "A|B|"

        Level 2: Search for non-empty at positions [2, 3, 4, 5] 
                (buffer = 4)
                - For j = 0: from array_label[2] ("A|B|C"), splitting 
                    yields ["A", "B", "C"].
                    Index 2 is "C" (non-empty) → out becomes "A|B|C|"

        Level 3: Search for non-empty at positions [3, 4, 5] 
                (buffer = 3)
                - For j = 0: from array_label[3] ("A|B|C1|"), splitting 
                    yields ["A", "B", "C1", ""].
                    Index 3 is "" (empty).
                - For j = 1: from array_label[4] ("A|B|C|D|"), splitting
                     yields ["A", "B", "C", "D", ""].
                    Index 3 is "D" (non-empty) → out becomes "A|B|C|D|"

        Level 4: Search for non-empty at positions [4, 5] (buffer = 2)
                - For j = 0: from array_label[4] ("A|B|C|D|"), splitting
                    yields ["A", "B", "C", "D", ""].
                    Index 4 is "" (empty).
                - For j = 1: from array_label[5] ("A|B|C1|||"), 
                    splitting yields ["A", "B", "C1", "", "", ""].
                    Index 4 is "" (empty).
                → No non-empty component found; out remains "A|B|C|D|"

        Level 5: Search for non-empty at position [5] (buffer = 1)
                - For j = 0: from array_label[5] ("A|B|C1|||"), 
                    splitting yields ["A", "B", "C1", "", "", ""].
                    Index 5 is "" (empty).
                 → No non-empty component found.

        After processing all levels, the trailing delimiter is removed.

        Result: "A|B|C|D"

    Example 3: a more complicated internally inconsistent tree that can
        still be a model output.

        array_label = ["A", "A|B", "A|B||", "A|B|C1|", "A|B|C1|D1|", 
                        "A|B|C1|||"]
        depth = 6
        max_depth = 6

        Level 0 : Search at positions [0, 1, 2, 3, 4, 5] (buffer = 6)
                - j = 0: array_label[0] is "A"
                    → "A".split('|') gives ["A"]
                    → Element at index 0 is "A" (non-empty)
                    → out becomes "A|"

        Level 1 : Search at positions [1, 2, 3, 4, 5] (buffer = 5)
                - j = 0: array_label[1] is "A|B"
                    → "A|B".split('|') gives ["A", "B"]
                    → Element at index 1 is "B" (non-empty)
                    → out becomes "A|B|"

        Level 2 : Search at positions [2, 3, 4, 5] (buffer = 4)
                - j = 0: array_label[2] is "A|B||"
                    → "A|B||".split('|') gives ["A", "B", "", ""]
                    → Element at index 2 is "" (empty)
                - j = 1: array_label[3] is "A|B|C1|"
                    → "A|B|C1|".split('|') gives ["A", "B", "C1", ""]
                    → Element at index 2 is "C1" (non-empty)
                    → out becomes "A|B|C1|"

        Level 3 : Search at positions [3, 4, 5] (buffer = 3)
                - j = 0: array_label[3] is "A|B|C1|"
                    → "A|B|C1|".split('|') gives ["A", "B", "C1", ""]
                    → Element at index 3 is "" (empty)
                - j = 1: array_label[4] is "A|B|C1|D1|"
                    → "A|B|C1|D1|".split('|') gives ["A", "B", "C1", 
                                                            "D1", ""]
                    → Element at index 3 is "D1" (non-empty)
                    → out becomes "A|B|C1|D1|"

        Level 4 : Search at positions [4, 5] (buffer = 2)
                - j = 0: array_label[4] is "A|B|C1|D1|"
                    → "A|B|C1|D1|".split('|') gives ["A", "B", "C1", 
                                                            "D1", ""]
                    → Element at index 4 is "" (empty)
                - j = 1: array_label[5] is "A|B|C1|||"
                    → "A|B|C1|||".split('|') gives ["A", "B", "C1", "", 
                                                                "", ""]
                    → Element at index 4 is "" (empty)
                    → No non-empty component found; out remains 
                                                    "A|B|C1|D1|"

        Level 5 : Search at position [5] (buffer = 1)
                - j = 0: array_label[5] is "A|B|C1|||"
                    → "A|B|C1|||".split('|') gives ["A", "B", "C1", "", 
                                                                "", ""]
                    → Element at index 5 is "" (empty)
                    → No non-empty component found.

        After processing all levels, the trailing '|' is removed.

        Final Result: "A|B|C1|D1"

    Parameters
    ----------
    array_label : list of str
        List of hierarchical label strings. Each string should contain
        components separated by '|'.
    depth : int
        Number of hierarchical levels to combine.
    max_depth : int
        Maximum number of label elements to consider when building the
        combined label.
    
    Returns
    -------
    str
        A concatenated label string built from the appropriate components
        with '|' delimiters between hierarchy levels.
    
    Notes
    -----
    - Some internally consistent hierarchies cases may be merged 
      to give a sensible output, which hides the inconsistency.
      See Example 2 above.
    - This function assumes that each element in array_label 
      contains at least 'depth' number of '|' delimiters.
    - If no non-empty component is found for a level, that level
      will be blank in the output label.
    """
    out = ''
    for i in range(depth): 
        buffer=max_depth-i
        for j in range(buffer):
            add = array_label[i+j].split('|')[i]
            if add != '':
                out+= add
                out +='|'
                break
    out = out[:-1]

    return out



def abs_labels(hierarchical_labels_array, max_depth):
    """
    Compute absolute hierarchical labels for each cell up to each level.

    This function processes an array of hierarchical labels (one per 
    cell) and computes an "absolute" label for each hierarchy level from
      1 up to max_depth. For each level, the function combines label 
      components using the comb_label function. If the combined label 
      for a cell does not contain enough components (i.e. the number of 
      '|' delimiters is less than the expected level), the label is 
      replaced with "NA".

    Parameters
    ----------
    hierarchical_labels_array : list
        A list of hierarchical labels, where each element represents the 
        label of a cell. Each cell label should be in a format that is 
        compatible with the comb_label function (e.g., a list or string 
        with components separated by '|').
    max_depth : int
        The maximum number of hierarchical levels available in the labels.
    
    Returns
    -------
    list
        A list of length max_depth. The i-th element is a list of 
        absolute labels (strings) for each cell at hierarchical 
        level i+1 (1-indexed).
    
    Notes
    -----
    - The function relies on the comb_label function to combine label
      components for each hierarchical level.
    - Labels that don't have enough hierarchical depth are marked as "NA".
    - The returned nested list is organized by level first, then by cell.
    """

    abs_labels_upto_level=[[] for i in range(max_depth)]
    for i in range(max_depth):
        for cell_label in hierarchical_labels_array:
            combined_label = comb_label(cell_label, i+1, max_depth)
            if len(combined_label.split('|'))<i+1:
                combined_label = 'NA'
            abs_labels_upto_level[i].append(combined_label)
    
    return abs_labels_upto_level




def split_labels_w_final_level(hierarchical_labels_array, max_depth):
    """
    Split hierarchical labels and extract final level annotations.
    
    This function processes an array of hierarchical labels for cells, 
    where each cell's label is expressed as a series of hierarchical 
    components separated by the '|' character. It performs the following 
    steps:
    1. Uses the `abs_labels` function to generate absolute labels for 
       each hierarchical level (from 1 to max_depth) for each cell.
    2. Constructs a 2D array of these labels (cells x levels) and 
       determines the deepest level (final level) for each cell by 
       counting non-'NA' entries.
    3. Appends the computed final level (1-indexed) as a new row to the 
       list of absolute labels.
    4. For each hierarchical level, extracts only the final component 
       (i.e., the substring after the last '|' delimiter).
    5. Extracts the final level label for each cell using the computed 
       final level indices and appends this as an additional element.
    
    Parameters
    ----------
    hierarchical_labels_array : list
        A list (or iterable) where each element corresponds to a cell's 
        hierarchical label. Each cell's label is itself a list (or 
        similar iterable) of label strings for each level.
    max_depth : int
        The maximum number of hierarchical levels present in the 
        predicted labels.
    
    Returns
    -------
    tuple
        A tuple containing:
        - abs_labels_list : list
            A list where:
            * The first max_depth number of elements are lists of the 
              final label components for each level (i.e., the part 
              after the last '|' delimiter in the abs label up to the 
              corresponding level).
            * The (max_depth+1)-th element is a list of the computed 
              final levels (1-indexed) for each cell.
            * The (max_depth+2)-th element is a list of the final level 
              labels for each cell.
        - final_levels_arr : numpy.ndarray
            A 1D numpy array of shape (num_cells,) containing the 
            zero-indexed final level for each cell, computed as the 
            number of non-'NA' levels minus one.
    
    Notes
    -----
    - The function relies on the `abs_labels` function to generate 
      absolute labels for each hierarchical level.
    - Final level determination is based on counting non-'NA' entries 
      in the absolute labels.
    - The returned abs_labels_list contains processed label components, 
      not the original absolute labels.
    """
    abs_labels_list = abs_labels(hierarchical_labels_array, max_depth)
    abs_labels_array = np.array(abs_labels_list).T

    na_mask = abs_labels_array!='NA'
    final_levels_arr = np.sum(na_mask, axis=1) -1 
    final_levels_list = list(final_levels_arr + 1)

    abs_labels_list.append(final_levels_list)

    for i in range(max_depth):
        abs_labels_list[i] = [
            label.split('|')[-1] for label in abs_labels_list[i]
            ]

    final_level_labels = np.array(abs_labels_list).T[
        np.arange(len(final_levels_list)), 
        final_levels_arr
        ]
    final_level_labels = list(final_level_labels)

    abs_labels_list.append(final_level_labels)

    return abs_labels_list, final_levels_arr


def categorize_refinement_type(value):
    """
    Categorize refinement type based on the input value.
    
    Parameters
    ----------
    value : any
        The value to be categorized.
    
    Returns
    -------
    str
        The categorization result:
        - "Further": if value is a list
        - "No-match": if value is the string "False"
        - "Match": if value is any other string
        - "Unknown": for any other type
    """
    if isinstance(value, list):
        return "Further"
    elif value == "False":
        return "No-match"
    elif isinstance(value, str):
        return "Match"
    return "Unknown"


def create_anndata(
    X, 
    cell_meta_df, 
    feature_df, 
    feature_names=None, 
    cell_ids=None,
    embeddings=None
    ):
    """
    Create an AnnData object from expression matrix and metadata.
    
    Parameters
    ----------
    X : numpy.ndarray or scipy.sparse.csr_matrix
        Expression matrix of shape (n_cells, n_features)
    cell_meta_df : pandas.DataFrame
        DataFrame containing cell metadata, with rows corresponding to 
        cells
    feature_df : pandas.DataFrame
        DataFrame containing feature metadata, with rows corresponding 
        to features
    feature_names : list or None, optional
        Feature names to use as var_names. If None, uses 
        feature_df.index
    cell_ids : list or None, optional
        Cell IDs to use as obs_names. If None, uses cell_meta_df.index
    embeddings : dict or None, optional
        Dictionary of embeddings to store in obsm. Keys are embedding 
        names (e.g., 'X_umap', 'X_pca'), and values are numpy arrays of 
        shape (n_cells, n_embedding_dims)
    
    Returns
    -------
    anndata.AnnData
        AnnData object containing the expression matrix and metadata
    
    Raises
    ------
    ValueError
        If dimensions don't match between inputs
    """
    
    n_cells, n_features = X.shape
    
    if cell_meta_df.shape[0] != n_cells:
        raise ValueError(
            f"cell_meta_df has {cell_meta_df.shape[0]} rows but X "
            f"has {n_cells} rows (cells)"
            )
    
    if feature_df.shape[0] != n_features:
        raise ValueError(
            f"feature_df has {feature_df.shape[0]} rows but X has "
            f"{n_features} columns (features)"
            )
    
    if cell_ids is not None:
        cell_meta_df.index = cell_ids
    
    if feature_names is not None:
        feature_df.index = feature_names
    
    adata = anndata.AnnData(
        X=X,
        obs=cell_meta_df,
        var=feature_df
    )
    
    if embeddings is not None:
        if not isinstance(embeddings, dict):
            raise ValueError(
                "embeddings must be a dictionary mapping names to arrays"
                )
        
        for embedding_name, embedding_matrix in embeddings.items():
            if embedding_matrix.shape[0] != n_cells:
                raise ValueError(
                    f"Embedding '{embedding_name}' has "
                    f"{embedding_matrix.shape[0]} rows but should have "
                    f"{n_cells} rows (cells)."
                )
            adata.obsm[embedding_name] = embedding_matrix
    
    assert adata.n_obs == n_cells, (
        "Created AnnData object has incorrect number of observations"
    )
    assert adata.n_vars == n_features, (
        "Created AnnData object has incorrect number of variables"
    )
    
    return adata




def insert_col(df, loc, col_name, col_vals):
    '''
    Inserts a column in a pandas dataframe, if the column name 
    exists already, it is overwritten.
    '''

    if col_name in df.columns:
        df.drop(col_name, axis=1, inplace=True)
    df.insert(loc, col_name, col_vals)

    return df
        
    


def compute_entropy(softmax):
    """
    Compute entropy from softmax outputs.
    
    Args:
        softmax_outputs: A softmax array
        
    Returns:
        entropy_values: Array of entropy values
    """
    entropy_values = []
    
    # Clip probabilities to avoid log(0)
    probs_clipped = np.clip(softmax, 1e-8, 1.0)
    
    # Compute entropy: H = -sum(p * log(p))
    entropy_vals = -np.sum(probs_clipped * np.log(probs_clipped), axis=1)
    
    return entropy_vals


def softmax_to_logits(softmax_probs, temperature=1.0):
    """
    Convert softmax probabilities back to logits
    
    Args:
        softmax_probs: numpy array of softmax probabilities
        temperature: temperature parameter (default=1.0)
    
    Returns:
        logits: numpy array of logits
    """
    # Clip probabilities to avoid log(0)
    probs_clipped = np.clip(softmax_probs, 1e-8, 1.0)
    
    # Convert to logits using inverse softmax (log probabilities)
    logits = np.log(probs_clipped) * temperature
    
    # Normalize by subtracting the mean (softmax is invariant to constant shifts)
    # This helps with numerical stability and follows standard practice
    logits = logits - np.mean(logits, axis=1, keepdims=True)
    
    return logits



def coerce_metadata_types(df):
    """Coerce DataFrame columns to h5ad-compatible types."""
    df_coerced = df.copy()

    for col in df_coerced.columns:
        col_data = df_coerced[col]

        if pd.api.types.is_numeric_dtype(col_data) or pd.api.types.is_bool_dtype(col_data):
            continue  

        col_str = col_data.astype(str)
        df_coerced[col] = col_str.replace(
            ['nan', 'None', '<NA>', 'NaN', 'NaT'], 'NA'
        )

    return df_coerced



########################################################################
################### class objects ######################################
########################################################################
########################################################################



class MemoryContext():
    """
    A context manager for memory-intensive operations.

    This context manager provides a simple interface to encapsulate 
    operations that are memory-intensive. Upon exiting the context, it 
    triggers garbage collection to help free up memory.

    Attributes
    ----------
    description : str
        A description of the memory-intensive operation.
    """
    def __init__(self, description="Memory-intensive operation"):
        """
        Initialize a MemoryContext instance.

        Parameters
        ----------
        description : str, optional
            A description of the memory-intensive operation.
            Default is "Memory-intensive operation".
        """
        self.description = description
    
    def __enter__(self):
        """
        Enter the memory context.

        Returns
        -------
        MemoryContext
            The current MemoryContext instance.
        """
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """
        Exit the memory context and perform garbage collection.

        Parameters
        ----------
        exc_type : type
            The exception type, if an exception occurred, otherwise None.
        exc_val : Exception
            The exception instance, if an exception occurred, otherwise 
            None.
        exc_tb : traceback
            The traceback object, if an exception occurred, otherwise 
            None.

        Returns
        -------
        None
        """
        gc.collect() 
        return None



class Inference():
    """
    Run a supervised inference workflow using a confidence-calibrated 
    model.

    Public Interface
    ----------------
    Methods
      run_inference()
          Execute the complete inference workflow on the input matrix and 
          decode predictions to human-readable labels. Wrapped around
          the method run_on_X()
      run_on_X()
          Run inference on the entire input matrix in evaluation batches.

    Private 
    --------------------------
    Attributes
      _X : numpy.ndarray or scipy.sparse matrix
          The input expression matrix of shape (n_samples, n_features).
      _model : onnxruntime.InferenceSession
          The trained neural network model used for making predictions.
      _label_encoders : list
          List of label encoder objects (one per hierarchical level) 
          used for decoding model predictions.
      _eval_batch_size : int
          Batch size used during inference.
      _eval_steps : int
          Number of complete evaluation batches (minus one), computed as 
          X.shape[0] // eval_batch_size.
      _max_depth : int
          Maximum number of hierarchical levels to process.

    Private Methods
      run_on_minibatch(minibatch)
          Run model inference on a single minibatch.
      process_minibatch(
                        minibatch, 
                        softmax_mb_levels_cache, 
                        class_preds_mb_cache, 
                        max_probs_mb_cache
                    )
          Process a minibatch to cache softmax outputs, class 
          predictions, and maximum probabilities for each hierarchical 
          level.
    """
    def __init__(
            self, 
            X, 
            model, 
            label_encoders, 
            eval_batch_size, 
            max_depth,
            model_version
            ):
        """
        Initialize the Inference object with input data, model, and 
        evaluation parameters.

        Parameters
        ----------
        X : numpy.ndarray or scipy.sparse matrix
            The input expression matrix of shape (n_samples, n_features).
            Can be sparse for memory efficiency.
        model : onnxruntime.InferenceSession
            The trained neural network model to be used for inference.
            Should output a list of tensors, one per hierarchical level.
        label_encoders : list
            A list of label encoder objects, one per hierarchical level,
            used for decoding numerical predictions to string labels.
            The length of this list should match max_depth.
        eval_batch_size : int
            The batch size to use during evaluation. Controls memory usage
            during inference.
        max_depth : int
            The maximum number of hierarchical levels to process in the
            classification taxonomy.
        model_version : str
            Model version to use for inference.
        """
        self._X = X
        self._model = model
        self._label_encoders = label_encoders
        self._eval_batch_size = eval_batch_size
        self._eval_steps = X.shape[0]//self._eval_batch_size
        self._max_depth = max_depth
        self._model_version = model_version

    def run_on_minibatch(self, minibatch):
        """
        [Developer-Facing] Run model inference on a single minibatch.

        Parameters
        ----------
        minibatch : numpy.ndarray or a tensor
            A dense array representing a subset of the input matrix.

        Returns
        -------
        list of numpy.ndarray/tensor
            The model's predictions (softmax probabilities) for 
            the minibatch.
        """

        y_mb = self._model.run(None, {"input_layer": minibatch.astype(np.float32)})

        return y_mb
    
    def process_minibatch(
            self, 
            minibatch, 
            softmax_mb_levels_cache,
            class_preds_mb_cache,
            max_probs_mb_cache
            ):
        """
        Process a minibatch by running inference and 
        caching predictions.

        This method runs inference on the provided minibatch and, for 
        each hierarchical level, caches the softmax outputs, computes 
        the predicted class indices, and determines the maximum 
        probability values.

        Parameters
        ----------
        minibatch : numpy.ndarray or tensor
            A dense array corresponding to a batch of input data.
        softmax_mb_levels_cache : list of lists
            Cache for storing softmax outputs for each hierarchical level.
        class_preds_mb_cache : list
            Cache for storing predicted class indices for each minibatch.
        max_probs_mb_cache : list
            Cache for storing maximum probability values for each 
            minibatch.

        Returns
        -------
        tuple
            Updated caches:
              - softmax_mb_levels_cache (list of lists)
              - class_preds_mb_cache (list)
              - max_probs_mb_cache (list)

        Notes
        -----
        This method uses TensorFlow operations (tf) for processing 
        predictions.
        """
        class_levels_cache = []
        prob_levels_cache = []

        # This function must now return a list of NumPy arrays
        y_mb = self.run_on_minibatch(minibatch)

        for i in range(self._max_depth):
            # No change here, just appending the NumPy array to a list
            softmax_mb_levels_cache[i].append(y_mb[i])

            # Find the index of the highest probability prediction
            # TF: tf.argmax(y_mb[i], axis=-1) -> NP: np.argmax(...)
            class_indices = np.argmax(y_mb[i], axis=-1)

            # Add a new dimension to make it a column vector for concatenation
            # TF: tf.expand_dims(tf.cast(..., tf.int32), axis=1) -> NP: np.expand_dims(...)
            class_outs = np.expand_dims(class_indices.astype(np.int32), axis=1)
            class_levels_cache.append(class_outs)

            # Find the highest probability value itself
            # TF: tf.reduce_max(..., keepdims=True) -> NP: np.max(...)
            max_probs = np.max(y_mb[i], axis=-1, keepdims=True)
            prob_levels_cache.append(max_probs)

        # Concatenate the results from all levels into single arrays
        # TF: tf.concat(...) -> NP: np.concatenate(...)
        class_preds_mb = np.concatenate(class_levels_cache, axis=1)
        max_probs_mb = np.concatenate(prob_levels_cache, axis=1)

        # Append the results for the entire minibatch to the main caches
        class_preds_mb_cache.append(class_preds_mb)
        max_probs_mb_cache.append(max_probs_mb)

        return (
            softmax_mb_levels_cache,
            class_preds_mb_cache,
            max_probs_mb_cache
        )
    
    def run_on_X(self):
        """
        Run inference on the entire input matrix in evaluation batches.

        The input matrix is divided into batches based on 
        _eval_batch_size. For each batch, the model is run to obtain 
        predictions which are then aggregated. Consistency checks 
        are performed to ensure that the number of predictions matches 
        the input dimensions.

        Returns
        -------
        tuple
            A tuple containing:
              - class_preds : numpy.ndarray
                  Array of predicted class indices with shape 
                  (n_samples, _max_depth).
              - max_probs : numpy.ndarray
                  Array of maximum probability values at each level 
                  with shape (n_samples, _max_depth).
              - softmax_vals_all : list of numpy.ndarray
                  List of softmax outputs for each hierarchical level.

        Raises
        ------
        ValueError
            If the input matrix is empty.
        RuntimeError
            If no predictions were generated.
        AssertionError
            If the dimensions of the predictions do not match the input.
        """
        if self._X.shape[0] == 0:
            raise ValueError("Input matrix is empty")
        
        softmax_mb_levels_cache = [[] for _ in range(self._max_depth)]
        class_preds_mb_cache = []
        max_probs_mb_cache = []

        print(
            f"Splitting query data into {self._eval_steps+1} "
            "evaluation batches.\n"
            )

        print(f"Running model: {self._model_version}")

        for i in range(self._eval_steps):
            start_idx = i*self._eval_batch_size
            end_idx = (i+1)*self._eval_batch_size
            if start_idx >= self._X.shape[0]:
                break
            
            minibatch = self._X[start_idx:end_idx].toarray()
            if minibatch.size == 0:
                continue
            
            (
                softmax_mb_levels_cache,
                class_preds_mb_cache,
                max_probs_mb_cache
            ) = self.process_minibatch(
                minibatch,
                softmax_mb_levels_cache,
                class_preds_mb_cache,
                max_probs_mb_cache
            )
            del minibatch

        final_start = self._eval_steps*self._eval_batch_size
        if final_start < self._X.shape[0]:
            final_batch = self._X[final_start:].toarray()
            if final_batch.size > 0:
                (
                    softmax_mb_levels_cache,
                    class_preds_mb_cache,
                    max_probs_mb_cache
                ) = self.process_minibatch(
                    final_batch,
                    softmax_mb_levels_cache,
                    class_preds_mb_cache,
                    max_probs_mb_cache
                )
                del final_batch

        if not class_preds_mb_cache:
            raise RuntimeError("No predictions were generated")

        softmax_vals_all = [
            np.concatenate(level, axis=0) for level in softmax_mb_levels_cache
        ]
        class_preds = np.concatenate(class_preds_mb_cache, axis=0)
        max_probs = np.concatenate(max_probs_mb_cache, axis=0)

        assert self._max_depth==class_preds.shape[1], (
            "The array of all predictions should have dimensions consistent "
            "with max_depth."
        )
        assert self._X.shape[0] == class_preds.shape[0], (
            "The number of predictions != the number of cells in X_query"
        )
        for level in softmax_vals_all:
            assert level.shape[0]==self._X.shape[0], (
                "Number of cells in softmax_outputs != numbers of cells in query "
            )

        return (
            np.array(class_preds),
            np.array(max_probs),
            softmax_vals_all
        )
    
    def run_inference(self):
        """
        Run the complete inference workflow and decode predictions to 
        string labels.

        This public method executes the full inference process on the 
        input matrix (in batches), gathers predictions from the model, 
        and decodes the class predictions using the provided 
        label encoders. The final output is a dictionary containing
        both the raw numerical predictions and human-readable labels.

        Returns
        -------
        dict
            Dictionary with keys:
              'hierarchical_label_preds' : numpy.ndarray
                  Array of decoded string labels with shape 
                  (n_samples, _max_depth).
              'class_preds' : numpy.ndarray
                  Array of predicted class indices with shape 
                  (n_samples, _max_depth).
              'probability_of_preds' : numpy.ndarray
                  Array of maximum probability values with shape 
                  (n_samples, _max_depth).
              'softmax_vals_all' : list of numpy.ndarray
                  List of softmax outputs for each hierarchical level.
                  
        Notes
        -----
        This method uses a MemoryContext context manager to handle memory
        efficient processing, which should be imported from an appropriate
        utility module.
        """
        string_labels_out = []

        with MemoryContext():
            class_preds, max_probs, softmax_vals_all = self.run_on_X()
        for i in range(self._max_depth):
            string_labels_out.append(
            self._label_encoders[i].inverse_transform(class_preds[:,i])
            )

        return (
            {
            'hierarchical_label_preds':np.array(string_labels_out).T, 
            'class_preds':class_preds, 
            'probability_of_preds':max_probs, 
            'softmax_vals_all':softmax_vals_all
            }
        )
    
class CalibrationSingleClassifier():
    """
    Calibrate softmax outputs. Can accommodate different calibration 
    methods.
    
    This class provides functionality to apply calibration techniques to 
    softmax probability outputs from neural network classifiers. It supports 
    dynamic method selection for different calibration approaches.
    Currently, it hosts a entropy-informed temperature scaling method for 
    calibration.
    
    The calibration process operates on batches of softmax outputs to 
    manage memory usage efficiently, making it suitable for large datasets.
    
    Parameters
    ----------
    softmax : numpy.ndarray or scipy.sparse matrix
        Softmax probability outputs from a neural network model, with 
        shape (n_samples, n_classes).
    eval_batch_size : int
        Batch size for processing softmax outputs. Controls memory usage 
        during calibration.
        
    Attributes
    ----------
    _softmax : numpy.ndarray or scipy.sparse matrix
        Original softmax probability outputs.
    _calibrated_softmax : numpy.ndarray
        Calibrated softmax outputs after applying calibration method.
        Initially set to original softmax values.
    _eval_batch_size : int
        Batch size used for processing.
    _eval_steps : int
        Number of complete evaluation batches, computed as 
        softmax.shape[0] // eval_batch_size.
        
    Examples
    --------
    >>> import numpy as np
    >>> import onnxruntime as ort
    >>> 
    >>> # Get softmax outputs from an ONNX model
    >>> main_model = ort.InferenceSession('classifier_model.onnx')
    >>> input_name = main_model.get_inputs()[0].name
    >>> softmax_outputs = main_model.run(None, {input_name: X_data})[0]
    >>> # Shape: (n_samples, n_classes)
    >>> 
    >>> # Load a trained temperature scaling model
    >>> calibrator = ort.InferenceSession('temperature_scaling_model.onnx')
    >>> 
    >>> # Initialize calibration object
    >>> calibration = CalibrationSingleClassifier(
    ...     softmax=softmax_outputs,
    ...     eval_batch_size=256
    ... )
    >>> 
    >>> # Apply entropy-informed temperature scaling
    >>> calibrated_probs = calibration.calibrate(
    ...     'temperature_scaling_entropy_informed',
    ...     calibrator
    ... )
    
    Notes
    -----
    The class uses a dynamic method calling approach via the `calibrate()` 
    method, allowing for flexible selection of calibration techniques. 
    New calibration methods can be added by implementing them as class 
    methods and calling them through `calibrate()`.
    
    The entropy-informed temperature scaling method computes entropy from 
    the softmax outputs and uses it along with converted logits as input 
    to the calibration model.
    """
    def __init__(
        self,
        softmax,
        eval_batch_size
    ):
        """
        Initialize the CalibrationSingleClassifier.
        
        Parameters
        ----------
        softmax : numpy.ndarray or scipy.sparse matrix
            Softmax probability outputs with shape (n_samples, n_classes).
        eval_batch_size : int
            Batch size for processing softmax outputs.
        """
        self._softmax = softmax
        self._calibrated_softmax = softmax
        self._eval_batch_size = eval_batch_size
        self._eval_steps = softmax.shape[0]//self._eval_batch_size

    def calibrate(self, name, *args, **kwargs):
        """
        Dynamically call a calibration method by name with error 
        handling to verify that said method has been implemented.
        
        Parameters
        ----------
        name : str
            Name of the calibration method to execute.
        *args : tuple
            Positional arguments to pass to the calibration method.
        **kwargs : dict
            Keyword arguments to pass to the calibration method.
            
        Returns
        -------
        numpy.ndarray
            Calibrated softmax probabilities returned by the specified 
            calibration method.
            
        Raises
        ------
        AttributeError
            If the specified calibration method is not found in the class.
        TypeError
            If the specified attribute exists but is not callable.
        """
        if not hasattr(self, name):
            raise AttributeError(
                f"Calibration method '{name}' not found."
                )
        
        attr = getattr(self, name)
        if not callable(attr):
            raise TypeError(f"'{name}' is not callable")
        
        return attr(*args, **kwargs)

    def temperature_scaling_entropy_informed_minibatch(
        self, 
        softmax_minibatch,
        calibrator
        ):
        """
        Apply entropy-informed temperature scaling to a single minibatch.
        
        This method processes a single batch of softmax outputs by:
        1. Computing entropy from the softmax probabilities
        2. Converting softmax probabilities back to logits
        3. Applying the calibration model using both logits and entropy
        
        Parameters
        ----------
        softmax_minibatch : numpy.ndarray
            A batch of softmax probability outputs with shape 
            (batch_size, n_classes).
        calibrator : callable
            Calibration model or function that takes (logits, entropy) 
            as input and returns calibrated probabilities.
            
        Returns
        -------
        numpy.ndarray
            Calibrated softmax probabilities for the minibatch with 
            the same shape as input.
            
        Notes
        -----
        This method expects the calibrator to accept a tuple of 
        (logits, entropy) as input. The entropy is computed using 
        the Shannon entropy formula: H = -sum(p * log(p)).
        """
        ent = compute_entropy(softmax_minibatch)
        ent = np.array(ent, dtype=np.float32).reshape(-1, 1)

        logits = softmax_to_logits(softmax_minibatch)
        # out_minibatch = calibrator((logits, ent))
        input_name_logits = calibrator.get_inputs()[0].name
        input_name_entropy = calibrator.get_inputs()[1].name
        output_name = calibrator.get_outputs()[0].name
        out_minibatch = calibrator.run(
            [output_name], 
            {input_name_logits: logits, input_name_entropy: ent}
        )[0]

        return out_minibatch

    def temperature_scaling_entropy_informed(
        self,
        calibrator
        ):
        """
        Apply entropy-informed temperature scaling to all softmax outputs.
        
        This method processes the complete set of softmax outputs in 
        batches, applying entropy-informed temperature scaling to each 
        batch and concatenating the results. It handles the final 
        incomplete batch automatically.
        
        The calibration process:
        1. Divides softmax outputs into batches based on eval_batch_size
        2. For each batch, computes entropy and converts to logits
        3. Applies the calibration model to get temperature-scaled outputs
        4. Concatenates all calibrated batches into final result
        
        Parameters
        ----------
        calibrator : callable
            Calibration model or function that takes (logits, entropy) 
            as input and returns calibrated probabilities.
            
        Returns
        -------
        numpy.ndarray
            Calibrated softmax probabilities for all samples with shape 
            (n_samples, n_classes). Also updates the internal 
            _calibrated_softmax attribute.
            
        Notes
        -----
        This method modifies the internal state by updating 
        _calibrated_softmax with the calibrated results. It handles 
        both sparse matrices and numpy arrays by checking for the 
        .toarray() method.
        
        The method prints progress information including the number of 
        batches being processed.
        """
        print(
            f"Splitting softmax outputs into {self._eval_steps+1} "
            "batches.\n"
            )

        calibrated_softmax_cache = []

        for i in range(self._eval_steps):
            start_idx = i*self._eval_batch_size
            end_idx = (i+1)*self._eval_batch_size
            if start_idx >= self._softmax.shape[0]:
                break

            # Handle both sparse matrices and numpy arrays
            minibatch_source = self._softmax[start_idx:end_idx]
            if hasattr(minibatch_source, 'toarray'):
                minibatch = minibatch_source.toarray()
            else:
                minibatch = minibatch_source
                
            if minibatch.size == 0:
                continue

            calibrated_softmax_cache.append(
                self.temperature_scaling_entropy_informed_minibatch(
                    minibatch,
                    calibrator
                )
            )

        final_start = self._eval_steps * self._eval_batch_size
        if final_start < self._softmax.shape[0]:
            final_batch_source = self._softmax[final_start:]
            if hasattr(final_batch_source, 'toarray'):
                final_batch = final_batch_source.toarray()
            else:
                final_batch = final_batch_source
                
            if final_batch.size > 0:
                calibrated_softmax_cache.append(
                    self.temperature_scaling_entropy_informed_minibatch(
                        final_batch,
                        calibrator
                    )
                )

        self._calibrated_softmax = np.concatenate(
            calibrated_softmax_cache, 
            axis=0
        )

        return self._calibrated_softmax
    
class InferenceTools():
    """
    Load and manage the necessary components required for model inference.
    
    This class handles loading of model artifacts from predefined locations,
    including the trained model, label encoders, feature panel, and model
    metadata. It supports different annotation pipelines and performs
    validation of loaded components.
    
    Public Interface
    ----------------
    Methods
      load_inference_model()
          Load the trained ONNX model for inference.
      load_model_meta()
          Load and validate model metadata containing configuration 
          parameters.
      load_inference_encoders()
          Load label encoders used for decoding model predictions.
      load_inference_feature_panel()
          Load the feature panel for subsetting query data (supervised 
          pipeline only).
          
    Private Attributes
    -----------------
      _inference_model_filename : str
          Filename of the ONNX model file to load.
      _model_meta : dict
          Dictionary containing model metadata and configuration 
          parameters.
      _inference_encoders_file_basename : str
          Filename of the pickled label encoders.
      _inference_feature_panel_filename : str
          Filename of the text file containing feature names.
      _annotation_pipeline : str
          Type of annotation pipeline to use (e.g., 'supervised').
      _model_version: str
          Model version to use for inference (e.g., 'v0'). 
    """

    def __init__(
            self, 
            annotation_pipeline,
            model_version,
            inference_model_filename='inference_model.onnx',
            inference_encoders_file_basename='inference_encoders_level',
            inference_feature_panel_filename='inference_feature_panel.txt'
            ):
        """
        Initialize the InferenceTools with file paths and configuration.
        
        Parameters
        ----------
        annotation_pipeline : str
            Type of annotation pipeline to use (e.g., 'supervised', 
            'self-supervised', currently the only pipeline implemented
            is 'supervised'). Determines which components are required 
            for inference.
        inference_model_filename : str, optional
            Filename of the ONNX model file to load, by default 
            'inference_model.onnx'.
        model_meta : dict
            Dictionary containing model metadata and configuration 
            parameters. Must include specific keys depending on the 
            annotation pipeline.
        inference_encoders_file_basename : str, optional
            Filename of the pickled label encoders, by default 
            'inference_encoders.pkl'.
        inference_feature_panel_filename : str, optional
            Filename of the text file containing feature names,
            by default 'inference_feature_panel.txt'.
        model_version: str
            Model version to be used. Model version naming convention:
            f"v{i}" for panhumanpy i.x.y .
        """
        
        self._inference_model_filename = inference_model_filename
        self._inference_encoders_file_basename = inference_encoders_file_basename
        self._inference_feature_panel_filename = (
            inference_feature_panel_filename
        )

        self._annotation_pipeline = annotation_pipeline
        self._model_version = model_version

        self._version_module = importlib.import_module(
            f"panhumanpy._tools.{model_version}"
        )
        self._model_meta = self._version_module.model_meta
        self._version_path = files(self._version_module)


    def load_inference_model(self):
        """
        Load the trained ONNX model for inference.
        
        Loads the model from a predefined directory structure using the
        filename specified during initialization. The model is expected
        to be in the ONNX format.
        
        Returns
        -------
        onnxruntime.InferenceSession
            The loaded ONNX model session used for inference.
            
        Notes
        -----
        The model must be saved in the 'inference_model' directory 
        accessible via the 'files' import system. Model name must 
        correspond to the name provided to the object at initialization.
        """

        model_dir_path = self._version_path/"inference_model"
        model_path = model_dir_path / self._inference_model_filename

        session = ort.InferenceSession(
            str(model_path), providers=onnx_providers()
        )

        return session
    
    def load_model_meta(self):
        """
        Load and validate model metadata containing configuration 
        parameters.
        
        Validates that the model metadata dictionary contains all 
        required keys based on the annotation pipeline type. Checks that
         values have the expected types and enforces constraints on the 
         metadata structure.

        The model metadata dictionary is defined in the __init__ file 
        for the package directory and is imported from there onto this 
        module.
        
        Returns
        -------
        dict
            Dictionary containing validated model metadata and 
            configuration parameters.
            
        Raises
        ------
        AssertionError
            If any required key is missing or if values have incorrect 
            types.
        """

        meta_dict = self._model_meta      

        for meta_key in meta_dict.keys():
            assert isinstance(meta_key, str), (
                "keys in the model metadata dict must be provided as strings."
            )

        assert 'inference_model_name' in meta_dict.keys(),(
            "model metadata dict must have a "
            "key 'inference_model_name'"
        )

        assert 'max_depth' in meta_dict.keys(), (
            "model metadata dict must have a key 'max_depth'."
        )

        assert isinstance(meta_dict['max_depth'], int),(
            "max_depth must be an integer."
        )

        assert 'inference_model_embedding_layer' in meta_dict.keys(), (
            "model metadata dict must have a key "
            "'inference_model_embedding_layer'"
        )

        assert isinstance(meta_dict['inference_model_embedding_layer'], str),(
            "inference_model_embedding_layer name must be a string."
        )

        if self._annotation_pipeline == 'supervised':

            assert 'feature_panel_size' in meta_dict.keys(), (
                "model metadata dict must have a key 'feature_panel_size'."
            )

            assert isinstance(meta_dict['feature_panel_size'], int),(
                "feature_panel_size must be an integer."
            )
        # enforce existence of certain key:vals here

        return meta_dict

    def load_inference_encoders(self):
        """
        Load label encoders used for decoding model predictions.
        
        Loads pickled label encoder objects from a predefined directory
        structure using the filename specified during initialization.
        These encoders are used to convert numeric predictions back to
        string labels.
        
        Returns
        -------
        list
            List of label encoders, typically one per hierarchical level
            in the classification taxonomy.
            
        Notes
        -----
        The encoders must be saved as a pickle file in the 
        'inference_encoders' directory accessible via the 'files' import
         system, and the name of the pickled file must correspond to the
         name provided to this object at initialization.
        """
        encoders_dir_path = self._version_path / "inference_encoders"
        list_of_encoder_files = sorted([y for y in encoders_dir_path.iterdir() if not y.is_dir() 
                and y.name.startswith(self._inference_encoders_file_basename) and y.name.endswith(".txt")], 
                key=lambda x: x.name)

        encoders = []
        for encoder_file in list_of_encoder_files:
            list_of_classes = np.loadtxt(encoder_file, dtype=str, delimiter=",")
            label_encoder = LabelEncoder().fit(list_of_classes)
            encoders.append(label_encoder)

        return encoders
    
    def load_inference_feature_panel(self):
        """
        Load the feature panel for subsetting query data.
        
        For supervised annotation pipelines, loads a list of feature names
        (typically gene names) from a text file. These features are used 
        to subset the input data before inference. Validates that the 
        feature list matches expected size from metadata and contains no
         duplicates.
        
        Returns
        -------
        list or None
            List of feature names (strings) if using a supervised pipeline,
            or None for other pipeline types.
            
        Raises
        ------
        AssertionError
            If duplicates are found in the feature list or if the number 
            of features doesn't match the value in model metadata.
            
        Notes
        -----
        The feature panel must be saved as a text file in the 
        'inference_feature_panel' directory accessible via the 'files' 
        import system, with the filename matching the name passed to this
        object at initialization. 
        
        For non-supervised pipelines, this method returns None.
        """
        if self._annotation_pipeline == 'supervised':
            feat_dir_path = self._version_path / "inference_feature_panel"
            feat_path = feat_dir_path / self._inference_feature_panel_filename

            with open(feat_path, "r") as f:
                feat_list = f.read().splitlines()

            feat_list = [
                gene.decode("utf-8") if isinstance(gene, bytes) else gene 
                for gene in feat_list
                ]
            feat_list = sorted(feat_list)
            
            assert len(feat_list) == len(set(feat_list)), (
                "There are possible duplicates in the inference feature panel."
            )
            
            if 'feature_panel_size' in self.load_model_meta().keys():
                assert len(feat_list) == (
                    self.load_model_meta()['feature_panel_size']
                ), (
                    "Number of features in inference feature panel provided \n"
                    " does not match with the number provided in inference \n"
                    "model metadata."
                )
                
            return feat_list
        else:
            return None
    def load_calibrators(self):
        """
        Load the trained Onnx models for calibration.
        
        Loads the models from a predefined directory structure using the
        version and the calibration filenames pre-defined for that version. 
        The models are expected to be in .onnx format. If available, custom
        objects required for model loading are imported from the version's
        calibration.custom_objects module.
        
        Returns
        -------
        list of onnx.Model
            List of loaded onnx models with length = max_depth, if 
            calibrators are available.
            
        Notes
        -----
        The models must be saved in the 'calibration' directory in the
        version directory (for e.g. "v0"). This should be accessible via 
        the 'files' import system. Model names must correspond to the names 
        provided in model_meta for the specific version.
        
        If a custom_objects module exists at 
        {version_module}.calibration.custom_objects, it will be used to load
        any custom calibration objects required by the models. If this module
        is not found, models will be loaded without custom objects.
        """
        calibration_dir_path = self._version_path/"calibration"
        calibrator_names = self._model_meta['calibrator_filenames']
        
        if len(calibrator_names) > 0:
            calibration_paths = [
                calibration_dir_path / name for name in calibrator_names
            ]
            calibrators = [
                    ort.InferenceSession(
                        str(path), providers=onnx_providers()
                    )
                    for path in calibration_paths
                ]
        else:
            calibrators = None

        return calibrators


class AutoloadInferenceTools(InferenceTools):
    """
    Enhanced version of InferenceTools that automatically loads all 
    components on initialization.
    
    This subclass extends InferenceTools by automatically calling all 
    loading methods during initialization and storing their results as 
    instance attributes. This provides a more convenient interface where
     components can be accessed directly as attributes rather than 
     calling loading methods each time they are needed.
    
    For example, instead of calling `tools.load_inference_model()` each 
    time, the model can be accessed directly via `tools.inference_model`.
    
    Attributes
    ----------
    inference_model : onnxruntime.InferenceSession
        The loaded model for inference (from load_inference_model).
    model_meta : dict
        Dictionary of model metadata (from load_model_meta).
    inference_encoders : list
        List of label encoders (from load_inference_encoders).
    inference_feature_panel : list or None
        List of features for subsetting data, or None for non-supervised
        pipelines (from load_inference_feature_panel).
        
    Notes
    -----
    All methods that start with 'load_' will be automatically called 
    during initialization, and their return values will be stored as 
    attributes. The attribute names are derived by removing the 'load_' 
    prefix from the method name.
    """
    
    def __init__(self, annotation_pipeline, model_version, *args, **kwargs):
        super().__init__(annotation_pipeline, model_version, *args, **kwargs)
        
        methods = [method for method in dir(self) 
                  if callable(getattr(self, method)) and 
                  (method.startswith('load_'))]
        
        for method_name in methods:
            attr_name = method_name[5:]
            # everything other than 'load_'
            method = getattr(self, method_name)
            result = method()
            setattr(self, attr_name, result)
    

  

class QueryObj():
    """
    Wrapper for AnnData objects to provide standardized access to query 
    data.
    
    This class encapsulates an AnnData object and provides methods for
    accessing its components in a consistent way for use in inference
    pipelines. It performs validation to ensure the data structure meets
    the requirements for inference and offers methods to extract the
    expression matrix, feature names, and metadata.
    
    Attributes
    ----------
    query : anndata.AnnData
        The AnnData object containing query data with expression matrix,
        cell metadata, and feature metadata.
        
    Methods
    -------
    X_query(format='csr_matrix')
        Extract the expression matrix in the specified format.
    query_features(feature_names_col=None)
        Get the list of feature names from the query data.
    features_meta()
        Get the feature metadata as a pandas DataFrame.
    cells_meta()
        Get the cell metadata as a pandas DataFrame.
    """
    def __init__(self, query):
        """
        Initialize a QueryObj with an AnnData object.
        
        Parameters
        ----------
        query : anndata.AnnData
            AnnData object containing the query data, including an
            expression matrix in the `.X` slot, cell metadata in `.obs`,
            and feature metadata in `.var`.
            
        Raises
        ------
        ValueError
            If the provided object is not a valid AnnData object with
            the required components.
        """
        if not is_valid_anndata_obj(query):
            raise ValueError(
                "Object should be a valid anndata.AnnData object w. \n"
                "a data slot X, cell meta and gene meta in obs and var resp."
            )
        
        self.query = query

    def X_query(self, format='csr_matrix'):
        """
        Extract the expression matrix in the specified format.
        
        The inference process typically requires the expression data in
        a specific sparse matrix format for memory efficiency and
        performance.
        
        Parameters
        ----------
        format : str, default='csr_matrix'
            The desired format for the expression matrix. Currently,
            only 'csr_matrix' is supported.
            
        Returns
        -------
        scipy.sparse.csr_matrix
            The expression matrix in CSR format.
            
        Raises
        ------
        ValueError
            If the requested format is not 'csr_matrix', since other
            formats are not currently supported.
        """

        X_query = self.query.X
        if format=='csr_matrix':
            if not isinstance(X_query, csr_matrix):
                X_query = csr_matrix(X_query)
        else:
            raise ValueError(
                "Inference process is supported on the csr_matrix only. \n"
                "We may incorporate more flexibility in the future.")
        
        return X_query
    
    def query_features(self, feature_names_col=None):
        """
        Get the list of feature names from the query data.
        
        Extracts feature names (e.g., gene identifiers) from the query
        data, either from the index of the feature metadata DataFrame or
        from a specified column.
        
        Parameters
        ----------
        feature_names_col : str, optional
            Column name in var DataFrame to use for feature names.
            If None, uses the var_names index.
            
        Returns
        -------
        list
            List of feature names as strings.
        """
        if feature_names_col:
            features = self.query.var[feature_names_col].tolist()
        else:
            features = self.query.var_names.tolist()

        return features

    def features_meta(self):
        """
        Get the feature metadata as a pandas DataFrame.
        
        Provides access to the feature (gene) metadata stored in the
        AnnData object, containing annotations or properties of each
        feature in the expression matrix.
        
        Returns
        -------
        pandas.DataFrame
            DataFrame containing metadata for each feature.
            
        Raises
        ------
        AssertionError
            If the feature metadata is not a pandas DataFrame.
        """

        features_meta_df = self.query.var
        assert isinstance(features_meta_df, pd.DataFrame), (
            "Query features meta should be a pandas DataFrame."
            )
        
        return features_meta_df
    

    def cells_meta(self):
        """
        Get the cell metadata as a pandas DataFrame.
        
        Provides access to the cell (observation) metadata stored in the
        AnnData object, containing annotations or properties of each
        cell in the expression matrix.
        
        Returns
        -------
        pandas.DataFrame
            DataFrame containing metadata for each cell.
            
        Raises
        ------
        AssertionError
            If the cell metadata is not a pandas DataFrame.
        """

        cells_meta_df = self.query.obs
        assert isinstance(cells_meta_df, pd.DataFrame), (
            "Query cells meta should be a pandas DataFrame."
            )
        
        return cells_meta_df
        

class ReadQueryObj(QueryObj):
    """
    Reads and initializes a QueryObj directly from a file on disk.
    
    This class extends QueryObj to provide functionality for loading 
    query data from disk. It validates the file type, reads the data, 
    and initializes the parent QueryObj with the loaded data. Two 
    formats are supported: 10x Genomics feature-barcode matrices 
    (.h5, e.g. filtered_feature_bc_matrix.h5), read with 
    scanpy.read_10x_h5, and AnnData files (.h5ad), read with the 
    anndata library. This simplifies the process of creating query 
    objects for inference pipelines by handling the file loading step.
    
    Parameters
    ----------
    query_path : str
        Path to a 10x Genomics .h5 file or an AnnData .h5ad file 
        containing the query data.
        
    Attributes
    ----------
    query_path : str
        The path to the file that was loaded.
    query : anndata.AnnData
        The loaded AnnData object containing query data with expression 
        matrix, cell metadata, and feature metadata.
        
    Raises
    ------
    ValueError
        If the provided file is not in .h5 or .h5ad format.
        
    Examples
    --------
    >>> query_obj = ReadQueryObj("path/to/filtered_feature_bc_matrix.h5")
    >>> X = query_obj.X_query()
    >>> features = query_obj.query_features()
    """

    def __init__(self, query_path):
        query_path = os.fspath(query_path)
        query_filetype = query_path.split('.')[-1].lower()
        if query_filetype not in ('h5', 'h5ad'):
            raise ValueError(
                "Query filetype should be h5 (10x Genomics) or h5ad."
            )

        self.query_path = query_path
        if query_filetype == 'h5':
            import scanpy as sc
            query = sc.read_10x_h5(self.query_path)
            query.var_names_make_unique()
        else:
            query = anndata.read_h5ad(self.query_path)

        super().__init__(query)

        

class InferenceInputData():
    """
    Processes a counts data matrix into the standardized format required
     for the inference model.
    
    This class handles normalization and feature alignment of single-cell 
    expression data, preparing it for downstream inference tasks. It 
    validates input data types, performs normalization, and can align 
    query features with a reference feature panel template.
    
    Parameters
    ----------
    X_query : scipy.sparse.csr_matrix
        Expression matrix in CSR format with cells as rows and features 
        (genes) as columns.
    query_features : list of str
        List of feature names corresponding to the columns in X_query.
    feature_panel_template : list of str or None
        Optional reference feature list used for standardizing the 
        feature space. If provided, the query data will be reordered and
         subset to match this template.
    normalization_override : bool, default=False
        If True, bypasses normalization entirely regardless of whether 
        the values are integers or not. When False, normalization will 
        be applied based on the data characteristics.
    norm_check_batch_size : int, default=1000
        Batch size used for checking normalization status by checking
        whether the values in this batch are integers or not.
        
    Attributes
    ----------
    X_query : scipy.sparse.csr_matrix
        Normalized expression matrix.
    query_features : list of str
        List of feature names from the query data.
    feature_panel_template : list of str or None
        Reference feature list for standardization.
    num_cells : int
        Number of cells in the query data.
    template_size : int
        Number of features in the reference template (if provided).
    common_features : set
        Set of features common to both query and template.
    overlap_percent : float
        Percentage of template features present in the query data.
        
    Raises
    ------
    AssertionError
        If inputs don't match expected types or if there are duplicates 
        in the feature panel template.
    UserWarning
        If feature overlap between query and template is below 20%.
    """
    def __init__(
            self, 
            X_query, 
            query_features, 
            feature_panel_template,
            normalization_override = False,
            norm_check_batch_size = 1000
            ):
        
        assert isinstance(X_query, csr_matrix), (
            "X_query should be in the scipy.sparse.csr_matrix format."
        )
        self.X_query, _ = normalize(
            X_query,
            normalization_override=normalization_override,
            norm_check_batch_size=norm_check_batch_size
            )

        self.num_cells = X_query.shape[0]

        assert isinstance(query_features, list), (
            "query_features must be a list."
        ) 
        assert all(isinstance(item, str) for item in query_features), (
            "Each element of the list of query_features must be a string."
        )
        self.query_features = query_features

        if feature_panel_template:
            assert isinstance(feature_panel_template, list), (
                "feature panel template must be a list."
            ) 
            assert all(
                isinstance(item, str) for item in feature_panel_template
                ), (
                "Each element of the list of feature panel "
                "template must be a string."
            )
        self.feature_panel_template = feature_panel_template
        if self.feature_panel_template:
            self.template_size = len(set(self.feature_panel_template))
            assert self.template_size == len(self.feature_panel_template), (
                "There are possible duplicates in the feature_panel_template."
            )

            self.common_features = set(
                self.query_features
                ).intersection(set(self.feature_panel_template))
            
            self.overlap_percent = (
                len(self.common_features)*100
            )/self.template_size

            if self.overlap_percent < 20:
                warnings.warn(
                    f"Low feature overlap ({self.overlap_percent:.1f}%) may "
                    "lead to suboptimal results.",
                    UserWarning
                )


    def reorder_subset_on_feature_template(self):
        """
        Reorders and subsets the query data to match the feature panel 
        template.
        
        Aligns the feature dimensions of the query data with the 
        reference feature panel. Features present in the template but 
        missing in the query will be filled with zeros. Features present
         in the query but not in the template will be excluded.
        
        Returns
        -------
        scipy.sparse.csr_matrix
            Expression matrix reordered padded and subset to match the 
            feature panel template. If no template is provided, returns 
            the original expression matrix.
            
        Warns
        -----
        UserWarning
            If no feature panel template was provided.
            
        Notes
        -----
        This method prints a summary of the query data dimensions and 
        feature overlap with the reference panel when successful.
        """
        if self.feature_panel_template:
            reordered_X_query = reorder_subset_data_matrix(
                self.X_query,
                self.query_features,
                self.feature_panel_template,
                common_features=self.common_features
            )   

            assert reordered_X_query.shape[1]==self.template_size, (
                "Feature dimension mismatch after reordering "
                "and subsetting the query."
                )

            
            print("Query object:")
            print(f"    Total number of cells: {self.num_cells}")
            print("    Total number of features: "
                  f"{len(set(self.query_features))}")
            print("    Overlap w. feature reference: "
                  f"{len(self.common_features)} "
                  f"(~{int(self.overlap_percent)}%)\n")
            
            return reordered_X_query
        else:
            warnings.warn(
                "A reference feature panel has not been provided, returning "
                "query data on all query features."
            )
            return self.X_query
        
    def inference_input(self, annotation_pipeline='supervised'):
        """
        Produces the final input matrix for passing to the inference 
        model.
        
        Based on the specified annotation pipeline, this method produces
        the appropriately formatted input data matrix for the inference 
        model. Currently only 'supervised' pipeline is supported, which 
        reorders pads and subsets the query data according to the 
        feature panel template.
        
        Parameters
        ----------
        annotation_pipeline : str, default='supervised'
            The type of annotation pipeline to use. Currently only 
            'supervised' is supported.
            
        Returns
        -------
        scipy.sparse.csr_matrix
            Expression matrix ready for inference.
            
        Raises
        ------
        ValueError
            If an unsupported annotation pipeline is specified.
        """

        if annotation_pipeline=='supervised':
            input_matrix = self.reorder_subset_on_feature_template()
        else:
            raise ValueError("annotation_pipeline not recognized.")

        return input_matrix
    


class OutputLabels():
    """
    Processes and organizes hierarchical labels produced by inference 
    models.
    
    This class handles the post-processing of prediction outputs from 
    hierarchical classification models. It extracts and organizes 
    predictions at different levels of the hierarchy, extracts
    probabilities, and provides methods to access level-specific 
    information.
    
    Parameters
    ----------
    labels_pred : numpy.ndarray
        Predicted hierarchical labels, typically with shape 
        (num_cells, max_depth).
    labels_prob : numpy.ndarray
        Probability scores associated with each prediction.
    max_depth : int
        Maximum depth of the hierarchical classification.
    num_cells : int
        Number of cells/samples in the query data.
        
    Attributes
    ----------
    combined_labels : list
        Combined hierarchical labels for each cell.
    level_zero_labels : numpy.ndarray
        Labels at the top level (level 0) of the hierarchy.
    final_level_labels : numpy.ndarray
        Labels at the final level determined for each cell.
    level_zero_softmax_prob : numpy.ndarray
        Softmax probabilities for the top level predictions.
    final_level_softmax_prob : numpy.ndarray
        Softmax probabilities for the final level predictions.
    full_consistent_hierarchy : list
        Flags indicating whether each cell has a fully consistent 
        hierarchy.
    
    Raises
    ------
    AssertionError
        If the number of predicted labels doesn't match the number of 
        cells.
    """
    def __init__(self, labels_pred, labels_prob, max_depth, num_cells):

        assert labels_pred.shape[0] == num_cells, (
            "Number of labels predicted != number of cells in query."
        )

        self._labels_predicted = labels_pred
        self._labels_prob = labels_prob
        self._max_depth = max_depth
        self._num_cells = num_cells

        combined_labels = []
        for cell_label in self._labels_predicted:
            combined_label = comb_label(
                cell_label, 
                self._max_depth, 
                self._max_depth
                )
            combined_labels.append(combined_label)
        self.combined_labels = combined_labels

        (
            self._level_specific_labels_and_final_level,
            self._final_levels_array
        ) = split_labels_w_final_level(
            self._labels_predicted, 
            self._max_depth
        )

        self.level_zero_labels = self._level_specific_labels_and_final_level[0]
        self.final_level_labels = self._level_specific_labels_and_final_level[
            self._max_depth+1
        ]

        self.level_zero_softmax_prob = self._labels_prob[:,0]
        self.final_level_softmax_prob = self._labels_prob[
            np.arange(self._num_cells), 
            self._final_levels_array
            ]

        full_consistent_hierarchy = []
        for cell_label in self._labels_predicted:
            full_consistent_hierarchy.append(
                if_full_consistent_hierarchy(cell_label, self._max_depth)
                )
        self.full_consistent_hierarchy = full_consistent_hierarchy

       
    def level_specific_softmax_prob(self, level):
        """
        Get softmax probabilities for a specific hierarchical level.
        
        Parameters
        ----------
        level : int
            Level to get probabilities for (1-indexed).
            
        Returns
        -------
        numpy.ndarray
            Softmax probabilities for the specified level.
            
        Raises
        ------
        TypeError
            If level is not an integer.
        ValueError
            If level is out of bounds.
        """
        if not isinstance(level, int):
            raise TypeError("level must be an integer")
        if level < 1 or level > self._max_depth:
            raise ValueError(f"level must be between 1 and {self._max_depth}")
        
        softmax_probs = self._labels_prob[:,level-1]
        return softmax_probs
        

    def level_specific_labels(self, level):
        """
        Get predicted labels for a specific hierarchical level.
        
        Parameters
        ----------
        level : int
            Level to get labels for (0-indexed; 0 is the lowest 
            resolution level, as in level_zero_labels).
            
        Returns
        -------
        numpy.ndarray
            Predicted labels for the specified level.
            
        Raises
        ------
        IndexError
            If level is out of bounds.
        """
        labels = self._level_specific_labels_and_final_level[level]
        return labels

    def all_level_labels(self):
        """
        Get predicted labels for all hierarchical levels.
        
        Returns
        -------
        list of numpy.ndarray
            List containing the predicted labels for each level in the 
            hierarchy, organized by level.
            
        Notes
        -----
        This method provides a convenient way to access all hierarchical
         levels at once, which can be useful for comprehensive analysis 
         or visualization of the hierarchical classification results.
        """
        all_level_labels = [
            self.level_specific_labels(level) 
            for level in range(self._max_depth)
            ]

        return all_level_labels

    
class PostprocessingAzimuthLabels(OutputLabels):
    """
    Specialized class for refining and postprocessing Azimuth labels.
    
    This class extends OutputLabels to provide additional functionality 
    for refining cell type annotations at different levels of granularity
     (broad, medium, fine). It applies post-processing rules to improve 
     annotation quality based on hierarchical consistency, reference 
     annotations, and confidence scores.
    
    Parameters
    ----------
    labels_pred : numpy.ndarray
        Predicted hierarchical labels, typically with shape 
        (num_cells, max_depth).
    labels_prob : numpy.ndarray
        Probability scores associated with each prediction.
    max_depth : int
        Maximum depth of the hierarchical classification.
    num_cells : int
        Number of cells/samples in the query data.
    softmax_probs : list of numpy.ndarray
        Softmax probability arrays for each level of the hierarchy.
    encoders : list
        List of label encoders used during model training/inference.
    refine_level : str
        Level of refinement to apply ('broad', 'medium', or 'fine').
    model_version: str
          Model version to use for inference (e.g., 'v0').
        
    Attributes
    ----------
    softmax_probs : list of numpy.ndarray
        Softmax probability arrays for each level.
    refine_level : str
        Selected level of refinement.
    encoders : list
        Label encoders for each hierarchical level.
    annotations_df : pandas.DataFrame
        Reference annotation mapping data.
    refined_annotations_file_name : str
        Filename of the reference annotation file.
        
    Raises
    ------
    ValueError
        If refine_level is not one of the valid options.
    RuntimeError
        If the postprocessing module cannot be found.
    FileNotFoundError
        If the annotation file is not found.
    ValueError
        If the annotation file is missing required columns.
        
    Notes
    -----
    This class uses several private methods (prefixed with double 
    underscore) for internal processing. Users should primarily interact
     with the public `refine_labels()` method.
    """
    VALID_REFINE_LEVELS = ['broad', 'medium', 'fine']
    
    def __init__(
        self, 
        labels_pred, 
        labels_prob, 
        max_depth, 
        num_cells,
        softmax_probs,
        encoders,
        refine_level,
        model_version
        ):
        
        if refine_level not in self.VALID_REFINE_LEVELS:
            raise ValueError(
                f"refine_level must be one of {self.VALID_REFINE_LEVELS}"
            )
            
        super().__init__(
            labels_pred, 
            labels_prob, 
            max_depth, 
            num_cells
            )

        self.softmax_probs = softmax_probs
        self.refine_level = refine_level
        self.encoders = encoders

        try:
            version_module = importlib.import_module(
                f"panhumanpy._tools.{model_version}"
            )
            version_path = files(version_module)
            postprocessing_dir_path = version_path/"postprocessing"
        except (ImportError, ModuleNotFoundError) as e:
            raise RuntimeError(
                "postprocessing module not found. Please ensure it is installed"
            ) from e

        self.refined_annotations_file_name = (
            f'panhuman_annotate_{refine_level}.csv'
        )
        self._refined_annotations_df_path = (
            postprocessing_dir_path / self.refined_annotations_file_name
        )
        
        try:
            self.annotations_df = pd.read_csv(
                self._refined_annotations_df_path,
                index_col=None
            )
        except FileNotFoundError as e:
            raise FileNotFoundError(
                f"Annotation file {self.refined_annotations_file_name} not "
                f"found in postprocessing directory"
            ) from e
            
        required_columns = ['Orig_Label', f'Annotate_{refine_level}']
        missing_cols = [col for col in required_columns 
                       if col not in self.annotations_df.columns]
        if missing_cols:
            raise ValueError(
                f"Annotation file missing required columns: {missing_cols}"
            )

    def __combined_labels_w_consistency(self):
        """
        Private method: Creates labels with consistency flag.
        
        Returns
        -------
        list of str
            Combined labels with appended consistency flag.
        """

        labels_w_consistency_flag = [
            f"{self.combined_labels[i]}_{self.full_consistent_hierarchy[i]}"
            for i in range(self._num_cells)
        ]

        return labels_w_consistency_flag

    def __encoders_dict(self):
        """
        Private method: Creates a dictionary mapping of label encoders.
        
        Returns
        -------
        dict
            Dictionary mapping level numbers to label encodings.
        """

        enc_dicts = {}
        for i, encoder in enumerate(self.encoders):
            level_name = int(i)
            enc_dicts[level_name] = {
                label: index for index, label in enumerate(encoder.classes_)
                }

        return enc_dicts

    def __annotations_dict(self):
        """
        Private method: Creates a dictionary of annotation mappings.
        
        Returns
        -------
        dict
            Dictionary mapping original labels to refined annotations.
        """

        annot_dict = dict(
            zip(
            self.annotations_df['Orig_Label'], 
            self.annotations_df[f'Annotate_{self.refine_level}']
            )
            )
        for fine_label in self.annotations_df[f'Annotate_{self.refine_level}']:
            annot_dict[fine_label] = fine_label

        return annot_dict

    def __softmax_arrays_dict(self):
        """
        Private method: Creates a dictionary of softmax probability 
        arrays.
        
        Returns
        -------
        dict
            Dictionary mapping array identifiers to softmax arrays.
        """

        softmax = {
            f"arr_{i}": np.array(row) for i, row 
            in enumerate(self.softmax_probs)
            }

        return softmax

    def __map_to_annotate_refine(self, label): 
        """
        Private method: Maps a label to its refined annotation.
        
        Parameters
        ----------
        label : str
            Original label with consistency flag.
            
        Returns
        -------
        str or list
            Refined label or list of potential refined labels.
        """
        label_split = label.split("_")
        flag = label_split[-1]
        label = '_'.join(label_split[:-1])
        annot_dict = self.__annotations_dict()

        if flag == "True":  
            refined_label = annot_dict.get(label)
            if pd.isna(refined_label):
                matching_df = self.annotations_df[
                    self.annotations_df['Orig_Label'].str.startswith(
                        label, na=False
                        )
                ]
                matching_refined_labels = matching_df[
                    f'Annotate_{self.refine_level}'
                ].tolist()
                matching_refined_labels = list(set(matching_refined_labels))
                return matching_refined_labels
            if refined_label == label:
                return refined_label
            elif refined_label in label:
                return refined_label
        return "False"

    def __refinement_type(self):
        """
        Private method: Determines the type of refinement for each cell.
        
        Returns
        -------
        list
            List of refinement type categories for each cell.
        """

        labels_w_consistency_flag = self.__combined_labels_w_consistency()

        refine_type = pd.Series(labels_w_consistency_flag).apply(
            self.__map_to_annotate_refine
        )

        refine_type = refine_type.apply(categorize_refinement_type).tolist()

        return refine_type

    def __softmax_classes_dict(self):
        """
        Private method: Creates a dictionary of softmax probabilities by
         class.
        
        Returns
        -------
        dict
            Nested dictionary mapping hierarchy levels and classes to 
            probabilities.
        """

        precomputed_softmax = {}

        levels_classes_dict = self.__encoders_dict()
        for level, level_dict in levels_classes_dict.items():
            arr_key = f"arr_{level}"
            softmax = self.__softmax_arrays_dict()
            if arr_key in softmax:
                softmax_array = softmax[arr_key]
                precomputed_softmax[level] = {
                    key: softmax_array[:, idx] for key, idx 
                    in level_dict.items() 
                    if idx < softmax_array.shape[1]
            }

        return precomputed_softmax

    def refine_labels(self):
        """
        Refines raw predicted labels using reference annotations and 
        confidence scores.
        
        This method applies a multi-step refinement process to improve 
        annotation quality:
        1. Identifies labels with consistent hierarchies
        2. Maps consistent labels to reference annotations
        3. For ambiguous cases, selects the annotation with highest 
            confidence
        4. Returns the most specific (leaf) annotation level
        
        Returns
        -------
        list of str
            Refined cell type labels at the specified refinement level.
            
        Notes
        -----
        The refinement process prioritizes hierarchical consistency and 
        reference annotations while using confidence scores to resolve 
        ambiguities.
        """
        
        labels_w_consistency_flag = self.__combined_labels_w_consistency()
        labels_options = pd.Series(labels_w_consistency_flag).apply(
            self.__map_to_annotate_refine
        ).tolist()
        
        refined_labels = []

        refine_types = self.__refinement_type()
        precomputed_softmax = self.__softmax_classes_dict()

        for i in range(self._num_cells):
            if refine_types[i] == "Further":
                annotations = labels_options[i]
                max_value = -np.inf
                best_prediction = None

                for pred in annotations:
                    levels = len(pred.split("|")) - 1

                    if pred in precomputed_softmax[levels]:
                        value = precomputed_softmax[levels][pred][i]  
                        if value > max_value:
                            max_value = value
                            best_prediction = pred

            else:
                best_prediction = labels_options[i]

            refined_label = (
                best_prediction.split("|")[-1] if isinstance(
                    best_prediction, str
                    ) else best_prediction
            )

            refined_labels.append(refined_label)

        return refined_labels
