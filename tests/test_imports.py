"""
Test module imports for panhumanpy.
"""

import inspect

import panhumanpy


def test_package_import():
    """The panhumanpy package can be imported."""
    assert panhumanpy is not None


def test_version():
    """The package has a non-empty version string."""
    assert isinstance(panhumanpy.__version__, str)
    assert panhumanpy.__version__ != ""


def test_exposed_classes_and_functions():
    """The expected public classes and functions are exposed."""
    assert inspect.isclass(panhumanpy.AzimuthNN_base)
    assert callable(panhumanpy.annotate_core)


def test_all_variable():
    """__all__ lists exactly the public API."""
    assert set(panhumanpy.__all__) == {"AzimuthNN_base", "annotate_core"}


def test_internal_imports():
    """Internal modules can be imported."""
    from panhumanpy import ANNotate, ANNotate_tools  # noqa: F401


def test_tool_classes_import():
    """Helper classes used by the pipeline can be imported."""
    from panhumanpy.ANNotate_tools import (  # noqa: F401
        AutoloadInferenceTools,
        CalibrationSingleClassifier,
        Inference,
        InferenceInputData,
        OutputLabels,
        PostprocessingAzimuthLabels,
        QueryObj,
        ReadQueryObj,
    )


def test_base_class_inheritance():
    """AzimuthNN_base builds on AutoloadInferenceTools."""
    from panhumanpy.ANNotate_tools import AutoloadInferenceTools

    assert issubclass(panhumanpy.AzimuthNN_base, AutoloadInferenceTools)
