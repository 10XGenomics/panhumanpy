"""
panhumanpy - A package for cell annotation using Azimuth Neural Network.
"""

from .ANNotate import AzimuthNN_base, annotate_core

__all__ = [
    'AzimuthNN_base',
    'annotate_core',
]

__version__ = '1.1.0'
__author__ = 'Satija Lab (New York Genome Center) and 10x Genomics'
