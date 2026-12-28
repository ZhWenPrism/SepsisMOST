"""Model inputs, data split and standardisation.

The input files are described in docs/DATA_FORMAT.md. Standardisation
parameters are estimated on the training split only and applied unchanged to
the validation, internal test and external data.
"""
from __future__ import annotations


from .standardisation import Standardiser, _check_feature_dtypes
from .cohort import (CohortTensors, TEMPORAL_LABEL_KEYS, _check_stay_alignment,
                     load_cohort, load_scoring_inputs)


from .splits import stratified_split, validate_split_indices
