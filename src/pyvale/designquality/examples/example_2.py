'''
Example 2 - Sample quality: 3D monoblock parameter study
Purpose: Demonstrate that design quality assessment works in a more realistic, higher dimensional engineering parameter space and that attractive 2D projections do not guarantee full dimensional coverage.
User workflow:
1. Define the multi-parameter bounds, generate then compare at least two candidate designs with comparable numbers of sample points.
2. Analyse separation/discrepancy in the full normalised space and correlation/projections in selected parameter pairs.
3. Demonstrate at least one deliberately deficient design (e.g. duplicated samples or correlated parameter columns).
4. Save a numerical quality summary and representative pairwise projection figure(s).
'''

import numpy as np

from src.generate_matrix import GenerateMatrix
from sampling_quality import SamplingQuality