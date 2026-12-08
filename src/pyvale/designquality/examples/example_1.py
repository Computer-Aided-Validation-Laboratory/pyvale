'''
Sampling Quality: 2D plate with a hole
Purpose: Introduce design space sampling quality using parameters from a recognisable PyVale mechanical problem.
User Workflow:
1. Define input parameter ranges and generate candidate sample sets
2. Normalise all sample sets consistently
3. Compute minimum separation, discrepancy and pairwise projection/correlation diagnostics
4. Save sample/projection figures and a numeric comparison table
5. Explain why the rankings differ and why this says nothing by itself about measurement informativeness
'''

from ..src.sampling import SamplingQuality
from ..src.generate_matrix import 
 #use relative imports here and make separate example folder

input_matrix = matrix_generation(parameters)

SamplingQuality(input_matrix)

# will have an input for how matrix should be generated?? or am I meant to compute them all at the same time.



