'''
Sampling Quality: 2D plate with a hole
Purpose: Introduce design space sampling quality using parameters from a recognisable PyVale mechanical
problem.
User Workflow:
1. Define input parameter ranges and generate candidate sample sets
2. Normalise all sample sets consistently
3. Compute minimum separation, discrepancy and pairwise projection/correlation diagnostics
4. Save sample/projection figures and a numeric comparison table
5. Explain why the rankings differ and why this says nothing about measurement usefulness
'''

from src.generate_matrix import GenerateMatrix
from src.sampling import SamplingQuality

SAMPLES = 20

YOUNGS_MOD = 108*10**3
POISSONS_RATIO = 0.33

YOUNGS_MOD_PM = 500
POISSONS_RATIO_PM = 0.05

random_design_matrix, lhs_design_matrix, cartesian_grid_matrix = GenerateMatrix(samples=SAMPLES,
                                                                                parameters = [YOUNGS_MOD, POISSONS_RATIO],
                                                                                plus_minus =[YOUNGS_MOD_PM, POISSONS_RATIO_PM]).generate()

SamplingQuality(design_matrix=random_design_matrix)

# so this has an input matrix that was generated randomnly, I think we want to have maybe an *args input here and then can display the results and do it fot each matrix? have a statement in the run method that
# determines how many inputs were given (like the length of the arg?) and runs the class that many times?

