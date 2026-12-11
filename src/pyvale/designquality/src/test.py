import numpy as np

from generate_matrix import GenerateMatrix


def inputs(*input_matrices: np.ndarray) -> int:
    '''ds'''

    number = len(input_matrices)

    return number

SAMPLES = 20

YOUNGS_MOD = 108*10**3
POISSONS_RATIO = 0.33

YOUNGS_MOD_PM = 500
POISSONS_RATIO_PM = 0.05

random, lhs, cartesian = GenerateMatrix(
    samples=SAMPLES,
    parameters = [YOUNGS_MOD, POISSONS_RATIO],
    plus_minus =[YOUNGS_MOD_PM, POISSONS_RATIO_PM]).generate()

n_matrices = inputs(random, lhs, cartesian)

print(n_matrices)
