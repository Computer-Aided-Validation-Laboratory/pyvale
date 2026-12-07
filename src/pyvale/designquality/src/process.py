'''
docstring
'''

import numpy as np

def generate_matrix():
    '''
    need this code to take some kind of inputs (parameter ranges maybe) and
    generate random/cartesian grid/latin hyperspace sampling numbers to
    make a matrix?
    '''





def normalise_matrix(design_matrix: np.array) -> np.array:
    '''
    computes the min-max normalised matrix based on the inputted design matrix
    
    Args:
        design_matrix (np.array) -> user-inputted design matrix of shape (samples,
        parameters)
    Returns:
        normalised_design_matrix (np.array) -> min-max scaled / normalised
        design matrix
    ''' 
    maximum_values = design_matrix.max(axis = 0, keepdims = True)
    minimum_values = design_matrix.min(axis = 0, keepdims = True)

    ranges = maximum_values - minimum_values

    scale_factors = 1 / ranges
    normalised_design_matrix = (design_matrix - minimum_values) * scale_factors

    return normalised_design_matrix