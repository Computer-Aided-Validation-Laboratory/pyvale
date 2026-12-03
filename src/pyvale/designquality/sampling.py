import numpy as np

from scipy.spatial.distance import cdist, pdist
from scipy.stats import qmc

design_matrix_input = np.asarray(
    [[1, 2, 3, 14, 5, 6],
     [3, 16, 7, 8, 9, 2],
     [6, 13, 2, 8, 16, 9],
     [11, 13, 9, 12, 10, 7],
     [7, 8, 2, 13, 16, 8]])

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

    # need to investigate whether this is better or worse than Z-score normalisation,
    # which makes it a distribution with a mean of 0 and a standard deviation of 1,
    # i think this is fine though
    
    maximum_values = design_matrix.max(axis = 0, keepdims = True)
    minimum_values = design_matrix.min(axis = 0, keepdims = True)

    ranges = maximum_values - minimum_values

    scale_factors = 1 / ranges
    normalised_design_matrix = (design_matrix - minimum_values) * scale_factors

    return normalised_design_matrix

def maximin_quality(design_matrix: np.array, *scaling):
    '''
    duplicates are currently deleted from calculations, maybe should add
    in a penalty for how many points there are? also should i delete
    them from nearest neighbour calculations?
    want both maximin/NN to be as high as possible
    handles parameter scaling if needs be - maybe we use args here - need
    to get a proper weighting tho - not sure what sensible approximations
    can be made for this.
    '''

    scaled_parameters = int(len(scaling) / 2)

    for i in range(scaled_parameters):
        design_matrix[:,scaling[i]] *= scaling[i+scaled_parameters]

    unique_points = len(np.unique(design_matrix, axis = 0))
    duplicate_points = len(design_matrix) - unique_points

    if duplicate_points == 0:
        euclidean_distances = pdist(design_matrix)
        maximin = euclidean_distances.min()
    else:
        matrix = np.unique(design_matrix, axis = 0)
        euclidean_distances = pdist(matrix)
        maximin_unique = euclidean_distances
        maximin = maximin_unique * (unique_points/(unique_points + duplicate_points))

    nearest_neighbour = cdist(design_matrix, design_matrix)
    np.fill_diagonal(nearest_neighbour, np.inf)
    nearest = nearest_neighbour.min(axis = 1)

    print(f"maximin quality (pairwise separation): {maximin} ")
    print(f"nearest neighnour: {np.mean(nearest)}")

def discrepancy_measure(design_matrix: np.array):
    '''
    a discrepancy/space-filling measure suitable for designs normalised to the unit hypercube ( centered L2
    discrepancy), lower values indicate better space-filling. Zero is perfect uniform distribution. This only
    specifies one measure so should be fine with L2, but can add more afterwards if needed
    '''

    discrepancy = qmc.discrepancy(design_matrix, method = "CD")
    print(f"discrepancy measure: {discrepancy}")

    return discrepancy

def pairwise_parameter_correlation(design_matrix: np.array):
    '''
    expose poor coverage in low-dimensional projections. finding projection quality
    which is a measure of how accurately higher-dimensional data maps into lower-
    dimensional space (2D/3D), simpler than discrepancy measure.
    ranges between -1 and +1, if +1, parameters are dependent and move together, if -1
    they move in opposite directions and is 0 parameters are independent, and that is
    what you want it to be. 

    A large value indicates the samples collapse onto a line or diagonal in a 2D projection,
    most important for LHS (latin hyperspace sampling) designs where good 1D stratification
    can still hide poor 2D projections

    0-0.05 excellent
    0.05-0.1 good
    0.1-0.2 acceptable
    0.2 bad
    '''

    correlation = np.corrcoef(design_matrix, rowvar = False)
    correlation_abs = np.abs(correlation)

    max_correlation = correlation_abs[np.triu_indices_from(correlation_abs, k=1)]
    maximum_correlation = max_correlation.max()
    mean_correlation = np.mean(max_correlation)

    print(f"maximum correlation: {maximum_correlation}")
    print(f"mean correlation: {mean_correlation}")

# questions for meningful diagnostics for degenerate and badly scaled designs:
# 1. are some dimensions effectively unused
# 2. are points collapsing onto lower-dimensional manifolds
# 3. is the design numerically ill-conditioned
# 4. are some variables dominating the geometry because of poor-scaling

def degeneracy_diagnostics(design_matrix:np.array):
    '''
    1. design matrix condition number
    2. singular value spectrum
    3. minimum singular value
    4. effective dimension

    Args:
        design_matrix (np.array): normalised design matrix
    '''

    # start with design matrix condition number - how sensitive model estimates
    # and numerical computations are to small changes in the data or floating-point
    # rounding
    # lower condition number indicates better design
    centered_design_matrix = design_matrix - design_matrix.mean(axis=0)
    _, s, _ = np.linalg.svd(centered_design_matrix, full_matrices=False)

    if np.isclose(s[-1], 0):
        return np.inf

    condition_number = s[0] / s[-1]

    minimum_singular_value = s[-1] # how much spread is there in the worst
    # covered dimension?
    # singular value of matrix = non-negative square roots of the eigenvalues of
    # A*A, they exist for any mxn matrix

    singular_value_spectrum = s

    print(f"condition number: {condition_number}")
    print(f"minimum singular value: {minimum_singular_value}")
    print(f"singular_value_spectrum: {singular_value_spectrum}")

    # lets compute the effective dimension - measures how many independent
    # active axes of variation its features actually span, accounts for
    # correlations and unequal variance across columns

    eigenvalues = s**2
    effective_dimension = (eigenvalues.sum()**2)/((eigenvalues**2).sum())

    print(f"effective dimension: {effective_dimension}")


def scaling_diagnostics(design_matrix:np.array):
    '''
    1. dimension-wise coverage ratio - measures how completely a specific
    category, attribute or dimension is represented within a data set, system
    or evaluation framework. Instead of looking at a single overall average, it
    breaks coverage into individual parts to reveal blind spots or missing data
    2. marginal entropy
    3. variance ratio
    '''

    # 1. dimension-wise coverage ratio (need to see how many points there are for this in total?)
    # will assess how well each individual input dimension is spanned or populated relative to
    # its target domain or total sample count
    # different method based on data inputs
    # continuous variables/space-filling designs = Latin Hypercube Sampling (LHS)
    # discrete indicators = dummy variables or sparse/missing data matrices
    #
    # * continous variables
    # coverage_col_j = (max (Xj) - min (Xj))/ (U_j - L_j)
    # need to not have a normalised matrix for this??? or i need to be normalising my matrix to the
    # whole range of parameter values rather than just the ones present

    # maybe i need some parameter range inputs?







if __name__ == "__main__":
    normal_design_matrix = normalise_matrix(design_matrix_input)
    maximin_quality(normal_design_matrix)
    centered_discrepancy = discrepancy_measure(normal_design_matrix)
    pairwise_parameter_correlation(normal_design_matrix)


# okay talked to joel this is what he has to say
# sp can take bounded inputs like the value of this is this (e.g. youngs modulus is 108e3 and then can do a range of like pm 50 and then i use a sampling technique like Latin hypercube or random or catesian grid and then generate a number of points (samples) between the value and the values of the plus minus, i generate this into a numpy array and use that as the input and it works super well.
# thats for example one - but also should be able to take in discreet inputs like can just take in a numpy array as the input as well as generating its own based on given parameter bounds.
# joel is also under the impression that it is going to be able to predict the younds modulus that was used based on the samples given or maybe the ouput idk?? but this should be good - will restructure this whole thing tomorrow and use it for inputs - should have a separate script with the constructing of the numpy arrays and the normalisation of the matrix.
# local code means my code as well. 
