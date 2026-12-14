'''
contains SamplingQuality class which contains methods for assessing the
sampling quality of an inputted design matrix
'''

import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.stats import qmc
from tabulate import tabulate

from sampler import normalise_matrix, UniformSampler, RandomSampler, LatinHypercubeSampler, CartesianGridSampler

class SamplingQuality:
    '''
    Class that assesses the sampling quality of a user-inputted design matrix and how
    well the parameter space is sampled. A number of tests are run.

    Attributes:
        design_matrix (np.array): design matrix to be tested

    Methods:
        maximin_quality(*scaling) -> int:
            calculates the minimum pairwise separation (maximin quality) of the
            normalised design matrix, taking into account repeated points and
            optional parameter scaling. also calculates the average nearest
            neighbour distance. These distances should be maximised.

        discrepancy_measure() -> float:
            caculates the centered discrepancy of the normalised design matrix
            (measure of how evenly spread the sample points are). Lower values
            suggest better space-filling

        pairwise_parameter_corrrelation() -> float:
            calculates the maximum and mean pairwise parameter correlation of the
            design matrix - measures how accurately higher-dimensional data maps
            into lower-dimensional space. Ideal result is between 0 and 0.05

        degeneracy_diagnostics() -> float | np.array:
            calculates 4 properties of the normalised design matrix. all give
            information about how dimensions are being used.
            1. design matrix condition number - ratio of largest : smallest
            singular values. Ideal is close to 1
            2. minimum singular value
            3. singular value spectrum - all the matrix's singular values
            4. effective dimension - how many independent pieces of information
            the matrix provides to a model

        scaling_diagnostics() -> float:
            calculates the variance inflation factors (VIFs) - measures how much
            a predictor variable's estimate gets 'inflated' due to overlap with
            other predictor variables in the model. A high VIF suggests that one
            variable can be easily predicted from others in the model.
        
        gather() -> None:
            runs the above method and saves the variables correctly and displays
            the calculated variables in a table alongside the ideal values for them
    '''

    def __init__(self, samples: list, upper_bounds: list, lower_bounds: list, design_matrix:np.array):

        self.normalised_matrix = normalise_matrix(design_matrix)
        self.design_matrix = design_matrix
        self.samples = samples
        self.lower_bounds = lower_bounds
        self.upper_bounds = upper_bounds

        self.random_matrix = None
        self.latin_hypercube_matrix = None
        self.caretsian_matrix = None
        self.uniform_matrix = None
        self.number = None

        self.matrix_generation()

    def matrix_generation(self) -> None:
        '''
        docstring
        '''
        self.random_matrix = RandomSampler(size= self.samples, lower_bounds=self.lower_bounds, upper_bounds=self.upper_bounds)
        self.uniform_matrix = UniformSampler(size= self.samples, lower_bounds=self.lower_bounds, upper_bounds=self.upper_bounds)
        self.latin_hypercube_matrix = LatinHypercubeSampler(size= self.samples, lower_bounds=self.lower_bounds, upper_bounds=self.upper_bounds)
        self.caretsian_matrix = CartesianGridSampler(size= self.samples, lower_bounds=self.lower_bounds, upper_bounds=self.upper_bounds)

        number = 3 if self.caretsian_matrix is None else 4

        self.gather()

        return number

    def maximin_quality(self, design_matrix, *scaling) -> float:
        '''
        method that calculates the minimin pairwise separation (maximin
        quality) of the design matrix (normalised to unit hypercube). Ideal
        is to maximise this quality

        Args:
            *scaling (float): deals with optional parameter scaling, if one
            parameter needs more/less weighting than other, enter the index
            of the column containing the parameter followed by the multiplier
            to weight the parameter
        
        Returns:
            maximin (float): the value for minimum pairwise separation
            nearest (float): mean nearest neghbour calculation
        '''

        # need to get rid of parameter scaling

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
        nearest = np.mean(nearest_neighbour.min(axis = 1))

        return maximin, nearest

    def discrepancy_measure(self) -> float:
        '''
        calculates the centered discrepancy of the normalised design matrix.
        is a measure of how the paramater space is filled and if it is even
        or not. ideal result is 0.

        Args:
            None
        
        Returns:
            discrepancy (float): centered discrepancy of matrix
        '''
        discrepancy = qmc.discrepancy(self.normalised_matrix, method = "CD")

        return discrepancy

    def pairwise_paramater_correlation(self, input_matrix) -> float:
        '''
        calculates the maximum and mean pairwise parameter correlation of the
        design matrix - measures how accurately higher-dimensional data maps
        into lower-dimensional space. Ideal result is between 0 and 0.05 (max)

        Args:
            None
        
        Returns:
            max_correlation (float): maximum pairwise parameter correlation
            mean_correlation (float): mean pairwise paraneter correlation
        '''
        design_matrix  = input_matrix # needs to be normalised
        correlation = np.corrcoef(design_matrix, rowvar = False)
        correlation_abs = np.abs(correlation)

        max_correlation = correlation_abs[np.triu_indices_from(correlation_abs, k=1)]
        maximum_correlation = max_correlation.max()
        mean_correlation = np.mean(max_correlation)

        return maximum_correlation, mean_correlation

    def degeneracy_diagnostics(self) -> np.ndarray | float:
        '''
        calculates 4 properties of the normalised design matrix. all give
        information about how dimensions are being used.
        1. design matrix condition number - ratio of largest : smallest
        singular values. Ideal is close to 1
        2. minimum singular value
        3. singular value spectrum - all the matrix's singular values
        4. effective dimension - how many independent pieces of information
        the matrix provides to a model

        Args:
            None
        
        Returns:
            condition_number (float): design matrix condition number
            minimum_singular_value (float): smallest singular value
            singular_value_spectrum (np.array): all singular values
            effective_dimension (float): effective dimension of matrix
        '''
        design_matrix = self.normalised_matrix
        centered_design_matrix = design_matrix - design_matrix.mean(axis=0)
        _, singular, _ = np.linalg.svd(centered_design_matrix, full_matrices=False)

        #if np.isclose(singular[-1], 0):
            #return np.inf

        condition_number = singular[0]/singular[1]
        minimum_singular_value = singular[-1]
        singular_value_spectrum = singular
        effective_dimension = (((singular**2).sum())**2)/(((singular**2)**2).sum())
    
        return condition_number, minimum_singular_value, singular_value_spectrum, effective_dimension

    def scaling_diagnostics(self) -> float:
        '''
        method for calculating the variance inflation factors of the design matrix, shows
        how easy it is to infer other parameters from each other. The higher the VIF, the
        easier it is to estimate parameters from existing ones.

        Args:
            None
        
        Returns:
            variance_inflation_factors (float): VIF of design matrix
        '''
        design_matrix = self.design_matrix
        correlation_matrix = np.corrcoef(design_matrix, rowvar=False)
        inverse_correlation_matrix = np.linalg.inv(correlation_matrix)

        variance_inflation_factors = np.diag(inverse_correlation_matrix)

        return variance_inflation_factors

    def gather(self):
        '''
        calls the methods peforming the calculations above and stores the returns
        as correct variables

        Args:
            None
        Returns:
            None
        '''
        maximin, nearest_neighbour, discrepancy, max_correlation, mean_correlation = np.empty()
        condition_number, minimum_singular_value, singular_value_spectrum, effective_dimension, vifs = np.empty()

        matrices = np.array([self.random_matrix, self.latin_hypercube_matrix, self.caretsian_matrix])

        if self.caretsian_matrix is None:
            self.number = 2
            maximin[2] = None
            nearest_neighbour[2]= None
            discrepancy[2]= None
            max_correlation[2]= None
            mean_correlation[2] = None
            condition_number[2]= None
            minimum_singular_value[2]= None
            singular_value_spectrum[2]= None
            effective_dimension[2]= None
            vifs[2] = None

        for i in range(self.number):
            maximin[i], nearest_neighbour[i] = np.round(self.maximin_quality(design_matrix=matrices[i]), decimals=3)
            discrepancy[i] = np.round(self.discrepancy_measure(design_matrix=matrices[i]), decimals=3)
            max_correlation[i], mean_correlation[i] = np.round(self.pairwise_paramater_correlation(design_matrix=matrices[i]), decimals=3)
            condition_number[i], minimum_singular_value[i], singular_value_spectrum[i], effective_dimension[i] = np.round(self.degeneracy_diagnostics(design_matrix=matrices[i]), decimals=3)
            vifs[i] = np.round(self.scaling_diagnostics(design_matrix=matrices[i]), decimals=3)

        if self.caretsian_matrix is None:
            print(tabulate([['Maximin Quality', maximin[0], maximin[1],'high'],
                            ['Mean Nearest Neighbour',nearest_neighbour[0], nearest_neighbour[1], 'high'],
                            ['Discrepancy Measure', discrepancy[0], discrepancy[1], '0'],
                            ['Maximum Correlation (pairwise)',max_correlation[0], discrepancy[1], '0'],
                            ['Mean Correlation (pairwise)',mean_correlation[0], mean_correlation[1], '0'],
                            ['Condition Number',condition_number[0], condition_number[1], '< 10'],
                            ['Minimum Singular Value', minimum_singular_value[0], minimum_singular_value[1], '!= 0'],
                            ['Singular Value Spectrum', singular_value_spectrum[0], singular_value_spectrum[1], 'N/A'],
                            ['Effective Dimension', effective_dimension[0], effective_dimension[1], '1'],
                            ['Scaling Diagnostics', vifs[0], vifs[1], '1']],
                            headers=['Diagnostic','random_result','LHS_result','cartesian_result','Ideal Result']))
        else:
                        print(tabulate([['Maximin Quality', maximin[0], maximin[1],maximin[2] ,'high'],
                            ['Mean Nearest Neighbour',nearest_neighbour[0], nearest_neighbour[1], nearest_neighbour[2], 'high'],
                            ['Discrepancy Measure', discrepancy[0], discrepancy[1], discrepancy[2], '0'],
                            ['Maximum Correlation (pairwise)',max_correlation[0], max_correlation[1], max_correlation[2], '0'],
                            ['Mean Correlation (pairwise)',mean_correlation[0], mean_correlation[1], mean_correlation[2], '0'],
                            ['Condition Number',condition_number[0], condition_number[1], condition_number[2], '< 10'],
                            ['Minimum Singular Value', minimum_singular_value[0], minimum_singular_value[1], minimum_singular_value[2], '!= 0'],
                            ['Singular Value Spectrum', singular_value_spectrum[0], singular_value_spectrum[1], singular_value_spectrum[2], 'N/A'],
                            ['Effective Dimension', effective_dimension[0], effective_dimension[1], effective_dimension[2], '1'],
                            ['Scaling Diagnostics', vifs[0], vifs[1], vifs[2], '1']],
                            headers=['Diagnostic','random_result','LHS_result','cartesian_result','Ideal Result']))
