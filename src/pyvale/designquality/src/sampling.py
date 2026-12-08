'''
contains SamplingQuality class which contains methods for assessing the
sampling quality of an inputted design matrix
'''

import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.stats import qmc
from tabulate import tabulate

from .generate_matrix import normalise_matrix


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
            runs the above method and saves the variables correctly

        display() -> None:
            displays the calculated variables in a table alongside the ideal
            values for them
    '''

    def __init__(self, design_matrix:np.array):

        self.normalised_matrix = normalise_matrix(design_matrix)
        self.design_matrix = design_matrix

        self.maximin = None
        self.nearest_neighbour = None
        self.discrepancy = None
        self.max_correlation = None
        self.mean_correlation = None
        self.condition_number = None
        self.minimum_singular_value = None
        self.singular_value_spectrum = None
        self.effective_dimension = None

        self.gather()

    def maximin_quality(self, *scaling) -> float:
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

        scaled_parameters = int(len(scaling) / 2)

        for i in range(scaled_parameters):
            self.design_matrix[:,scaling[i]] *= scaling[i+scaled_parameters]

        unique_points = len(np.unique(self.design_matrix, axis = 0))
        duplicate_points = len(self.design_matrix) - unique_points

        if duplicate_points == 0:
            euclidean_distances = pdist(self.design_matrix)
            maximin = euclidean_distances.min()
        else:
            matrix = np.unique(self.design_matrix, axis = 0)
            euclidean_distances = pdist(matrix)
            maximin_unique = euclidean_distances
            maximin = maximin_unique * (unique_points/(unique_points + duplicate_points))

        nearest_neighbour = cdist(self.design_matrix, self.design_matrix)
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

    def pairwise_paramater_correlation(self) -> float:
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
        design_matrix  = self.normalised_matrix
        correlation = np.corrcoef(design_matrix, rowvar = False)
        correlation_abs = np.abs(correlation)

        max_correlation = correlation_abs[np.triu_indices_from(correlation_abs, k=1)]
        maximum_correlation = max_correlation.max()
        mean_correlation = np.mean(max_correlation)

        return maximum_correlation, mean_correlation

    def degeneracy_diagnostics(self) -> float | np.array:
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

        self.maximin, self.nearest_neighbour = self.maximin_quality()
        self.discrepancy = self.discrepancy_measure()
        self.max_correlation, self.mean_correlation = self.pairwise_paramater_correlation()
        self.condition_number, self.minimum_singular_value, self.singular_value_spectrum, self.effective_dimension = self.degeneracy_diagnostics()
        self.vifs = self.scaling_diagnostics()

        self.display()

    def display(self):
        '''
        displays the results of the class

        Args:
            None
    
        Returns:
            None
        '''
        print(tabulate([['Maximin Quality', round(self.maximin, 3), 'high'],
                        ['Mean Nearest Neighbour', round(self.nearest_neighbour, 3), 'high'],
                        ['Discrepancy Measure', round(self.discrepancy, 3), '0'],
                        ['Maximum Correlation (pairwise)', round(self.max_correlation, 3), '0'],
                        ['Mean Correlation (pairwise)', round(self.mean_correlation, 3), '0'],
                        ['Condition Number', round(self.condition_number, 3), '< 10'],
                        ['Minimum Singular Value', round(self.minimum_singular_value, 3), '!= 0'],
                        ['Singular Value Spectrum', np.round(self.singular_value_spectrum, decimals=2), 'N/A'],
                        ['Effective Dimension', round(self.effective_dimension, 3), '1'],
                        ['Scaling Diagnostics', np.round(self.vifs, decimals=3), '1']], headers=['Diagnostic', 'Result', 'Ideal Result']))


design_matrix_input = np.asarray(
    [[1, 2, 3, 14, 5, 6],
     [3, 16, 7, 8, 9, 2],
     [6, 13, 26, 8, 16, 9],
     [11, 13, 9, 12, 10, 7],
     [7, 8, 2, 13, 16, 8]])


if __name__ == '__main__':
    x = SamplingQuality(design_matrix_input)
