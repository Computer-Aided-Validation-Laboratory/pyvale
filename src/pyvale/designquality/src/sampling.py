'''
module docstring
'''

import numpy as np

from scipy.stats import qmc
from scipy.spatial.distance import cdist
from scipy.spatial.distance import pdist

from tabulate import tabulate

from process import normalise_matrix


class SamplingQuality:
    '''
    dosctring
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

    def maximin_quality(self, *scaling) -> int:
        '''
        docstring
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

    def discrepancy_measure(self, design_matrix: np.array) -> float:
        '''
        docstring
        '''
        discrepancy = qmc.discrepancy(design_matrix, method = "CD")

        return discrepancy

    def pairwise_paramater_correlation(self, design_matrix: np.array) -> float:
        '''
        docstring
        '''
        correlation = np.corrcoef(design_matrix, rowvar = False)
        correlation_abs = np.abs(correlation)

        max_correlation = correlation_abs[np.triu_indices_from(correlation_abs, k=1)]
        maximum_correlation = max_correlation.max()
        mean_correlation = np.mean(max_correlation)

        return maximum_correlation, mean_correlation

    def degeneracy_diagnostics(self, design_matrix: np.array):
        '''
        docstring
        '''
        centered_design_matrix = design_matrix - design_matrix.mean(axis=0)
        _, singular, _ = np.linalg.svd(centered_design_matrix, full_matrices=False)

        #if np.isclose(singular[-1], 0):
            #return np.inf

        condition_number = singular[0]/singular[1]
        minimum_singular_value = singular[-1]
        singular_value_spectrum = singular
        effective_dimension = (((singular**2).sum())**2)/(((singular**2)**2).sum())
    
        return condition_number, minimum_singular_value, singular_value_spectrum, effective_dimension

    def scaling_diagnostics(self, design_matrix: np.array) -> float:
        '''
        docstring
        '''
        correlation_matrix = np.corrcoef(design_matrix, rowvar=False)
        inverse_correlation_matrix = np.linalg.inv(correlation_matrix)

        variance_inflation_factors = np.diag(inverse_correlation_matrix)

        return variance_inflation_factors

    def gather(self):
        '''
        displays all values computed thus far in a table
        explains value of each one
        '''

        self.maximin, self.nearest_neighbour = self.maximin_quality(self.normalised_matrix)
        self.discrepancy = self.discrepancy_measure(self.normalised_matrix)
        self.max_correlation, self.mean_correlation = self.pairwise_paramater_correlation(self.normalised_matrix)
        self.condition_number, self.minimum_singular_value, self.singular_value_spectrum, self.effective_dimension = self.degeneracy_diagnostics(self.normalised_matrix)
        self.vifs = self.scaling_diagnostics(self.design_matrix)

        self.display()

    def display(self):
        '''
        docstring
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
