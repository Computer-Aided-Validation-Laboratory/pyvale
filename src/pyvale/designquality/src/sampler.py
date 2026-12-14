'''creates design matrices using variety of sampling techniques'''

import numpy as np
import pandas as pd
from scipy.stats import qmc
from scipy.stats.qmc import LatinHypercube


class UniformSampler:
    '''
    docstring
    '''

    def __init__(self, size: list, lower_bounds: list, upper_bounds: list):
        self.samples = size
        self.lower_bounds = lower_bounds
        self.upper_bounds = upper_bounds

        self.samples_frame = None

        self.generate_points()

    def generate_points(self) -> None:
        '''
        generates uniform grid of samples based on inputted user bounds and sample numbers
        '''
        if not (len(self.lower_bounds) == len(self.upper_bounds) == len(self.samples)):
            raise ValueError("bounds and samples must have equal lengths")

        if np.any(self.upper_bounds <= self.lower_bounds):
            raise ValueError("upper bounds must be greater than lower bounds")

        parameter_number = len(self.upper_bounds)

        self.lower_bounds = np.asarray(self.lower_bounds, dtype=float)
        self.upper_bounds = np.asarray(self.upper_bounds, dtype=float)
        self.samples = np.asarray(self.samples, dtype=int)

        ranges = self.upper_bounds-self.lower_bounds

        spacings = ranges/self.samples

        initial_frame = pd.DataFrame()

        for i in range(parameter_number):
            coordinates = np.arange(self.lower_bounds[i], self.upper_bounds[i], spacings[i], dtype = object)
            coordinates = pd.DataFrame(coordinates)
            initial_frame = pd.concat([initial_frame, coordinates], axis=1)

        self.samples_frame = initial_frame

        self.uniform_design_matrix()

    def uniform_design_matrix(self) -> np.array:
        '''
        docstring
        '''
        self.samples_frame.columns = range(self.samples_frame.shape[1])
        samples_frame = self.samples_frame
    
        samples = [samples_frame.iloc[:, i].dropna().to_numpy() for i in range(samples_frame.shape[1])]
        grids = np.meshgrid(*samples, indexing='ij')

        uniform_design_matrix = np.stack(grids, axis = -1).reshape(-1, len(samples))

        return uniform_design_matrix
            
class RandomSampler:
    '''
    docstring
    '''
    def __init__(self, size: list, lower_bounds:list, upper_bounds: list):
        self.samples = size
        self.lower_bounds = lower_bounds
        self.upper_bounds = upper_bounds

        self.random_design_matrix()

    def random_design_matrix(self):
        '''docstring'''

        if not (len(self.lower_bounds) == len(self.upper_bounds) == len(self.samples)):
            raise ValueError("bounds and samples must have equal lengths")

        if np.any(self.upper_bounds <= self.lower_bounds):
            raise ValueError("upper bounds must be greater than lower bounds")

        lower_bounds = np.asarray(self.lower_bounds, dtype=float)
        upper_bounds = np.asarray(self.upper_bounds, dtype=float)
        samples = np.asarray(self.samples, dtype=int)

        random_samples = [np.random.uniform(
            low=lower_bounds[i],
            high=upper_bounds[i],
            size=samples[i]) for i in range(len(samples))]
       
        grids = np.meshgrid(*random_samples, indexing='ij')

        random_matrix = np.stack(grids, axis=-1).reshape(-1, len(samples))

        print(random_matrix)

        return random_matrix

class CartesianGridSampler:
    '''
    docstring
    '''
    def __init__(self, size:list, lower_bounds: list, upper_bounds: list):
        self.samples = size
        self.lower_bounds = lower_bounds
        self.upper_bounds = upper_bounds

        self.cartesian_grid_design_matrix()

    def cartesian_grid_design_matrix(self) -> np.array:
        '''docstring - apparently this is similar to uniform
        sampling but can vary in other places - this might be
        how we do the denser in one place and sparser in the other'''

        if not (len(self.lower_bounds) == len(self.upper_bounds) == len(self.samples)):
            raise ValueError("bounds and samples must have equal lengths")

        if np.any(self.upper_bounds <= self.lower_bounds):
            raise ValueError("upper bounds must be greater than lower bounds")

        samples = np.asarray(self.samples, dtype = int)

        lower_bounds = np.asarray(self.lower_bounds, dtype=float)
        upper_bounds = np.asarray(self.upper_bounds, dtype=float)

        total_comparisons = np.prod(self.samples)
        if total_comparisons > 100000:
            raise ValueError("cartesian grid is too big")

        axes = [np.linspace(lo, hi, n) for lo, hi, n in zip(lower_bounds, upper_bounds, samples)]
        mesh = np.meshgrid(*axes, indexing='ij')
        cartesian_grid_design_matrix = np.stack([m.ravel() for m in mesh],axis=-1)

        print(cartesian_grid_design_matrix)

        return cartesian_grid_design_matrix

class LatinHypercubeSampler:
    '''
    docstring
    '''
    def __init__(self, size: list, lower_bounds: list, upper_bounds: list):
        self.samples = size
        self.lower_bounds = lower_bounds
        self.upper_bounds = upper_bounds

        self.latin_hypercube_design_matrix()

    def latin_hypercube_design_matrix(self) -> np.array:
        '''docstring'''

        if not (len(self.lower_bounds) == len(self.upper_bounds) == len(self.samples)):
            raise ValueError("bounds and samples must have equal lengths")

        if np.any(self.upper_bounds <= self.lower_bounds):
            raise ValueError("upper bounds must be greater than lower bounds")

        samples = np.asarray(self.samples, dtype=int)
        upper_bounds = np.asarray(self.upper_bounds, dtype=float)
        lower_bounds = np.asarray(self.lower_bounds, dtype=float)

        number_of_params = len(self.lower_bounds)
        number_of_samples = np.prod(samples)

        sampler = LatinHypercube(d=number_of_params)
        sample = sampler.random(n=number_of_samples)
        latin_hypercube_design_matrix = qmc.scale(sample, l_bounds=lower_bounds, u_bounds=upper_bounds)

        print(latin_hypercube_design_matrix)

        return latin_hypercube_design_matrix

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


if __name__ == "__main__":
    UniformSampler(size =[4, 2],lower_bounds=[1, 5],upper_bounds=[4, 10])
    RandomSampler(size = [4,6],lower_bounds= [0, 5],upper_bounds= [10, 15])
    CartesianGridSampler(size = [4,6],lower_bounds= [0, 5],upper_bounds= [10, 15])
    LatinHypercubeSampler(size = [4, 6], lower_bounds=[10, 20], upper_bounds=[20,30])