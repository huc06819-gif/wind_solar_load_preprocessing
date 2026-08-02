import numpy as np
from scipy import sparse


def test_county_to_grid_sparse_allocation_conserves_load():
    weights = sparse.csr_matrix(
        np.asarray([[0.25, 0.0], [0.75, 0.4], [0.0, 0.6]], dtype=float)
    )
    county_load = np.asarray([[100.0, 50.0], [80.0, 20.0]])
    grid = weights.dot(county_load.T).T
    np.testing.assert_allclose(grid.sum(axis=1), county_load.sum(axis=1))

