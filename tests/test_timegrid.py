import numpy as np

from src.timegrid import canonical_coordinates, hourly_index, output_token, parse_interval


def test_date_end_includes_23():
    start, end = parse_interval("2020-01-01", "2020-03-31")
    assert len(hourly_index(start, end)) == 2184
    assert output_token(start, end) == "2020_2020"


def test_canonical_grid_is_quarter_degree():
    latitude, longitude = canonical_coordinates(24.0, 24.5, -125.0, -124.5)
    np.testing.assert_array_equal(latitude, [24.0, 24.25, 24.5])
    np.testing.assert_array_equal(longitude, [-125.0, -124.75, -124.5])

