#  Spright
#  Copyright (C) 2022-2026 Hannu Parviainen.
#
#  This program is free software: you can redistribute it and/or modify
#  it under the terms of the GNU General Public License as published by
#  the Free Software Foundation, either version 3 of the License, or
#  (at your option) any later version.
#
#  This program is distributed in the hope that it will be useful,
#  but WITHOUT ANY WARRANTY; without even the implied warranty of
#  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#  GNU General Public License for more details.
#
#  You should have received a copy of the GNU General Public License
#  along with this program.  If not, see <https://www.gnu.org/licenses/>.

import pytest
import pandas
from numpy import ndarray
from spright.distribution import Distribution
from spright.rmrelation import RMRelation


def test_rmrelation_initialization_with_default_fname():
    """
    Test initializing RMRelation with default provided fname.
    """
    rmrelation = RMRelation()
    assert rmrelation.rdmap is not None
    assert rmrelation.rmmap is not None
    assert isinstance(rmrelation.posterior_samples, pandas.DataFrame)
    assert isinstance(rmrelation.catalog, pandas.DataFrame)
    assert isinstance(rmrelation.rdsamples, pandas.DataFrame)


def test_rmrelation_sample_invalid_quantity():
    """
    Test that RMRelation.sample method raises ValueError for invalid quantity.
    """
    rmrelation = RMRelation()
    with pytest.raises(ValueError):
        rmrelation.sample(quantity="invalid_quantity")


def test_rmrelation_predict_density():
    """
    Test the predict_density method of RMRelation.
    """
    rmrelation = RMRelation()
    distribution = rmrelation.predict_density(radius=(1.0, 0.1), nsamples=1000)
    assert isinstance(distribution, Distribution)
    assert distribution.quantity == "density"
    assert isinstance(distribution.samples, ndarray)


def test_rmrelation_predict_mass():
    """
    Test the predict_mass method of RMRelation.
    """
    rmrelation = RMRelation()
    distribution = rmrelation.predict_mass(radius=(1.0, 0.1), nsamples=1000)
    assert isinstance(distribution, Distribution)
    assert distribution.quantity == "mass"
    assert isinstance(distribution.samples, ndarray)


def test_rmrelation_predict_radius():
    """
    Test the predict_radius method of RMRelation.
    """
    rmrelation = RMRelation()
    distribution = rmrelation.predict_radius(mass=(1.0, 0.1), nsamples=1000)
    assert isinstance(distribution, Distribution)
    assert distribution.quantity == "radius"
    assert isinstance(distribution.samples, ndarray)


def test_rmrelation_sample_valid_quantity():
    """
    Test that RMRelation.sample method works correctly for a valid quantity.
    """
    rmrelation = RMRelation()
    distribution = rmrelation.sample(quantity="density", radius=(1.0, 0.1), nsamples=1000)
    assert isinstance(distribution, Distribution)
    assert distribution.quantity == "density"


def test_rmrelation_sample_rv_without_eccentricity():
    """
    Test that the RV semi-amplitude can be sampled without giving the eccentricity.
    """
    rmrelation = RMRelation()
    for q in ('k', 'rv'):
        d = rmrelation.sample(q, radius=(1.8, 0.1), period=2.2, mstar=0.5, nsamples=500)
        assert d.quantity == 'k'
        assert d.size > 0
    d = rmrelation.predict_rv_semi_amplitude((1.8, 0.1), 2.2, 0.5, eccentricity=None, nsamples=500)
    assert d.size > 0
