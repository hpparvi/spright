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

from pathlib import Path
from typing import Optional

import astropy.io.fits as pf
from astropy.table import Table
from astropy.time import Time
from matplotlib.pyplot import subplots, setp
from numpy import pi, diag, array, full, linspace, meshgrid, asarray, zeros, argmin, sort, ones, squeeze, isfinite, \
    ndarray, nan, clip, inf, arange, array_split, bincount, flatnonzero
from numpy.random import multivariate_normal, permutation, seed, normal
from pandas import factorize
from scipy.optimize import minimize

from .rdmodel import RadiusDensityModel
from .version import version
from .core import mearth, rearth
from .model import create_radius_mass_map, create_radius_density_map
from .analytical_model import model
from .relationmap import RMRelationMap, RDRelationMap
from .lpf import LPF


class RMEstimator:
    """Estimates a numerical radius-density-mass relation from a sample of planets.

    The estimator models the planet population as a mixture of three components (rocky planets, water worlds, and
    sub-Neptunes) with radius-dependent mixture weights, infers the mixture model parameters from a catalogue of
    planet radius and mass (or density) measurements, and evaluates the posterior predictive distributions as
    numerical radius-density and radius-mass relation maps.

    The standard workflow is to optimize the model parameters globally, sample the parameter posterior using MCMC,
    compute the relation maps, and save the maps into a FITS file that can be read by `RMRelation`.

    Several catalogues can be combined by concatenating their names, radii, and masses (or densities). Measurements
    sharing a planet name are treated as alternative measurements of the same planet, and the planet's likelihood is
    averaged over them. This marginalises over the choice of the catalogue planet by planet without counting any
    planet twice. The names must match exactly, so they need to be normalised before combining catalogues that use
    different naming conventions.

    Attributes
    ----------
    planet_names: ndarray
        Planet names, one for each measurement.
    unique_planet_names: ndarray
        Names of the unique planets in the sample in the order of their first appearance.
    nmeasurements: int
        Number of measurements in the sample.
    nplanets: int
        Number of unique planets in the sample.
    nsamples: int
        Number of samples drawn per planet.
    radius_samples: ndarray
        Planet radius samples in Earth radii with a shape [nsamples, nplanets].
    mass_samples: ndarray
        Planet mass samples in Earth masses with a shape [nsamples, nplanets]. Set to NaN if the estimator was
        initialised with densities rather than masses.
    density_samples: ndarray
        Planet bulk density samples in g/cm^3 with a shape [nsamples, nplanets].
    rdmodel: RadiusDensityModel
        Theoretical radius-density models for rocky planets and water worlds.
    lpf: LPF
        Log posterior function used in the optimization and sampling.
    rdmap: Optional[RDRelationMap]
        Numerical radius-density relation map. Created by `compute_maps`.
    rmmap: Optional[RMRelationMap]
        Numerical radius-mass relation map. Created by `compute_maps`.
    """
    def __init__(self, nsamples: int = 50,
                 names: Optional[ndarray] = None,
                 radii: Optional[tuple[ndarray, ndarray]] = None,
                 masses: Optional[tuple[ndarray, ndarray]] = None,
                 densities: Optional[tuple[ndarray, ndarray]] = None,
                 rock: str = 'z19',
                 water: str = 'z19',
                 seed: Optional[int] = None):
        """
        Parameters
        ----------
        nsamples
            Number of samples to draw from each planet's radius and mass (or density) measurement.
        names
            Planet names. Measurements sharing a name are treated as alternative measurements of the same planet.
        radii
            Planet radii in Earth radii as a tuple of (means, uncertainties) arrays.
        masses
            Planet masses in Earth masses as a tuple of (means, uncertainties) arrays.
        densities
            Planet bulk densities in g/cm^3 as a tuple of (means, uncertainties) arrays.
        rock
            Theoretical radius-density model to use for rocky planets.
        water
            Theoretical radius-density model to use for water-rich planets.
        seed
            Seed for the random number generator used to create the samples.

        Notes
        -----
        Either the masses or the densities need to be given. If both are given, the masses take precedence and the
        densities are ignored.

        The number of samples needs to be at least as large as the largest number of measurements given for a
        single planet.
        """

        self.radius_means: Optional[ndarray] = None
        self.radius_uncertainties: Optional[ndarray] = None
        self.mass_means: Optional[ndarray] = None
        self.mass_uncertainties: Optional[ndarray] = None
        self.density_means: Optional[ndarray] = None
        self.density_uncertainties: Optional[ndarray] = None

        self.radius_samples: Optional[ndarray] = None
        self.mass_samples: Optional[ndarray] = None
        self.density_samples: Optional[ndarray] = None

        self.seed: Optional[int] = seed
        self.unique_planet_names: Optional[ndarray] = None
        self.nmeasurements: int = 0
        self.nplanets: int = 0
        self.nsamples: int = 0
        self._planet_index: Optional[ndarray] = None

        self._init_data(names, radii, masses, densities)
        self._create_samples(nsamples)

        self.rdmodel = RadiusDensityModel(rock, water)
        self.lpf = LPF(self.radius_samples, self.density_samples, self.rdmodel)

        self.rdmap: Optional[RDRelationMap] = None
        self.rmmap: Optional[RMRelationMap] = None

        self._optimization_result: ndarray | None = None
        self._posterior_sample: ndarray | None = None

    def _init_data(self, names: ndarray,
                   radii: tuple[ndarray, ndarray],
                   masses: tuple[ndarray, ndarray],
                   densities: tuple[ndarray, ndarray]):
        """Stores the planet names and the radius and mass (or density) measurements.

        Identifies the unique planets from the planet names, so that the measurements sharing a name can be pooled
        in `_create_samples`.

        Parameters
        ----------
        names
            Planet names, one for each measurement.
        radii
            Planet radii in Earth radii as a tuple of (means, uncertainties) arrays.
        masses
            Planet masses in Earth masses as a tuple of (means, uncertainties) arrays. Can be None if the densities
            are given.
        densities
            Planet bulk densities in g/cm^3 as a tuple of (means, uncertainties) arrays. Used only if the masses are
            not given.
        """
        self.planet_names = names
        self.radius_means, self.radius_uncertainties = radii
        if masses is not None:
            self.mass_means, self.mass_uncertainties = masses
        else:
            self.density_means, self.density_uncertainties = densities
        self._planet_index, self.unique_planet_names = factorize(self.planet_names)
        self.nmeasurements = self.planet_names.size
        self.nplanets = self.unique_planet_names.size

    def _create_samples(self, nsamples: int):
        """Creates the radius, mass, and density samples used in the inference.

        Draws `nsamples` samples per planet from a normal distribution defined by the measurement mean and
        uncertainty, clipping the samples to non-negative values. If the estimator was initialised with masses, the
        densities are computed from the radius and mass samples and the density means and uncertainties are set to
        the sample means and standard deviations. If it was initialised with densities, the mass samples are set to
        NaN.

        If a planet has several measurements, its `nsamples` samples are divided evenly between the measurements.
        The planet's likelihood is the model averaged over its samples, so this averages the likelihood over the
        alternative measurements.

        Parameters
        ----------
        nsamples
            Number of samples to draw per planet.

        Raises
        ------
        ValueError
            If `nsamples` is smaller than the largest number of measurements given for a single planet.
        """
        max_measurements = bincount(self._planet_index).max()
        if nsamples < max_measurements:
            raise ValueError(f"The number of samples ({nsamples}) must be at least as large as the largest number "
                             f"of measurements given for a single planet ({max_measurements}).")

        # Divide the samples of each planet between its measurements
        # -----------------------------------------------------------
        # Each measurement is given a (planet index, sample slice) pair. The measurements are ordered
        # by planet so that the samples are drawn planet by planet.
        blocks = []
        for i in range(self.nplanets):
            measurements = flatnonzero(self._planet_index == i)
            for j, ix in zip(measurements, array_split(arange(nsamples), measurements.size)):
                blocks.append((j, i, slice(ix[0], ix[-1] + 1)))

        def draw(means, uncertainties, samples):
            for j, i, sl in blocks:
                samples[sl, i] = clip(normal(means[j], uncertainties[j], size=sl.stop - sl.start), 0, inf)

        seed(self.seed)
        self.nsamples = nsamples
        self.radius_samples = r = zeros((nsamples, self.nplanets))
        self.mass_samples = m = zeros((nsamples, self.nplanets))
        self.density_samples = zeros((nsamples, self.nplanets))
        draw(self.radius_means, self.radius_uncertainties, self.radius_samples)
        if self.density_means is None:
            draw(self.mass_means, self.mass_uncertainties, self.mass_samples)
            self.density_samples[:] = ((m * mearth) / (4 / 3 * pi * (r * rearth) ** 3))
            self.density_means = zeros(self.nmeasurements)
            self.density_uncertainties = zeros(self.nmeasurements)
            for j, i, sl in blocks:
                self.density_means[j] = self.density_samples[sl, i].mean()
                self.density_uncertainties[j] = self.density_samples[sl, i].std()
        else:
            self.mass_samples[:] = nan
            draw(self.density_means, self.density_uncertainties, self.density_samples)

    def add_lnprior(self, lnprior):
        """Adds an additional log prior to the log posterior function.

        Parameters
        ----------
        lnprior
            A callable that takes an array of parameter vectors and returns their log prior probabilities.
        """
        self.lpf._additional_log_priors.append(lnprior)

    def model(self, rho, radius, pv, components = None):
        """Evaluates the analytical radius-density mixture model.

        Parameters
        ----------
        rho
            Bulk densities to evaluate the model at in g/cm^3.
        radius
            Planet radii to evaluate the model at in Earth radii.
        pv
            Model parameter vector.
        components
            Weights for the three model components. Defaults to equal weights.

        Returns
        -------
        ndarray
            Model probability densities with a shape [3, npt] where the first axis corresponds to the rocky planet,
            water world, and sub-Neptune components.
        """
        return self.lpf.model(rho, radius, pv, ones(3) if components is None else components)

    def optimize(self, niter: int = 500, npop: int = 150):
        """Optimizes the model parameters globally using Differential Evolution.

        Parameters
        ----------
        niter
            Number of Differential Evolution iterations.
        npop
            Size of the parameter vector population.
        """
        self.lpf.optimize_global(niter, npop, plot_convergence=False)
        self._optimization_result = self.lpf.de.minimum_location.copy()

    def sample(self, niter: int = 500, thin: int = 5, repeats: int = 1, population=None):
        """Samples the model parameter posterior using emcee.

        Parameters
        ----------
        niter
            Number of MCMC iterations per repeat.
        thin
            Thinning factor.
        repeats
            Number of times the sampling is repeated, each repeat continuing from the end of the previous one.
        population
            Initial parameter vector population. If None, the population is taken from the end of the previous MCMC
            run if one exists, and from the global optimization otherwise.
        """
        if population is None:
            if self.lpf.sampler is None:
                population = self.lpf.de.population.copy()
            else:
                population = self.lpf.sampler.chain[:, -1, :].copy()
        self.lpf.sample_mcmc(niter, thin, repeats, population.shape[0], population=population, save=False, vectorize=True)

    def posterior_samples(self, burn: int = 0, thin: int = 1):
        """Returns the model parameter posterior samples.

        Parameters
        ----------
        burn
            Number of samples to discard from the beginning of each chain.
        thin
            Thinning factor.

        Returns
        -------
        DataFrame
            Posterior samples with one column per model parameter.
        """
        return self.lpf.posterior_samples(burn, thin)

    def compute_maps(self, nsamples: int = 1500,
                     rres: int = 200, dres: int = 100, pres: int = 100,
                     rlims: tuple[float, float] = (0.5, 6.0),
                     dlims: tuple[float, float] = (0, 12),
                     mlims: tuple[float, float] = (0, 25),
                     rseed: int = 0):
        """Computes the numerical radius-density and radius-mass relation maps.

        Averages the analytical model over a random subset of the parameter posterior samples to create the numerical
        radius-density and radius-mass probability maps, and stores them in `rdmap` and `rmmap`.

        Parameters
        ----------
        nsamples
            Number of posterior samples to average the model over.
        rres
            Radius resolution of the maps.
        dres
            Density resolution of the radius-density map and mass resolution of the radius-mass map.
        pres
            Probability resolution of the inverse CDFs.
        rlims
            Radius limits of the maps in Earth radii.
        dlims
            Density limits of the radius-density map in g/cm^3.
        mlims
            Mass limits of the radius-mass map in Earth masses.
        rseed
            Seed for the random number generator used to choose the posterior samples.
        """
        seed(rseed)
        rd = self.rdmodel
        df = self.lpf.posterior_samples()
        self._posterior_sample = pvs = df.iloc[permutation(df.shape[0])[:nsamples]]
        radii, densities, rdm = create_radius_density_map(pvs.values, rd, dres=dres, rres=rres, dlims=dlims, rlims=rlims)
        radii, masses, rmm = create_radius_mass_map(pvs.values, rd, mres=dres, rres=rres, mlims=mlims, rlims=rlims)
        self.rdmap = RDRelationMap(rdm, radii, densities, pres)
        self.rmmap = RMRelationMap(rmm, radii, masses, pres)

    def save(self, filename: Optional[Path] = None):
        """Saves the relation maps, posterior samples, and the planet catalogue into a FITS file.

        The catalogue contains one row per measurement, so a planet with several measurements is listed several
        times. The catalogue masses are NaN if the estimator was initialised with densities.

        Parameters
        ----------
        filename
            Name of the FITS file to write the relation into. Defaults to 'rdmap.fits'.

        Raises
        ------
        ValueError
            If called before the parameter posterior has been sampled and the maps computed.

        Notes
        -----
        The order of the HDUs is a part of the file format: `RMRelation` reads the posterior samples, the catalogue,
        and the radius-mass-density samples by their HDU index. Adding, removing, or reordering the HDUs here
        requires a matching change in `RMRelation.__init__`.
        """
        if self.lpf.sampler is None or self.rdmap is None:
            raise ValueError("Cannot save before computing the maps")

        rdh = pf.PrimaryHDU(self.rdmap._pmapc)
        rdc = pf.ImageHDU(self.rdmap.xy_cdf, name='rd_cdf')
        rdi = pf.ImageHDU(self.rdmap.xy_icdf, name='rd_icdf')
        drc = pf.ImageHDU(self.rdmap.yx_cdf, name='dr_cdf')
        dri = pf.ImageHDU(self.rdmap.yx_icdf, name='dr_icdf')

        rmr = pf.ImageHDU(self.rmmap._pmapc, name='rmr')
        rmc = pf.ImageHDU(self.rmmap.xy_cdf, name='rm_cdf')
        rmi = pf.ImageHDU(self.rmmap.xy_icdf, name='rm_icdf')
        mrc = pf.ImageHDU(self.rmmap.yx_cdf, name='mr_cdf')
        mri = pf.ImageHDU(self.rmmap.yx_icdf, name='mr_icdf')

        smh = pf.BinTableHDU(Table.from_pandas(self._posterior_sample), name='samples')

        d = self.rdmap.y
        m = self.rmmap.y
        r = self.rdmap.x
        p = self.rdmap.probs

        def set_axes(h, xname, yname, x, y):
            """Writes the WCS keywords describing the two image axes into an HDU header."""
            h.header['CTYPE1'] = yname
            h.header['CRPIX1'] = 1
            h.header['CRVAL1'] = y[0]
            h.header['CDELT1'] = y[1] - y[0]

            h.header['CTYPE2'] = xname
            h.header['CRPIX2'] = 1
            h.header['CRVAL2'] = x[0]
            h.header['CDELT2'] = x[1] - x[0]

        set_axes(rdh, 'radius', 'density', r, d)
        set_axes(rdc, 'radius', 'density', r, d)
        set_axes(rdi, 'radius', 'icdf', r, p)
        set_axes(drc, 'density', 'radius', d, r)
        set_axes(dri, 'density', 'icdf', d, p)

        set_axes(rmr, 'radius', 'mass', r, m)
        set_axes(rmc, 'radius', 'mass', r, m)
        set_axes(rmi, 'radius', 'icdf', r, p)
        set_axes(mrc, 'mass', 'radius', m, r)
        set_axes(mri, 'mass', 'icdf', m, p)

        rdh.header['CREATOR'] = f'Spright v{str(version)} '
        rdh.header['CREATED'] = Time.now().to_value('fits', 'date')

        # Catalog
        # The masses are not known if the estimator was initialised with densities.
        if self.mass_means is None:
            mass_means = mass_uncertainties = full(self.nmeasurements, nan)
        else:
            mass_means, mass_uncertainties = self.mass_means, self.mass_uncertainties
        tbs = Table(data=[self.planet_names.astype(str),
                          self.radius_means.astype('d'), self.radius_uncertainties.astype('d'),
                          asarray(mass_means, 'd'), asarray(mass_uncertainties, 'd'),
                          self.density_means.astype('d'), self.density_uncertainties.astype('d')],
                    names=['name', 'radius', 'radius_e', 'mass', 'mass_e', 'density', 'density_e'],
                    units=[None, 'R_Earth', 'R_Earth', 'M_Earth', 'M_Earth', 'g cm^-3', 'g cm^-3'])
        cat = pf.BinTableHDU(tbs, name='catalog')

        # Radius, mass, and density samples
        tbs = Table(data=[self.radius_samples.ravel(),
                          self.mass_samples.ravel(),
                          self.density_samples.ravel()],
                    names=['radius', 'mass', 'density'],
                    units=['R_Earth', 'M_Earth', 'g cm^-3'])
        rms = pf.BinTableHDU(tbs, name='rmsamples')

        hdul = pf.HDUList([rdh, rdc, rdi, drc, dri, rmr, rmc, rmi, mrc, mri, smh, cat, rms])
        filename = filename or Path('rdmap.fits')
        hdul.writeto(filename, overwrite=True)

    def plot_radius_density(self, pv=None, rhores: int = 200, radres: int = 200, ax=None,
                            max_samples: int = 500, cmap=None, components=None, plot_contours: bool = False,
                            rholim: tuple[float, float] = (0, 15), radlim: tuple[float, float] =(0.5, 5.5)):
        """Plots the radius-density model as a two-dimensional probability map.

        Plots the model averaged over the parameter vectors together with the radius and density measurements the
        relation was inferred from.

        Parameters
        ----------
        pv
            Parameter vector or a population of parameter vectors. If None, the MCMC chain is used if one exists,
            and the global optimization result otherwise.
        rhores
            Density resolution of the plotted map.
        radres
            Radius resolution of the plotted map.
        ax
            Matplotlib axes to plot into. If None, a new figure and axes are created.
        max_samples
            Maximum number of parameter vectors to average the model over.
        cmap
            Matplotlib colormap.
        components
            Weights for the three model components. Defaults to equal weights.
        plot_contours
            Whether to plot the 50% probability contour for each component.
        rholim
            Density limits in g/cm^3.
        radlim
            Radius limits in Earth radii.

        Returns
        -------
        Axes
            Matplotlib axes the model was plotted into.

        Raises
        ------
        ValueError
            If `pv` is None and the model has been neither optimized nor sampled.
        """
        if ax is None:
            fig, ax = subplots()
        else:
            fig = ax.figure

        arho = linspace(*rholim, num=rhores)
        arad = linspace(*radlim, num=radres)
        xrad, xrho = meshgrid(arad, arho)
        if pv is None:
            if self.lpf.sampler is not None:
                pv = self.lpf.sampler.chain[:, :, :].reshape([-1, self.lpf._ndim])
            elif self._optimization_result is not None:
                pv = self._optimization_result
            else:
                raise ValueError('Need to give a parameter vector (population)')

        components = asarray(components) if components is not None else ones(4)
        pdf = zeros((3, rhores, radres))
        rd = self.lpf.rdm

        if pv.ndim == 1:
            pdf[:, :, :] = model(xrho.ravel(), xrad.ravel(), pv, components,
                                 rd._rr0, rd._rdr, rd._rx0, rd._rdx, rd.drocky,
                                 rd._wr0, rd._wdr, rd._wx0, rd._wdx, rd.dwater).reshape(pdf.shape)
        else:
            ns = min(pv.shape[0], max_samples)
            for x in permutation(pv)[:ns]:
                pdf += model(xrho.ravel(), xrad.ravel(), x, components,
                             rd._rr0, rd._rdr, rd._rx0, rd._rdx, rd.drocky,
                             rd._wr0, rd._wdr, rd._wx0, rd._wdx, rd.dwater).reshape(pdf.shape)
            pdf /= ns

        ax.imshow(pdf.mean(0), extent=(radlim[0], radlim[1], rholim[0], rholim[1]), origin='lower', cmap=cmap, aspect='auto')

        if plot_contours:
            quantiles = (0.5,)
            levels = []
            for i in range(3):
                rs = sort(pdf[i, :, :].ravel())
                crs = rs.cumsum()
                levels.append([rs[argmin(abs(crs / crs[-1] - (1.0 - q)))] for q in quantiles])
            for i in range(3):
                ax.contour(pdf[i, :, :], extent=(radlim[0], radlim[1], rholim[0], rholim[1]), levels=levels[i], colors='w')

        ax.errorbar(self.radius_means, self.density_means, xerr=self.radius_uncertainties,
                    yerr=self.density_uncertainties, fmt='ow', alpha=0.5)
        setp(ax, xlabel=r'Radius [R$_\oplus$]', ylabel=r'Density [g/cm$^3$]', ylim=(0, 15))
        if fig is not None:
            fig.tight_layout()
        return ax
