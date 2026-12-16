"""
This python files was used to validate the wavefront of the Optiland package by comparing it to the Angular Spectrum Method (ASM).
Testfunctions were written for the private github repo:https://github.com/m-bronkhorst/optiland_clone.
"""

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import griddata
from typing import TypedDict

import optiland.backend as be
from optiland import optic, wavefront
from optiland.materials import IdealMaterial
from optiland.utils import resolve_fields
from optiland.analysis import SpotDiagram

import utils.plot_figures as util_fig
from params_module import InputParams

from openwfs.utilities.patterns import coordinate_range
from private_openwfs.utilities.aberration_correction import (
    cover_slip_aberration_phase_pattern,
)

plt.rcParams.update({"font.size": 14})

# set backend
BACKEND = "numpy"  # "torch"or "numpy"
HARDWARE = "cpu"  # "cpu" or "cuda"
be.set_backend(BACKEND)
if BACKEND == "torch":
    be.grad_mode.enable()
    be.set_device(HARDWARE)

be.set_precision("float64")


class OPDData(TypedDict):
    """Per-field OPD sample grid: pupil coordinates and wavefront error."""

    x: NDArray
    y: NDArray
    z: NDArray


def create_optical_system(params: InputParams = InputParams()):
    """ "
    Create an optical system with a perfect lens and a coverslip. The coverslip thickness and index of refraction can be different than expected,
    with aberrations as a result. The setup is as follows: point source, immersion medium, coverslip, sample. The medium in which the sample is
    immersed is assumed to be the same as the immersion medium.

    The coverslip is always positioned halfway the focal distance of the optical system.
    """
    # Extract parameters from the InputParams dataclass
    wavelength = params.wavelength
    immersion_IOR = params.immersion_IOR
    f = params.objective_f
    coverslip_thickness = params.coverslip_thickness
    coverslip_IOR = params.coverslip_IOR

    # Assert that the cover slip thickness < f
    assert (
        coverslip_thickness < f
    ), "Cover slip thickness must be less than the focal length of the objective lens."

    system = optic.Optic()

    # Initialize light parameters
    system.wavelengths.add(wavelength)
    system.fields.set_type(field_type="object_height")
    system.fields.add(y=0)

    system.set_aperture(
        # aperture_type="objectNA",
        # value=params.objective_NA,
        aperture_type="float_by_stop_size",
        value=2 * f * params.objective_NA,
    )  # Set the aperture to the entrance pupil diameter

    # Build the optical setup with surfaces
    system.surfaces.add(
        index=0,
        radius=be.inf,
        thickness=(f - coverslip_thickness) / 2,
        material=IdealMaterial(n=immersion_IOR),
    )  # Starting point in medium

    system.surfaces.add(
        index=1,
        radius=be.inf,
        thickness=coverslip_thickness,
        material=IdealMaterial(n=coverslip_IOR),
    )  # Medium to cover slip

    system.surfaces.add(
        index=2,
        radius=be.inf,
        thickness=(f - coverslip_thickness) / 2,
        material=IdealMaterial(n=immersion_IOR),
    )  # Cover slip to medium

    system.surfaces.add(
        index=3,
        surface_type="abbe_lens",
        f=f,
        thickness=f,
        material=IdealMaterial(n=immersion_IOR),
    )  # Objective lens

    # Screen surface at the BFP
    system.surfaces.add(
        index=4,
        radius=be.inf,
        material=IdealMaterial(n=immersion_IOR),
        thickness=0,
        is_stop=True,
        surface_type="standard",
    )
    system.surfaces.add(index=5, radius=be.inf, material=IdealMaterial(n=immersion_IOR))

    # Set semi-aperture to the surface that forms the aperture stop
    system.surfaces.surfaces[4].set_semi_aperture(r_max=f * params.objective_NA)

    return system


def generate_opd_map_corrected(
    opd_object: wavefront.OPD, params: InputParams, num_points: int
):
    """
    Generate a OPD map from the given OPD object, based on the `generate_opd_map()` function from Optiland.

    Interpolation is used to determine the OPD values at the intended pupil coordinates based on the
    actual ray coordinates. This is necessary because sometimes the rays do not hit the intended pupil coordinates.

    Parameters
    ----------
    opd_object:
        The OPD object from which to generate the OPD map.
    params:
        The input parameters for the optical system.
    num_points:
        The number of points in the pupil grid.

    Returns
    -------
    new_opd:
        A dictionary containing the pupil coordinates and the interpolated OPD values.
    """
    opd_data = opd_object.get_data(field=opd_object.fields[0], wl=params.wavelength)

    # Extract the pupil coordinates from the OPD data
    x = be.to_numpy(opd_data.pupil_x)
    y = be.to_numpy(opd_data.pupil_y)
    z = be.to_numpy(opd_data.opd)
    intensity = be.to_numpy(opd_data.intensity)

    # Using the actual pupil coordinates, normalize to [-1,1] for interpolation
    x = x / be.nanmax(np.abs(x))
    y = y / be.nanmax(np.abs(y))

    mask = intensity > 0
    x = x[mask]
    y = y[mask]
    z = z[mask]

    # Original version
    x_interp, y_interp = np.meshgrid(
        np.linspace(-1, 1, num_points),
        np.linspace(-1, 1, num_points),
    )

    points = np.column_stack((x.flatten(), y.flatten()))
    values = z.flatten()

    z_interp = griddata(points, values, (x_interp, y_interp), method="cubic")

    new_opd = OPDData(x=x_interp, y=y_interp, z=z_interp)

    return new_opd


def create_phase_optiland(
    optical_setup: optic.Optic, params: InputParams, num_points: int
):
    """
    Create a phase map from the given optical setup and input parameters.

    Parameters
    ----------
    optical_setup:
        The optical setup for which to create the phase map.
    params:
        The input parameters for the optical system.
    num_points:
        The number of points in the pupil grid.

    Returns
    -------
    setup_phase_map:
        The phase map of the optical system, in radians.
    pupil_x:
        The x-coordinates of the pupil, in mm.
    pupil_mask:
        A mask indicating the valid points in the pupil.
    """
    # Determine the input field
    field = resolve_fields(optical_setup, "all")

    # Compute the OPD using the wavefront modulel
    setup_opd = wavefront.OPD(
        optical_setup,
        field=field[0].coord,  # Assuming a single source
        wavelength=params.wavelength,
        afocal=True,
        distribution="uniform",
        num_rays=num_points,
    )

    # Generate the OPD map of the pupil x, y coordinates
    setup_opd_map = generate_opd_map_corrected(setup_opd, params, num_points)
    pupil_x = setup_opd_map["x"]

    # Remove NaN values from OPD map
    pupil_mask = np.isfinite(setup_opd_map["z"])
    setup_phase_mask = np.where(pupil_mask, setup_opd_map["z"], 0.0)

    # Convert the OPD to phase in radians
    setup_phase_map = -2 * np.pi * setup_phase_mask

    return setup_phase_map, pupil_x, pupil_mask


def create_phase_ASM(pupil_mask: np.ndarray, params: InputParams, num_points: int):
    """
    Generate the phase map using the Angular Spectrum Method (ASM) for a setup with aberrating coverslip.

    Parameters
    ----------
    pupil_mask:
        A mask indicating the valid points in the pupil.
    params:
        The input parameters for the optical system.
    num_points:
        The number of points in the pupil grid.

    Returns
    -------
    ASM_phase_map:
        The phase map of the optical system, in radians.
    center_index:
        The index of the center of the pupil grid.
    """
    # Add a correction such that the ASM coords of the pupil are the same for the pupil coords of optiland
    range = 2
    coord_extent = range / (num_points - 1)
    ASM_extent = range + coord_extent

    # Generate the phase map using the Angular Spectrum Method (ASM) with the cover slip aberration correction
    ASM_phase = cover_slip_aberration_phase_pattern(
        pupil_shape=(num_points, num_points),
        pupil_extent=ASM_extent,
        numerical_aperture=params.objective_NA,
        wavelength=params.wavelength * u.um,
        expected_index=params.coverslip_IOR,
        expected_plate_thickness=0.0 * u.mm,
        aberration_index=params.coverslip_IOR,
        aberration_thickness=params.coverslip_thickness * u.mm,
        refractive_index_medium=params.immersion_IOR,
    )

    # Apply the same mask as the Optiland phase map
    ASM_phase_map = np.where(pupil_mask, ASM_phase, 0.0)

    # Subtract offset from phase map if present
    center_index = int(num_points / 2)
    if be.sum(ASM_phase_map) != 0:
        center_ASM_phase = ASM_phase_map[center_index, center_index]
        ASM_phase_map[np.isfinite(ASM_phase_map) & (ASM_phase_map != 0)] = (
            ASM_phase_map[np.isfinite(ASM_phase_map) & (ASM_phase_map != 0)]
            - center_ASM_phase
        )

    return ASM_phase_map, center_index


def OPD_abbe_lens(params: InputParams, num_points: int = 129):
    """
    Generates the wavefront for an optical setup with a perfect lens and a coverslip.
    The coverslip thickness and index of refraction can be different than expected, with aberrations as a result.

    The setup is as follows: point source, immersion medium, coverslip, sample. The coverslip is always positioned halfway the focal distance of the optical system.

    The wavefront is computed using the Optiland package and compared to the Angular Spectrum Method (ASM) for validation. The function returns the phase sections and maps for both methods, as well as the pupil coordinates.
    """
    # Create an optical system with a coverslip
    optical_setup = create_optical_system(params=params)

    # Set ray aimer
    optical_setup.ray_tracer.set_aiming(mode="robust", max_iter=20, tol=1e-9)

    # Determine the phase map, its pupil coordinates, and the pupil mask using Optiland
    setup_phase_map, pupil_x, pupil_mask = create_phase_optiland(
        optical_setup, params, num_points
    )

    # Determine the phase map using the Angular Spectrum Method (ASM)
    ASM_phase_map, center_index = create_phase_ASM(pupil_mask, params, num_points)

    # Take the cross-sections of the phase maps along x at the center of the pupil
    pupil_x = pupil_x[center_index, :]
    setup_phase_section = setup_phase_map[center_index, :]
    ASM_phase_section = ASM_phase_map[center_index, :]

    return (
        setup_phase_section,
        ASM_phase_section,
        pupil_x,
        setup_phase_map,
        ASM_phase_map,
    )


def aperture_versus_coverslip(
    params: InputParams, coverslip_thickness_range: np.ndarray, num_points: int = 129
):
    # Initialize arrays to store the maximum and minimum x coordinates of the rays
    max_x = np.zeros(len(coverslip_thickness_range))
    max_y = np.zeros(len(coverslip_thickness_range))

    # Determine pupil grid to aim at
    range = 2
    coord_extent = range / (num_points - 1)
    pupil_extent = range + coord_extent
    pupil_grid = coordinate_range(num_points, extent=pupil_extent)
    pupil_x = pupil_grid[0].T

    # Go through the cover slip thickness values
    for i, thickness in enumerate(coverslip_thickness_range):
        # Create an optical system with a coverslip
        params.coverslip_thickness = thickness
        optical_setup = create_optical_system(params=params)

        # Set ray aimer
        optical_setup.ray_tracer.set_aiming(mode="robust", max_iter=20, tol=1e-9)

        # Determine the input field
        field = resolve_fields(optical_setup, "all")

        rays = optical_setup.trace_generic(
            Hx=field[0].coord[0],
            Hy=field[0].coord[1],
            wavelength=params.wavelength,
            Px=pupil_x[0],
            Py=pupil_x[0],
        )

        max_x[i] = np.nanmax(rays.x)
        max_y[i] = np.nanmax(rays.y)

    plt.plot(coverslip_thickness_range, max_y, "r-", label="Max y coordinate")
    plt.plot(coverslip_thickness_range, max_x, "k--", label="Max x coordinate")
    plt.title("Aperture vs Coverslip Thickness")
    plt.xlabel("Coverslip Thickness (mm)")
    plt.ylabel(r"Max coordinate value (mm)")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    # Initialize input parameters
    params = InputParams()
    params.wavelength = 800e-3  # Wavelength in micrometers
    params.magnification = 1
    params.immersion_IOR = 1.334  # Index of refraction of the immersion medium (water)
    params.objective_NA = 0.8
    params.objective_f = 2  # Focal length of the objective lens in millimeters, took the LUPLAPO25XS working distance
    params.coverslip_thickness = 0.50  # Thickness of the coverslip in millimeters
    params.coverslip_IOR = 1.515  # Index of refraction of the coverslip

    num_points = 129  # Number of points in the pupil grid (must be odd)

    # _, _, _, _ = OPD_abbe_lens(params=params, num_points=num_points)

    # aperture_versus_coverslip(
    #     params, coverslip_thickness_range=be.linspace(0.0, 0.5, 20)
    # )

    # Functions to gneerate figures for varying coverslip thickness and IOR
    util_fig.compare_phase_coverslips_thickness(
        params=params,
        num_points=num_points,
        coverslip_thickness_range=be.linspace(0.0, 0.5, 5),
        use_relative_diff=False,
        save_fig=False,
    )
    util_fig.compare_phase_coverslips_IOR(
        params=params,
        num_points=num_points,
        IOR_difference_range=be.linspace(-0.5, 0.5, 5),
        save_fig=False,
    )
    util_fig.compare_RMSE_coverslips_thickness(
        params=params,
        num_points=num_points,
        coverslip_thickness_range=be.linspace(0.0, 0.5, 20),
        save_fig=False,
    )
    util_fig.compare_RMSE_coverslips_IOR(
        params=params,
        num_points=num_points,
        IOR_difference_range=be.linspace(-0.5, 0.5, 20),
        save_fig=False,
    )
    # util_fig.compare_RMSE_thickness_IOR_colorplot(
    #     params=params,
    #     num_points=num_points,
    #     coverslip_thickness_range=be.linspace(0.0, 0.2, 20),
    #     IOR_difference_range=be.linspace(-0.5, 0.5, 20),
    #     save_fig=True,
    # )
