"""
This python files was used to validate the wavefront of the Optiland package by comparing it to the Angular Spectrum Method (ASM).
Testfunctions were written for the private github repo:https://github.com/m-bronkhorst/optiland_clone.
"""

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
import optiland.backend as be
from optiland import optic, wavefront
from optiland.materials import IdealMaterial
from optiland.utils import resolve_fields
from optiland.analysis import SpotDiagram
import utils.plot_figures as util_fig
from openwfs.utilities.patterns import coordinate_range
from params_module import InputParams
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


def create_optical_system(params: InputParams = InputParams()):
    """ "
    Generate a phase pattern for a 4f system with a coverslip. The coverslip thickness and index of refraction can be different than expected,
    with aberrations as a result. The setup is as follows: 4f system, immersion medium, coverslip, sample. The medium in which the sample is
    immersed is assumed to be the same as the immersion medium.

    The coverslip is always positioned halfway the focal distance of the 4f system.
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
        aperture_type="objectNA",
        value=params.objective_NA,
        # aperture_type="float_by_stop_size",
        # value=2 * f * params.objective_NA,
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

    return system


def OPD_abbe_lens(params: InputParams, num_points: int = 129):
    # Create an optical system with a coverslip
    optical_setup = create_optical_system(params=params)

    # Set ray aimer
    optical_setup.ray_tracer.set_aiming(mode="robust", max_iter=20, tol=1e-9)
    # optical_setup.draw(num_rays=9)

    # Determine the input field
    field = resolve_fields(optical_setup, "all")

    # SpotDiagram(
    #     optical_setup, distribution="uniform", num_rings=15, coordinates="global"
    # ).view()

    # Compute the OPD using the wavefront module
    setup_opd = wavefront.OPD(
        optical_setup,
        field=field[0].coord,  # Assuming a single source
        wavelength=params.wavelength,
        afocal=True,
        distribution="uniform",
        num_rays=num_points,
    )
    setup_opd = setup_opd.generate_opd_map(num_points=num_points)
    print(
        f"Maximum OPD value: {np.nanmax(setup_opd['z'])}, minimum OPD value: {np.nanmin(setup_opd['z'])}"
    )

    # Remove NaN values from OPD map
    pupil_mask = np.isfinite(setup_opd["z"])
    setup_phase_mask = np.where(pupil_mask, setup_opd["z"], 0.0)
    setup_phase_map = -2 * np.pi * setup_phase_mask
    pupil_x = setup_opd["x"]

    # Check position of the back focal plane and last surface
    back_focal_plane_loc = optical_setup.surfaces.surfaces[-1].z
    back_focal_plane_loc = back_focal_plane_loc[0]
    entrance_pupil_loc = optical_setup.paraxial.entrance_pupil_point_gcs()
    entrance_pupil_loc = entrance_pupil_loc[-1][0]

    # Add a correction such that the ASM coords of the pupil are the same for the pupil coords of optiland
    range = 2
    coord_extent = range / (num_points - 1)
    ASM_extent = range + coord_extent
    ASM_grid = coordinate_range(num_points, extent=ASM_extent)
    ASM_pupil_x = ASM_grid[0].T

    # plt.figure(figsize=(5, 5))
    # plt.plot(be.linspace(0, 1, len(pupil_x[0])), pupil_x[0], ".-", label="Optiland")
    # plt.plot(be.linspace(0, 1, len(ASM_pupil_x[0])), ASM_pupil_x[0], ".-", label="ASM")
    # plt.xlabel("Index (-)")
    # plt.ylabel(r"$x$ coordinates (m)")
    # plt.legend()
    # plt.grid()
    # plt.title("Difference between pupil x \n coordinates of Optiland and ASM")
    # plt.show()

    rays = optical_setup.trace_generic(
        Hx=field[0].coord[0],
        Hy=field[0].coord[1],
        wavelength=params.wavelength,
        Px=ASM_pupil_x[0],
        Py=ASM_pupil_x[0],
    )
    print(
        f"Rays x coordinates after tracing: {rays.x}, \n with max: {np.nanmax(rays.x)}, min: {np.nanmin(rays.x)}"
    )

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

    ASM_phase_map = np.where(pupil_mask, ASM_phase, 0.0)

    # Subtract offset from pupil if present
    if be.sum(ASM_phase_map) != 0:
        center_ASM_phase = ASM_phase_map[int((num_points / 2)), int((num_points / 2))]
        ASM_phase_map[np.isfinite(ASM_phase_map) & (ASM_phase_map != 0)] = (
            ASM_phase_map[np.isfinite(ASM_phase_map) & (ASM_phase_map != 0)]
            - center_ASM_phase
        )

    # Plot figure
    vals = np.concatenate(
        [
            ASM_phase_map[np.isfinite(ASM_phase_map)],
            setup_phase_map[np.isfinite(setup_phase_map)],
        ]
    )
    vmin, vmax = float(vals.min()), float(vals.max())
    if vmax - vmin < 1e-12:
        vmin, vmax = vmin - 1e-3, vmax + 1e-3

    # fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    # asm_plot = axes[0].imshow(
    #     ASM_phase_map,
    #     cmap="viridis",
    #     origin="lower",
    #     extent=(-1, 1, -1, 1),
    #     vmin=vmin,
    #     vmax=vmax,
    # )
    # axes[0].set_title("ASM wavefront")
    # axes[0].set_xlabel("Pupil x (-)")
    # axes[0].set_ylabel("Pupil y (-)")

    # axes[1].imshow(
    #     setup_phase_map,
    #     cmap="viridis",
    #     origin="lower",
    #     extent=(-1, 1, -1, 1),
    #     vmin=vmin,
    #     vmax=vmax,
    # )
    # fig.subplots_adjust(right=0.88)
    # cbar_ax = fig.add_axes([0.91, 0.15, 0.02, 0.7])
    # cbar = fig.colorbar(asm_plot, cax=cbar_ax)
    # cbar.set_label(r"$\varphi$ (rad)")
    # axes[1].set_title("Optiland wavefront")
    # axes[1].set_xlabel("Pupil x (-)")
    # plt.show()

    # Take cross-section along the center of the phase patterns
    center_index = int(num_points / 2 + 1)
    setup_phase_section = setup_phase_map[center_index, :]
    ASM_phase_section = ASM_phase_map[center_index, :]
    pupil_x = pupil_x[center_index, :]

    # Check smallest non-zero values to see if there is an offset
    setup_nonzero = np.abs(
        setup_phase_section[
            np.isfinite(setup_phase_section) & (setup_phase_section != 0)
        ]
    )
    ASM_nonzero = np.abs(
        ASM_phase_section[np.isfinite(ASM_phase_section) & (ASM_phase_section != 0)]
    )
    print(
        "Smallest non-zero setup_phase_section value:",
        setup_nonzero.min() if setup_nonzero.size else None,
    )
    print(
        "Smallest non-zero ASM_phase_section value:",
        ASM_nonzero.min() if ASM_nonzero.size else None,
    )

    # For debugging purposes, visualize the cross-section of the phase patterns from both methods
    colors = ["#FF9D64", "#000000"]
    plt.figure(figsize=(5, 5))
    # plt.plot(
    #     pupil_x,
    #     ASM_phase_section,
    #     "-",
    #     linewidth=2.0,
    #     label=r"$\varphi_{\text{ASM}}$",
    #     color=colors[0],
    # )
    # plt.plot(
    #     pupil_x,
    #     setup_phase_section,
    #     ":",
    #     label=r"$\varphi_{\text{optiland}}$",
    #     color=colors[1],
    # )
    plt.plot(
        pupil_x,
        setup_phase_section - ASM_phase_section,
        label=r"$\varphi_{\text{optiland}}$ - $\varphi_{\text{ASM}}$",
        color="blue",
    )
    plt.title(
        f"Phase patterns for {params.coverslip_thickness:.2f} mm \n aberration coverslip thickness"
    )
    plt.legend()
    plt.xlabel("Pupil x (-)")
    plt.ylabel(r"$\varphi$ (rad)")
    plt.show()

    return setup_phase_section, ASM_phase_section, pupil_x, setup_phase_map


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

    _, _, _, _ = OPD_abbe_lens(params=params, num_points=num_points)

    # aperture_versus_coverslip(
    #     params, coverslip_thickness_range=be.linspace(0.0, 0.5, 20)
    # )

    # Functions to gneerate figures for varying coverslip thickness and IOR
    # util_fig.compare_phase_coverslips_thickness(
    #     params=params,
    #     num_points=num_points,
    #     coverslip_thickness_range=be.linspace(0.0, 0.5, 5),
    #     use_relative_diff=False,
    #     save_fig=True,
    # )
    # util_fig.compare_phase_coverslips_IOR(
    #     params=params,
    #     num_points=num_points,
    #     IOR_difference_range=be.linspace(-0.5, 0.5, 5),
    #     save_fig=True,
    # )
    # util_fig.compare_RMSE_coverslips_thickness(
    #     params=params,
    #     num_points=num_points,
    #     coverslip_thickness_range=be.linspace(0.0, 0.5, 20),
    #     save_fig=False,
    # )
    # util_fig.compare_RMSE_coverslips_IOR(
    #     params=params,
    #     num_points=num_points,
    #     IOR_difference_range=be.linspace(-0.5, 0.5, 20),
    #     save_fig=False,
    # )
    # util_fig.compare_RMSE_thickness_IOR_colorplot(
    #     params=params,
    #     num_points=num_points,
    #     coverslip_thickness_range=be.linspace(0.0, 0.2, 50),
    #     IOR_difference_range=be.linspace(-0.5, 0.5, 50),
    #     save_fig=True,
    # )
    # from optiland.optic import Optic

    # class CookeTriplet(Optic):
    #     def __init__(self):
    #         super().__init__()

    #         self.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
    #         self.surfaces.add(
    #             index=1, radius=22.01359, thickness=3.25896, material="SK16"
    #         )
    #         self.surfaces.add(index=2, radius=-435.76044, thickness=6.00755)
    #         self.surfaces.add(
    #             index=3, radius=-22.21328, thickness=0.99997, material=("F2", "schott")
    #         )
    #         self.surfaces.add(index=4, radius=20.29192, thickness=4.75041, is_stop=True)
    #         self.surfaces.add(
    #             index=5, radius=79.68360, thickness=2.95208, material="SK16"
    #         )
    #         self.surfaces.add(index=6, radius=-18.39533, thickness=42.20778)
    #         self.surfaces.add(index=7)

    #         self.set_aperture(aperture_type="float_by_stop_size", value=7.6)

    #         self.fields.set_type(field_type="angle")
    #         self.fields.add(y=0)
    #         self.fields.add(y=14)
    #         self.fields.add(y=20)

    #         self.wavelengths.add(value=0.48)
    #         self.wavelengths.add(value=0.55, is_primary=True)
    #         self.wavelengths.add(value=0.65)

    # lens = CookeTriplet()
    # lens.draw()
