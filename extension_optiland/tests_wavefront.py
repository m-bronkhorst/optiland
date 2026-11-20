"""
This python files was used to validate the wavefront of the Optiland package by comparing it to the Angular Spectrum Method (ASM).
Testfunctions were written for the private github repo:https://github.com/m-bronkhorst/optiland_clone.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
from datetime import datetime
from pathlib import Path
import optiland.backend as be
from optiland.utils import resolve_fields
from optiland import analysis, optic, psf, wavefront
from optiland.materials import IdealMaterial
from optiland.distribution import BaseDistribution
from params_module import InputParams
from private_openwfs.utilities.aberration_correction import cover_slip_aberration_phase_pattern, radial_pca_aberration_correction
from openwfs.utilities.patterns import coordinate_range
from openwfs.utilities.patterns import disk, propagation
import astropy.units as u

from line_profiler import profile

plt.rcParams.update({"font.size": 14})

# set backend
BACKEND = "numpy"  # "torch"or "numpy"
HARDWARE = "cpu"  # "cpu" or "cuda"
be.set_backend(BACKEND)
if BACKEND == "torch":
    be.grad_mode.enable()
    be.set_device(HARDWARE)

be.set_precision("float64")

def _compute_objective_diameter(params: InputParams) -> float:
    """
    Compute the diameter of the objective lens based on its numerical aperture (NA),
    focal length, and the index of refraction of the medium.

    Parameters:
    - objective_NA: Numerical aperture of the objective lens.
    - objective_f: Focal length of the objective lens in millimeters.
    - immersion_IOR: Index of refraction of the immersion medium (e.g., water).

    Returns:
    - Diameter of the objective lens in millimeters.
    """

    assert (
        params.objective_NA <= params.immersion_IOR
    ), f"Objective NA must be less than or equal to the immersion medium's index of refraction. Current values: objective_NA = {params.objective_NA}, immersion_IOR = { params.immersion_IOR}"

    return (
        2
        * params.objective_f
        * be.tan(be.arcsin(params.objective_NA / params.immersion_IOR))
    )

def create_optical_system(params: InputParams = InputParams()):
    """"
    Generate a phase pattern for a 4f system with a coverslip. The coverslip thickness and index of refraction can be different than expected,
    with aberrations as a result. The setup is as follows: 4f system, immersion medium, coverslip, sample. The medium in which the sample is 
    immersed is assumed to be the same as the immersion medium.

    The coverslip is always positioned halfway the focal distance of the 4f system.
    """
    # Extract parameters from the InputParams dataclass
    magnification = params.magnification
    wavelength = params.wavelength
    immersion_IOR = params.immersion_IOR
    f_objective = params.objective_f
    coverslip_thickness = params.coverslip_thickness
    coverslip_IOR = params.coverslip_IOR

    # Scale the focal lengths of the lenses based on the magnification
    f1 = f_objective / magnification

    # TODO: assert that the cover slip thickness < f1
    system = optic.Optic()

    # Initialize light parameters
    system.wavelengths.add(wavelength)
    system.fields.set_type(field_type="object_height")
    system.fields.add(y=0)

    system.set_aperture(
        aperture_type="EPD",
        value= 2 * f1 * params.objective_NA,  # Since f1 is scaled with 1/magnification, the aperture should also be scaled accordingly
    )  # Set the aperture to the entrance pupil diameter

    # Build the optical setup with surfaces
    system.surfaces.add(
        index=0,
        radius=be.inf,
        surface_type="plane",
        thickness=(f1 - coverslip_thickness) / 2,
        material=IdealMaterial(n=immersion_IOR),
    )  # Starting point in medium

    system.surfaces.add(
        index=1,
        radius=be.inf,
        surface_type="plane",
        thickness=coverslip_thickness,
        material=IdealMaterial(n=coverslip_IOR),
    )  # Medium to cover slip

    system.surfaces.add(
        index=2,
        radius=be.inf,
        surface_type="plane",
        thickness=(f1 - coverslip_thickness) / 2,
        material=IdealMaterial(n=immersion_IOR),
    )  # Cover slip to medium

    system.surfaces.add(
        index=3,
        # radius=be.inf,
        surface_type="abbe_lens",
        f=f1,
        thickness=f1,
        material=IdealMaterial(n=immersion_IOR),
    )  # Objective lens

    # Screen surface at the BFP
    system.surfaces.add(index=4, radius=be.inf, material=IdealMaterial(n=immersion_IOR), thickness=0, is_stop=True)
    system.surfaces.add(index=5, radius=be.inf, material=IdealMaterial(n=immersion_IOR))

    return system

def OPD_abbe_lens(params: InputParams, num_points: int = 129):
    # Create an optical system with a coverslip
    optical_setup = create_optical_system(params=params)

    # Set ray aimer
    optical_setup.ray_tracer.set_aiming(mode="robust", max_iter=50, tol=1e-9)

    # Determine the input field
    field = resolve_fields(optical_setup, "all")
    field = field[0].coord

    # Compute the OPD using the wavefront module
    setup_opd = wavefront.OPD(optical_setup, field=(field[0], field[1]), wavelength=params.wavelength, afocal=True, distribution="uniform", num_rays=num_points)
    setup_opd = setup_opd.generate_opd_map(num_points=num_points)

    # Remove NaN values from OPD map
    pupil_mask = np.isfinite(setup_opd["z"])
    setup_phase_mask = np.where(pupil_mask, setup_opd["z"], 0.0)
    setup_phase_map = - 2 * np.pi * setup_phase_mask
    pupil_x = setup_opd["x"]

    # Check position of the back focal plane and last surface
    back_focal_plane_loc = optical_setup.surfaces.surfaces[-1].z
    back_focal_plane_loc = back_focal_plane_loc[0]
    entrance_pupil_loc = optical_setup.paraxial.entrance_pupil_point_gcs()
    entrance_pupil_loc = entrance_pupil_loc[-1][0]
    print(f"BFP z-position: {back_focal_plane_loc}, entrance pupil z-position: {entrance_pupil_loc} mm")
    print(f"Distance between back focal plane and entrance pupil: {back_focal_plane_loc - entrance_pupil_loc} mm")
    print(f" Distance betwen BFP and lens: {back_focal_plane_loc - optical_setup.surfaces.surfaces[-3].z} mm, focal length: {params.objective_f} mm")

    # Add a correction such that the coords of the pupil are the same for the pupil coords of optiland
    coord_extent = 0 #2 / (num_points - 1)

    ASM_grid = coordinate_range(num_points, extent=2+coord_extent)
    ASM_pupil_x = ASM_grid[0].T
    print(f"Number of non-zero differences in the pupil x coordinates: {np.sum(pupil_x[0] - ASM_pupil_x[0] != 0 )}")
    
    plt.figure(figsize=(5, 5))
    plt.plot(pupil_x[0] - ASM_pupil_x[0], ".-")
    plt.xlabel("Index (-)")
    plt.ylabel(r"$x_{\text{optiland}}$ - $x_{\text{ASM}}$ (m)")
    plt.title("Difference between pupil x \n coordinates of Optiland and ASM")
    plt.show()

    ASM_phase = cover_slip_aberration_phase_pattern(
        pupil_shape = (num_points, num_points),
        pupil_extent = 2 + coord_extent,
        numerical_aperture = params.objective_NA,
        wavelength = params.wavelength * u.um,
        expected_index = params.coverslip_IOR,
        expected_plate_thickness = 0.0 * u.mm,
        aberration_index = params.coverslip_IOR,
        aberration_thickness = params.coverslip_thickness * u.mm,
        refractive_index_medium = params.immersion_IOR,
    )
    
    ASM_phase_map = np.where(pupil_mask, ASM_phase, 0.0)

    # Subtract offset from pupil if present
    if be.sum(ASM_phase_map) != 0:
        center_ASM_phase = ASM_phase_map[int((num_points // 2) + 1), int((num_points // 2) + 1)]
        ASM_phase_map[np.isfinite(ASM_phase_map) & (ASM_phase_map != 0)] = ASM_phase_map[np.isfinite(ASM_phase_map) & (ASM_phase_map != 0)] - center_ASM_phase

    # Plot figure
    vals = np.concatenate([ASM_phase_map[np.isfinite(ASM_phase_map)],
                        setup_phase_map[np.isfinite(setup_phase_map)]])
    vmin, vmax = float(vals.min()), float(vals.max())
    if vmax - vmin < 1e-12:
        vmin, vmax = vmin - 1e-3, vmax + 1e-3

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    asm_plot = axes[0].imshow(
        ASM_phase_map, cmap="viridis", origin="lower", extent=(-1, 1, -1, 1), vmin=vmin, vmax=vmax
    )
    axes[0].set_title("ASM wavefront")
    axes[0].set_xlabel("Pupil x (-)")
    axes[0].set_ylabel("Pupil y (-)")

    axes[1].imshow(
        setup_phase_map, cmap="viridis", origin="lower", extent=(-1, 1, -1, 1), vmin=vmin, vmax=vmax
    )
    fig.subplots_adjust(right=0.88)
    cbar_ax = fig.add_axes([0.91, 0.15, 0.02, 0.7])
    cbar = fig.colorbar(asm_plot, cax=cbar_ax)
    cbar.set_label(r"$\varphi$ (rad)")
    axes[1].set_title("Optiland wavefront")
    axes[1].set_xlabel("Pupil x (-)")
    plt.show()

    # Take cross-section along the center of the phase patterns
    center_index = int(num_points // 2 + 1)
    setup_phase_section = setup_phase_map[center_index, :]
    ASM_phase_section = ASM_phase_map[center_index, :]
    pupil_x = pupil_x[center_index, :]

    # For debugging purposes, visualize the cross-section of the phase patterns from both methods
    plt.figure(figsize=(5, 5))
    plt.plot(pupil_x, ASM_phase_section, label=r"$\varphi_{\text{ASM}}$", color="blue")
    plt.plot(pupil_x, setup_phase_section, label=r"$\varphi_{\text{optiland}}$", color="orange")
    # plt.plot(pupil_x, setup_phase_section - ASM_phase_section, label=r"$\varphi_{\text{optiland}}$ - $\varphi_{\text{ASM}}$", color="blue")
    plt.title(f"Phase patterns for {params.coverslip_thickness:.2f} mm \n aberration coverslip thickness")
    plt.legend()
    plt.xlabel("Pupil x (-)")
    plt.ylabel(r"$\varphi$ (rad)")
    plt.show()

def generate_coverslip_phase(params: InputParams = InputParams(), num_points: int = 129):
    assert (num_points % 2) == 1, "num_points must be an odd number to ensure a central point in the grid."
    # Create an optical system
    optical_setup = create_optical_system(params=params) #if params.coverslip_thickness > 0 or params.coverslip_IOR != params.immersion_IOR else create_4f_system(params=params)
    # optical_setup = create_defocus_objective(params=params, defocus_distance=defocus_factor*params.objective_f/params.magnification)
    
    # Set ray aimer, this is essential for an accurate pahse pattern.
    # The ray aimer ensures that the rays end up on the correct positions, which is crucial when comparing patterns
    optical_setup.ray_tracer.set_aiming(mode="robust", max_iter=20, tol=1e-9)

    # Determine the input field 
    field = resolve_fields(optical_setup, "all")
    field = field[0].coord

    # Determine phase pattern for the optical setup
    setup_opd = wavefront.OPD(optical_setup, field=(field[0], field[1]), wavelength=params.wavelength, afocal=True, distribution="uniform", num_rays=num_points)
    setup_opd = setup_opd.generate_opd_map(num_points)
    pupil_x = setup_opd["x"]

    # Set the NaN numbers to zero
    pupil_mask = np.isfinite(setup_opd["z"])
    setup_phase_mask = np.where(pupil_mask, setup_opd["z"], 0.0)

    # Convert the OPD to phase in radians (OPD is already divided by wavelength and thus dimensionless)
    setup_phase_map = - 2 * np.pi * setup_phase_mask
    
    ASM_phase = cover_slip_aberration_phase_pattern(
        pupil_shape = (num_points, num_points),
        pupil_extent = 2,
        numerical_aperture = params.objective_NA,
        wavelength = params.wavelength * u.um,
        expected_index = params.coverslip_IOR,
        expected_plate_thickness = 0.0 * u.mm,
        aberration_index = params.coverslip_IOR,
        aberration_thickness = params.coverslip_thickness * u.mm,
        refractive_index_medium = params.immersion_IOR,
    )

    # Apply the same zero mask that is applied to the other phase map
    ASM_phase_map = np.where(pupil_mask, ASM_phase, 0.0)

    # Subtract offset from pupil if present
    if be.sum(ASM_phase_map) != 0:
        center_ASM_phase = ASM_phase_map[int((num_points // 2) + 1), int((num_points // 2) + 1)]
        ASM_phase_map[np.isfinite(ASM_phase_map) & (ASM_phase_map != 0)] = ASM_phase_map[np.isfinite(ASM_phase_map) & (ASM_phase_map != 0)] - center_ASM_phase

    # Plot the colormaps of both phase patterns for visual comparison
    # vals = np.concatenate([ASM_phase_map[np.isfinite(ASM_phase_map)],
    #                     setup_phase_map[np.isfinite(setup_phase_map)]])
    # vmin, vmax = float(vals.min()), float(vals.max())
    # if vmax - vmin < 1e-12:
    #     vmin, vmax = vmin - 1e-3, vmax + 1e-3

    # fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    # asm_plot = axes[0].imshow(
    #     ASM_phase_map, cmap="viridis", origin="lower", extent=(-1, 1, -1, 1), vmin=vmin, vmax=vmax
    # )
    # axes[0].set_title("Coverslip aberration phase pattern")
    # axes[0].set_xlabel("Pupil x (-)")
    # axes[0].set_ylabel("Pupil y (-)")

    # axes[1].imshow(
    #     setup_phase_map, cmap="viridis", origin="lower", extent=(-1, 1, -1, 1), vmin=vmin, vmax=vmax
    # )
    # fig.subplots_adjust(right=0.88)
    # cbar_ax = fig.add_axes([0.91, 0.15, 0.02, 0.7])
    # cbar = fig.colorbar(asm_plot, cax=cbar_ax)
    # cbar.set_label(r"$\varphi$ (rad)")
    # axes[1].set_title("Optiland setup phase pattern")
    # axes[1].set_xlabel("Pupil x (-)")
    # plt.show()

    # Take cross-section along the center of the phase patterns
    center_index = int(num_points // 2 + 1)
    setup_phase_section = setup_phase_map[center_index, :]
    ASM_phase_section = ASM_phase_map[center_index, :]
    pupil_x = pupil_x[center_index, :]

    # Remove NaN values from both phase patterns to ensure valid comparison
    valid_points = ~be.isnan(setup_phase_section)
    setup_phase_section = setup_phase_section[valid_points]
    ASM_phase_section = ASM_phase_section[valid_points]
    pupil_x = pupil_x[valid_points]

    # For debugging purposes, visualize the cross-section of the phase patterns from both methods
    # plt.figure(figsize=(5, 5))
    # plt.plot(pupil_x, ASM_phase_section, label=r"$\varphi_{\text{ASM}}$", color="blue")
    # plt.plot(pupil_x, setup_phase_section, label=r"$\varphi_{\text{optiland}}$", color="orange")
    # plt.title(f"Phase patterns for {params.coverslip_thickness:.2f} mm \n aberration coverslip thickness")
    # plt.legend()
    # plt.xlabel("Pupil x (-)")
    # plt.ylabel(r"$\varphi$ (rad)")
    # plt.show()

    return setup_phase_section, ASM_phase_section, pupil_x, setup_phase_map

def compare_phase_coverslips(
    params: InputParams | None = None,
    num_points: int = 129,
    vary: str = "thickness",
    variation_range=None,
    use_relative_diff: bool = False,
    save_fig: bool = False,
):
    """Compare phase patterns while varying coverslip thickness or IOR difference."""
    # Either the coverslip thickness or the IOR difference can be varied, but not both at the same time.
    if params is None:
        params = InputParams()
    if vary not in {"thickness", "IOR", "defocus"}:
        raise ValueError("vary must be either 'thickness' or 'IOR' or 'defocus'")
    if variation_range is None:
        variation_range = [0.17] if vary == "thickness" else [0.0]

    values = np.asarray(variation_range, dtype=float)
    if values.size == 0:
        raise ValueError("variation_range must contain at least one value")

    plt.figure(figsize=(4, 4))
    titles = {"thickness": "Coverslip thickness \n aberration",
        "IOR": "Coverslip IOR \n aberration",
        "defocus": "Defocus factor"}
    folders = {"thickness": "coverslip_thickness", "IOR": "coverslip_IOR", "defocus": "defocus_factor"}
    # Create a unique timestamp for the filename to avoid overwriting previous figures
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    value_label = f"{values.min():g}-{values.max():g}"
    color_values = plt.cm.viridis(np.linspace(0, 1, len(values)))

    # Loop through the values and compute the phase patterns for each variation and plot the difference
    for i, value in enumerate(values):
        if vary == "thickness":
            params.coverslip_thickness = value
            curve_label = f"{value:.2f} mm"
        elif vary == "IOR":
            params.coverslip_IOR = params.immersion_IOR + value
            curve_label = f"{value:.3f}"
        elif vary == "defocus":
            params.defocus_factor = value
            curve_label = f"{value:.2f}"
        # Compute the phase using both the ray tracer and the angular spectrum method (ASM) and plot the difference
        phase_setup, phase_ASM, pupil_x, _ = generate_coverslip_phase(
            params=params, num_points=num_points
        )
        if use_relative_diff:
            phase_diff = 2* (phase_setup - phase_ASM) / (be.abs(phase_ASM) + be.abs(phase_setup))
        else:
            phase_diff = phase_setup - phase_ASM
        plt.plot(pupil_x, phase_diff, ".", label=curve_label, color=color_values[i])

        # Fit phase_diff to y=a+bx^2 + cx^4
        fit_coefficients, _ = curve_fit(
            lambda x, a, b, c: a + b * x**2 + c * x**4,
            pupil_x,
            phase_diff,
        )
        a, b, c = fit_coefficients
        phase_fit = a + b * pupil_x**2 + c * pupil_x**4
        plt.plot(pupil_x, phase_fit, "-", color=color_values[i])
        print(f"{curve_label}: a={a}, b={b}, c={c}")

    plt.xlabel("Pupil x (-)")
    if use_relative_diff:
        plt.ylabel(r"$2\frac{\varphi_{\text{optiland}} - \varphi_{\text{ASM}}}{|\varphi_{\text{ASM}}| + |\varphi_{\text{optiland}}|}$ (-)")
    else:
        plt.ylabel(r"$\varphi_{\text{optiland}} - \varphi_{\text{ASM}}$ (rad)")
    plt.title("Difference between ASM and ray tracing \n phase patterns")
    label = titles[vary]
    plt.legend(bbox_to_anchor=(1.7, 1), loc="upper right", framealpha=1.0, title=label)
    plt.grid()

    # Save the figure in the appropriate directory based on the variation type
    folder = folders[vary]
    figures_dir = Path(__file__).resolve().parent / "figures/validation_coverslip/cross_sections" / folder
    figures_dir.mkdir(parents=True, exist_ok=True)
    if vary == "thickness":
        filename = (
            f"phase_difference_ASM_optiland_thickness_{timestamp}_{value_label}mm_"
            f"IOR_difference_{params.coverslip_IOR - params.immersion_IOR:.3f}.png"
        )
    elif vary == "IOR":
        filename = (
            f"phase_difference_ASM_optiland_thickness_{timestamp}_{params.coverslip_thickness:g}mm_"
            f"IOR_difference_{value_label}.png"
        )
    elif vary == "defocus":
        filename = (
            f"phase_difference_ASM_optiland_defocus_{timestamp}_{params.defocus_factor:.3f}.png"
        )
    if save_fig:
        plt.savefig(figures_dir / filename, bbox_inches="tight")
    plt.show()



def compare_phase_coverslips_thickness(params: InputParams | None = None, num_points: int = 129, coverslip_thickness_range=None, use_relative_diff: bool = False, save_fig: bool = False):
    """Compatibility wrapper for varying coverslip thickness."""
    return compare_phase_coverslips(
        params=params, num_points=num_points, vary="thickness",
        variation_range=coverslip_thickness_range, use_relative_diff=use_relative_diff, save_fig=save_fig,
    )

def compare_phase_coverslips_IOR(params: InputParams | None = None, num_points: int = 129, IOR_difference_range=None, use_relative_diff: bool = False, save_fig: bool = False):
    """Compatibility wrapper for varying coverslip IOR difference."""
    return compare_phase_coverslips(
        params=params, num_points=num_points, vary="IOR",
        variation_range=IOR_difference_range, use_relative_diff=use_relative_diff, save_fig=save_fig,
    )

def compare_phase_defocus(params: InputParams | None = None, num_points: int = 129, defocus_factor_range=None, use_relative_diff: bool = False, save_fig: bool = False):
    """Compatibility wrapper for varying defocus factor."""
    return compare_phase_coverslips(
        params=params, num_points=num_points, vary="defocus",
        variation_range=defocus_factor_range, use_relative_diff=use_relative_diff, save_fig=save_fig,
    )


def compare_RMSE_coverslips(params: InputParams | None = None, num_points: int = 129, vary: str = "thickness", variation_range=None, save_fig: bool = False):
    """Plot the RMSE of the phase difference (ray tracing vs. ASM) as a function of
    coverslip thickness (vary="thickness"), coverslip IOR difference (vary="IOR"), or defocus factor (vary="defocus")."""
    # Either the coverslip thickness or the IOR difference can be varied, but not both at the same time.
    if params is None:
        params = InputParams()
    if vary not in ("thickness", "IOR", "defocus"):
        raise ValueError("vary must be 'thickness', 'IOR', or 'defocus'")
    if variation_range is None:
        variation_range = [0.17] if vary == "thickness" else [0.0]
    values = np.asarray(variation_range, dtype=float)

    plt.figure(figsize=(4, 4))

    # Create a unique timestamp for the filename to avoid overwriting previous figures
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    original_thickness = params.coverslip_thickness
    original_IOR = params.coverslip_IOR
    n_difference = params.coverslip_IOR - params.immersion_IOR

    # Loop through the values and compute the RMSE for each variation
    rmse_values = []
    try:
        for value in values:
            if vary == "thickness":
                params.coverslip_thickness = value
            elif vary == "IOR":
                params.coverslip_IOR = params.immersion_IOR + value
            elif vary == "defocus":
                params.defocus_factor = value
            # Compute the phase using both the ray tracer and the angular spectrum method (ASM) and determine the RMSE of the phase difference
            phase_setup, phase_ASM, _, _ = generate_coverslip_phase(params=params, num_points=num_points)
            phase_difference = np.asarray(phase_setup - phase_ASM, dtype=float)
            rmse_values.append(float(np.sqrt(np.mean(phase_difference**2))))
    finally:
        params.coverslip_thickness = original_thickness
        params.coverslip_IOR = original_IOR

    # create and optionally save the RMSE plot
    plt.plot(values, rmse_values, ".-")
    plt.ylabel("RMSE of phase difference (rad)")
    plt.title("RMSE between ASM and ray tracing \n phase patterns")
    plt.grid()
    value_label = f"{values.min():g}-{values.max():g}"
    if vary == "thickness":
        plt.xlabel("Coverslip thickness aberration(mm)")
        subdir = "coverslip_thickness_RMSE"
        filename = f"phase_RMSE_ASM_optiland_thickness_{value_label}mm_IOR_difference_{n_difference:.3f}_{timestamp}.png"
    elif vary == "IOR":
        plt.xlabel("Coverslip IOR difference")
        subdir = "coverslip_IOR_RMSE"
        filename = f"phase_RMSE_ASM_optiland_thickness_{original_thickness:g}mm_IOR_difference_{value_label}_{timestamp}.png"
    elif vary == "defocus":
        plt.xlabel("Defocus factor")
        subdir = "defocus_RMSE"
        filename = f"phase_RMSE_ASM_optiland_defocus_{params.defocus_factor:.3f}_{timestamp}.png"
    figures_dir = Path(__file__).resolve().parent / "figures/validation_coverslip/cross_sections" / subdir
    figures_dir.mkdir(parents=True, exist_ok=True)
    if save_fig:
        plt.savefig(figures_dir / filename, bbox_inches="tight")
    plt.show()
    return rmse_values


def compare_RMSE_coverslips_thickness(params: InputParams | None = None, num_points: int = 129, coverslip_thickness_range=None, save_fig: bool = False):
    """Compatibility wrapper for RMSE vs. coverslip thickness."""
    return compare_RMSE_coverslips(
        params=params, num_points=num_points, vary="thickness",
        variation_range=coverslip_thickness_range, save_fig=save_fig,
    )


def compare_RMSE_coverslips_IOR(params: InputParams | None = None, num_points: int = 129, IOR_difference_range=None, save_fig: bool = False):
    """Compatibility wrapper for RMSE vs. coverslip IOR difference."""
    return compare_RMSE_coverslips(
        params=params, num_points=num_points, vary="IOR",
        variation_range=IOR_difference_range, save_fig=save_fig,
    )

def compare_RMSE_defocus(params: InputParams | None = None, num_points: int = 129, defocus_factor_range=None, save_fig: bool = False):
    """Compatibility wrapper for RMSE vs. defocus factor."""
    return compare_RMSE_coverslips(
        params=params, num_points=num_points, vary="defocus",
        variation_range=defocus_factor_range, save_fig=save_fig,
    )


def compare_RMSE_thickness_IOR_colorplot(params: InputParams = InputParams(), num_points: int = 129, coverslip_thickness_range: be.array = be.linspace(0.0, 0.2, 10), IOR_difference_range: be.array = be.linspace(0.0, 0.5, 10), save_fig: bool = False):
    """Colorplot of the RMSE of the phase difference (ray tracing vs. ASM) over coverslip thickness and IOR mismatch."""
    # Generate a unique timestamp for the filename to avoid overwriting previous figures
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    thickness_values = np.asarray(coverslip_thickness_range, dtype=float)
    ior_differences = np.asarray(IOR_difference_range, dtype=float)

    original_thickness = params.coverslip_thickness
    original_IOR = params.coverslip_IOR
    rmse_map = np.zeros((len(ior_differences), len(thickness_values)))
    try:
        # For each combination of IOR difference and coverslip thickness, compute the RMSE of the phase difference between the ray tracing and ASM methods
        for i, delta_n in enumerate(ior_differences):
            params.coverslip_IOR = params.immersion_IOR + delta_n
            for j, thickness in enumerate(thickness_values):
                params.coverslip_thickness = thickness
                # Compute the phase using both the ray tracer and the angular spectrum method (ASM) and determine the RMSE of the phase difference
                phase_setup, phase_ASM, _, _ = generate_coverslip_phase(params=params, num_points=num_points)
                phase_difference = np.asarray(phase_setup - phase_ASM, dtype=float)
                rmse_map[i, j] = float(np.sqrt(np.mean(phase_difference**2)))
    finally:
        params.coverslip_thickness = original_thickness
        params.coverslip_IOR = original_IOR

    # Plot the figure and optionally save it
    plt.figure(figsize=(5, 4))
    mesh = plt.pcolormesh(thickness_values, ior_differences, rmse_map, shading="auto", cmap="viridis")
    plt.colorbar(mesh, label="RMSE of phase difference (rad)")
    plt.xlabel("Coverslip thickness (mm)")
    plt.ylabel(r"$n_{\text{coverslip}} - n_{\text{immersion}}$ (-)")
    plt.title("RMSE between ASM and ray tracing \n phase patterns with offsets removed")
    figures_dir = Path(__file__).resolve().parent / "figures/validation_coverslip/cross_sections/coverslip_RMSE_colorplot/"
    figures_dir.mkdir(parents=True, exist_ok=True)
    filename = f"phase_RMSE_colorplot_thickness_{thickness_values.min():g}-{thickness_values.max():g}mm_IOR_difference_{ior_differences.min():g}-{ior_differences.max():g}_{timestamp}.png"
    if save_fig:
        plt.savefig(figures_dir / filename, bbox_inches="tight")
    plt.show()
    return rmse_map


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
    params.defocus_factor = 0.1  # Defocus factor for the optical setup

    num_points = 129  # Number of points in the pupil grid (must be odd)

    # OPD_abbe_lens(params=params, num_points=num_points)

    compare_phase_coverslips_thickness(params=params, num_points=num_points, coverslip_thickness_range=be.linspace(0.0, 0.5, 5), use_relative_diff=False, save_fig=False)
    # compare_phase_defocus(params=params, num_points=num_points, defocus_factor_range=be.linspace(-0.1, 0.1, 5), use_relative_diff=False, save_fig=False)
    # compare_phase_coverslips_IOR(params=params, num_points=num_points, IOR_difference_range=be.linspace(-0.5, 0.5, 5), save_fig=True)
    # compare_RMSE_coverslips_thickness(params=params, num_points=num_points, coverslip_thickness_range=be.linspace(0.0, 0.5, 20), save_fig=False)
    # compare_RMSE_coverslips_IOR(params=params, num_points=num_points, IOR_difference_range=be.linspace(-0.5, 0.5, 20), save_fig=False)
    # compare_RMSE_thickness_IOR_colorplot(params=params, num_points=num_points, coverslip_thickness_range=be.linspace(0.0, 0.2, 50), IOR_difference_range=be.linspace(-0.5, 0.5, 50), save_fig=True)