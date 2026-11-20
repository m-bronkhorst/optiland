"""
This file contains functions used to make figures.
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
from openwfs.utilities.patterns import coordinate_range
from openwfs.utilities.patterns import disk, propagation
import astropy.units as u
import tests_wavefront as test_wf

plt.rcParams.update({"font.size": 14})

# set backend
BACKEND = "numpy"  # "torch"or "numpy"
HARDWARE = "cpu"  # "cpu" or "cuda"
be.set_backend(BACKEND)
if BACKEND == "torch":
    be.grad_mode.enable()
    be.set_device(HARDWARE)

be.set_precision("float64")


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
    titles = {
        "thickness": "Coverslip thickness \n aberration",
        "IOR": "Coverslip IOR \n aberration",
        "defocus": "Defocus factor",
    }
    folders = {
        "thickness": "coverslip_thickness",
        "IOR": "coverslip_IOR",
        "defocus": "defocus_factor",
    }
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
        phase_setup, phase_ASM, pupil_x, _ = test_wf.OPD_abbe_lens(
            params=params, num_points=num_points
        )
        if use_relative_diff:
            phase_diff = (
                2
                * (phase_setup - phase_ASM)
                / (be.abs(phase_ASM) + be.abs(phase_setup))
            )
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
        plt.ylabel(
            r"$2\frac{\varphi_{\text{optiland}} - \varphi_{\text{ASM}}}{|\varphi_{\text{ASM}}| + |\varphi_{\text{optiland}}|}$ (-)"
        )
    else:
        plt.ylabel(r"$\varphi_{\text{optiland}} - \varphi_{\text{ASM}}$ (rad)")
    plt.title("Difference between ASM and ray tracing \n phase patterns")
    label = titles[vary]
    plt.legend(bbox_to_anchor=(1.7, 1), loc="upper right", framealpha=1.0, title=label)
    plt.grid()

    # Save the figure in the appropriate directory based on the variation type
    folder = folders[vary]
    figures_dir = (
        Path(__file__).resolve().parent
        / "../figures/validation_coverslip/cross_sections"
        / folder
    )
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
        filename = f"phase_difference_ASM_optiland_defocus_{timestamp}_{params.defocus_factor:.3f}.png"
    if save_fig:
        plt.savefig(figures_dir / filename, bbox_inches="tight")
    plt.show()


def compare_phase_coverslips_thickness(
    params: InputParams | None = None,
    num_points: int = 129,
    coverslip_thickness_range=None,
    use_relative_diff: bool = False,
    save_fig: bool = False,
):
    """Compatibility wrapper for varying coverslip thickness."""
    return compare_phase_coverslips(
        params=params,
        num_points=num_points,
        vary="thickness",
        variation_range=coverslip_thickness_range,
        use_relative_diff=use_relative_diff,
        save_fig=save_fig,
    )


def compare_phase_coverslips_IOR(
    params: InputParams | None = None,
    num_points: int = 129,
    IOR_difference_range=None,
    use_relative_diff: bool = False,
    save_fig: bool = False,
):
    """Compatibility wrapper for varying coverslip IOR difference."""
    return compare_phase_coverslips(
        params=params,
        num_points=num_points,
        vary="IOR",
        variation_range=IOR_difference_range,
        use_relative_diff=use_relative_diff,
        save_fig=save_fig,
    )


def compare_phase_defocus(
    params: InputParams | None = None,
    num_points: int = 129,
    defocus_factor_range=None,
    use_relative_diff: bool = False,
    save_fig: bool = False,
):
    """Compatibility wrapper for varying defocus factor."""
    return compare_phase_coverslips(
        params=params,
        num_points=num_points,
        vary="defocus",
        variation_range=defocus_factor_range,
        use_relative_diff=use_relative_diff,
        save_fig=save_fig,
    )


def compare_RMSE_coverslips(
    params: InputParams | None = None,
    num_points: int = 129,
    vary: str = "thickness",
    variation_range=None,
    save_fig: bool = False,
):
    """Plot the RMSE of the phase difference (ray tracing vs. ASM) as a function of
    coverslip thickness (vary="thickness"), coverslip IOR difference (vary="IOR"), or defocus factor (vary="defocus").
    """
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
            phase_setup, phase_ASM, _, _ = test_wf.OPD_abbe_lens(
                params=params, num_points=num_points
            )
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
    figures_dir = (
        Path(__file__).resolve().parent
        / "../figures/validation_coverslip/cross_sections"
        / subdir
    )
    figures_dir.mkdir(parents=True, exist_ok=True)
    if save_fig:
        plt.savefig(figures_dir / filename, bbox_inches="tight")
    plt.show()
    return rmse_values


def compare_RMSE_coverslips_thickness(
    params: InputParams | None = None,
    num_points: int = 129,
    coverslip_thickness_range=None,
    save_fig: bool = False,
):
    """Compatibility wrapper for RMSE vs. coverslip thickness."""
    return compare_RMSE_coverslips(
        params=params,
        num_points=num_points,
        vary="thickness",
        variation_range=coverslip_thickness_range,
        save_fig=save_fig,
    )


def compare_RMSE_coverslips_IOR(
    params: InputParams | None = None,
    num_points: int = 129,
    IOR_difference_range=None,
    save_fig: bool = False,
):
    """Compatibility wrapper for RMSE vs. coverslip IOR difference."""
    return compare_RMSE_coverslips(
        params=params,
        num_points=num_points,
        vary="IOR",
        variation_range=IOR_difference_range,
        save_fig=save_fig,
    )


def compare_RMSE_defocus(
    params: InputParams | None = None,
    num_points: int = 129,
    defocus_factor_range=None,
    save_fig: bool = False,
):
    """Compatibility wrapper for RMSE vs. defocus factor."""
    return compare_RMSE_coverslips(
        params=params,
        num_points=num_points,
        vary="defocus",
        variation_range=defocus_factor_range,
        save_fig=save_fig,
    )


def compare_RMSE_thickness_IOR_colorplot(
    params: InputParams = InputParams(),
    num_points: int = 129,
    coverslip_thickness_range: be.array = be.linspace(0.0, 0.2, 10),
    IOR_difference_range: be.array = be.linspace(0.0, 0.5, 10),
    save_fig: bool = False,
):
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
                phase_setup, phase_ASM, _, _ = test_wf.OPD_abbe_lens(
                    params=params, num_points=num_points
                )
                phase_difference = np.asarray(phase_setup - phase_ASM, dtype=float)
                rmse_map[i, j] = float(np.sqrt(np.mean(phase_difference**2)))
    finally:
        params.coverslip_thickness = original_thickness
        params.coverslip_IOR = original_IOR

    # Plot the figure and optionally save it
    plt.figure(figsize=(5, 4))
    mesh = plt.pcolormesh(
        thickness_values, ior_differences, rmse_map, shading="auto", cmap="viridis"
    )
    plt.colorbar(mesh, label="RMSE of phase difference (rad)")
    plt.xlabel("Coverslip thickness (mm)")
    plt.ylabel(r"$n_{\text{coverslip}} - n_{\text{immersion}}$ (-)")
    plt.title("RMSE between ASM and ray tracing \n phase patterns with offsets removed")
    figures_dir = (
        Path(__file__).resolve().parent
        / "../figures/validation_coverslip/cross_sections/coverslip_RMSE_colorplot/"
    )
    figures_dir.mkdir(parents=True, exist_ok=True)
    filename = f"phase_RMSE_colorplot_thickness_{thickness_values.min():g}-{thickness_values.max():g}mm_IOR_difference_{ior_differences.min():g}-{ior_differences.max():g}_{timestamp}.png"
    if save_fig:
        plt.savefig(figures_dir / filename, bbox_inches="tight")
    plt.show()
