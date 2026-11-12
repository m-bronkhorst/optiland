import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
from pathlib import Path
import optiland.backend as be
from optiland.utils import resolve_fields
from optiland import analysis, optic, psf, wavefront
from optiland.materials import IdealMaterial
from params_module import InputParams
from private_openwfs.utilities.aberration_correction import cover_slip_aberration_phase_pattern
import astropy.units as u

plt.rcParams.update({"font.size": 14})

# set backend
BACKEND = "numpy"  # "torch"or "numpy"
HARDWARE = "cpu"  # "cpu" or "cuda"
be.set_backend(BACKEND)
if BACKEND == "torch":
    be.grad_mode.enable()
    be.set_device(HARDWARE)

be.set_precision("float64")

# Uncomment below to see which Optiland library is used
# print(f"Optiland file location: {optiland.__file__} \n")

# Helper functions
def _complex_to_angle(data, wrap_02pi=False):
    """
    Convert complex data to its angle (phase) representation.

    Parameters:
    - data (complex array): Complex data to convert.

    Returns:
    - angle_data (array): Angle (phase) representation of the complex data.
    """
    data_im = be.imag(data)
    data_real = be.real(data)

    angle = be.arctan2(data_im, data_real)

    if wrap_02pi:
        angle = angle % (2 * be.pi)  # Wrap phase to [0, 2π)

    return angle 


def view_complex_data(data, title=None, plot_ampl_phase=False, wrap_phase=False):
    """
    Visualize complex data.

    Parameters:
    - data (2D array): Complex data to visualize (e.g., pupil function or PSF field).
    - title (str): Optional title for the plot.
    - plot_ampl_phase (bool): If False, plot real, imaginary and absolute magnitude.
      If True, plot amplitude and phase.
    """
    if title is not None:
        assert isinstance(
            title, str
        ), f"Title must be a string, but the provided title is a {type(title).__name__}."

    assert (
        data.ndim == 2
    ), f"Data must be a 2D array, but the provided data is a {data.ndim}D array."

    if BACKEND == "torch":
        data = data.detach().cpu().numpy()  # Convert to numpy array for plotting

    if plot_ampl_phase:
        figure, axes = plt.subplots(1, 2, figsize=(12, 5))

        amplitude_plot = axes[0].imshow(be.abs(data), cmap="viridis", origin="lower")
        figure.colorbar(amplitude_plot, ax=axes[0], label="Amplitude")
        axes[0].set_xlabel("X index")
        axes[0].set_ylabel("Y index")
        axes[0].set_title("Amplitude")

        wrapped_phase = _complex_to_angle(data, wrap_02pi=wrap_phase)  # Wrap phase to [0, 2π)
        # wrapped_phase = np.angle(data)
        print(np.max(wrapped_phase / np.pi), np.min(wrapped_phase / np.pi))
        phase_plot = axes[1].imshow(
            wrapped_phase, cmap="viridis", origin="lower"#, vmin=0, vmax=2 * be.pi
        )
        phase_colorbar = figure.colorbar(
            phase_plot, ax=axes[1], label="Phase (radians)"
        )
        # phase_colorbar.set_ticks(
        #     [0, 2 * be.pi],
        #     labels=["0", r"$2\pi$"],
        # )
        axes[1].set_xlabel("X index")
        axes[1].set_ylabel("Y index")
        axes[1].set_title("Phase")

        if title is not None:
            figure.suptitle(title)
        plt.tight_layout(rect=(0, 0, 1, 0.95) if title is not None else None)
        plt.show()
        return

    figure, axes = plt.subplots(1, 3, figsize=(6 * 3, 5))
    cmap_str = "viridis"

    # Plot real component of the data
    real_plot = axes[0].imshow(be.real(data), cmap=cmap_str, origin="lower")
    figure.colorbar(real_plot, ax=axes[0], label="Real component")
    axes[0].set_xlabel("X index")
    axes[0].set_ylabel("Y index")
    axes[0].set_title("Real component")

    # Plot imaginary component of the data
    imaginary_plot = axes[1].imshow(be.imag(data), cmap=cmap_str, origin="lower")
    figure.colorbar(imaginary_plot, ax=axes[1], label="Imaginary component")
    axes[1].set_xlabel("X index")
    axes[1].set_ylabel("Y index")
    axes[1].set_title("Imaginary component")

    # Plot absolute magnitude of the data
    magnitude = be.real(data * be.conj(data))
    magnitude_plot = axes[2].imshow(magnitude, cmap=cmap_str, origin="lower")
    figure.colorbar(magnitude_plot, ax=axes[2], label="Absolute magnitude")
    axes[2].set_xlabel("X index")
    axes[2].set_ylabel("Y index")
    axes[2].set_title("Absolute magnitude")

    # Add a super title if provided
    if title is not None:
        figure.suptitle(title)

    plt.tight_layout(rect=(0, 0, 1, 0.95) if title is not None else None)
    plt.show()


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

    # return params.objective_diameter * params.immersion_IOR / (2 * params.objective_NA)
    return (
        2
        * params.objective_f
        * be.tan(be.arcsin(params.objective_NA / params.immersion_IOR))
    )


def compare_psf_to_pupil(psf: psf.FFTPSF, show_magnitude: bool = False):
    """
    Compare the complex pupil function of the optical system with the inverse Fourier transform of the  complex PSF field.
    It assumes a monochromatic setup.

    Parameters:
    - psf: The computed PSF (FFTPSF object).

    Returns:
    - difference: The difference between the pupil function and the inverse Fourier transform of the PSF.
    """
    assert (
        psf.num_rays == psf.grid_size
    ), "This function only works when num_rays equals grid_size. TODO: make it work for other cases."

    psf_field = psf.psf_field
    # ift_psf_field = be.fft.fftshift(be.fft.ifft2(psf_field))
    ift_psf_field = be.fft.ifft2(psf_field)

    # Determine the difference between the pupil function and the inverse Fourier transform of the PSF
    difference = psf.pupils[0] - ift_psf_field

    view_complex_data(
        difference,
        title="Difference between pupil function and inverse Fourier transform of PSF",
        plot_ampl_phase=show_magnitude,
    )

    return difference


def create_4f_system(
    params: InputParams = InputParams(),
):
    """
    Build a simplified microscope model using two ideal (paraxial) lenses:
    1. A microscope objective, defined by its NA and magnification.
    2. A tube/second lens, defined by its NA, used to relay/focus the image.

    Object space medium can be water (immersion) with an optional coverslip
    modeled as a plane-parallel plate between the sample and the objective.
    """
    # Extract parameters from the InputParams dataclass
    magnification = params.magnification
    wavelength = params.wavelength
    immersion_IOR = params.immersion_IOR
    f_objective = params.objective_f
    objective_diameter = _compute_objective_diameter(params)

    # Scale the focal lengths of the lenses based on the magnification
    f1 = f_objective / magnification
    f2 = f_objective

    print(f"[i]: Objective focal length: {f_objective} mm")
    print(f"[i]: First lens focal length: {f1} mm")
    print(f"[i]: Second lens focal length: {f2} mm")

    system = optic.Optic()

    # Initialize light parameters
    system.wavelengths.add(wavelength)
    system.fields.set_type(field_type="object_height")
    system.fields.add(y=0)
    # system.fields.add(y=5)
    # system.fields.add(y=10)

    system.set_aperture(
        aperture_type="EPD",
        value=objective_diameter
        / magnification,  # Since f1 is scaled with 1/magnification, the aperture should also be scaled accordingly
    )  # Set the aperture to the entrance pupil diameter

    # Build the optical setup with surfaces
    system.surfaces.add(
        index=0,
        thickness=f1,
        material=IdealMaterial(n=immersion_IOR),
    )  # Starting point

    system.surfaces.add(
        index=1,
        surface_type="abbe_lens",
        f=f1,
        thickness=f1 + f2,
        is_stop=True,
        material=IdealMaterial(n=immersion_IOR),
    )  # Objective lens

    system.surfaces.add(
        index=2,
        surface_type="abbe_lens",
        f=f2,
        thickness=f2,
        material=IdealMaterial(n=immersion_IOR),
    )  # Second lens

    system.surfaces.add(index=3, radius=be.inf, material=IdealMaterial(n=immersion_IOR))

    return system


def create_cover_slip_4f_system(params: InputParams = InputParams()):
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
    objective_diameter = _compute_objective_diameter(params)
    coverslip_thickness = params.coverslip_thickness
    coverslip_IOR = params.coverslip_IOR

    # Scale the focal lengths of the lenses based on the magnification
    f1 = f_objective / magnification
    f2 = f_objective

    # TODO: assert that the cover slip thickness < f1
    system = optic.Optic()

    # Initialize light parameters
    system.wavelengths.add(wavelength)
    system.fields.set_type(field_type="object_height")
    system.fields.add(y=0)

    system.set_aperture(
        aperture_type="EPD",
        value=objective_diameter
        / magnification,  # Since f1 is scaled with 1/magnification, the aperture should also be scaled accordingly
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
        surface_type="abbe_lens",
        f=f1,
        thickness=f1 + f2,
        is_stop=True,
        material=IdealMaterial(n=immersion_IOR),
    )  # Objective lens

    system.surfaces.add(
        index=4,
        surface_type="abbe_lens",
        f=f2,
        thickness=f2,
        material=IdealMaterial(n=immersion_IOR),
    )  # Second lens

    # Screen surface
    system.surfaces.add(index=5, radius=be.inf, material=IdealMaterial(n=immersion_IOR))

    return system

def psf_tests(params: InputParams = InputParams()):
    """"
    Function that contains tests for the PSF computation using the HuygensPSF class. It creates a 4f system with a coverslip, computes the PSF, and visualizes the results.
    The complex field of the PSF is plotted. A test pupil function is created, and its Fourier transform and inverse Fourier transform are computed and visualized to verify the 
    correctness of the Fourier transform operations. The function also compares the PSF computed by the HuygensPSF class with the PSF obtained from the inverse Fourier transform of the pupil function.
    """
    optical_setup = create_cover_slip_4f_system(params=params)
    # optical_setup.info()

    # View setup
    optical_setup.draw(num_rays=7)

    # Determine the input field 
    field = resolve_fields(optical_setup, "all")
    field = field[0].coord

    # Determine the OPD 
    setup_opd = wavefront.OPD(optical_setup, field=(field[0], field[1]), wavelength=params.wavelength)
    setup_opd.view()
    plt.show()

    # Compute the PSF using HuygensPSF
    psf_setup = psf.HuygensPSF(
        optical_setup,
        field=(field[0], field[1]),
        wavelength=params.wavelength,
        num_rays=25,
        grid_size=25,
        image_size=129,
    )

    psf_setup.view(projection="2d")
    plt.show()

    norm_fac = psf_setup._get_normalization() / 100
    norm_fac = be.sqrt(norm_fac)

    psf_field = psf_setup.psf_field / norm_fac

    print(f"PSF field shape before padding: {psf_field.shape}")

    # Increase the padding by integer multiples of half the PSF dimensions.
    padding_factor = 1 # integer 
    if padding_factor > 0:
        height, width = psf_field.shape
        zero_rows = be.concatenate(
            [psf_field[: height // 2, :] * 0 for _ in range(padding_factor)], axis=0
        )
        psf_field = be.concatenate(
            (zero_rows, psf_field, zero_rows),
            axis=0,
        )
        zero_columns = be.concatenate(
            [psf_field[:, : width // 2] * 0 for _ in range(padding_factor)], axis=1
        )
        psf_field = be.concatenate(
            (zero_columns, psf_field, zero_columns),
            axis=1,
        )
    print(f"PSF field shape after padding: {psf_field.shape}")

    view_complex_data(
        psf_field, title="PSF Field", plot_ampl_phase=True
    )

    diff_psfs = psf_setup.psf - (be.abs(psf_field)) ** 2
    print(be.shape(psf_setup.psf_field))

    plt.figure()
    plt.imshow(diff_psfs, cmap="viridis", origin="lower")
    plt.colorbar(label="PSF difference")
    plt.title("Difference between PSFs")
    plt.show()

    pupil = be.fft.fftshift(be.fft.ifft2(be.fft.ifftshift(psf_field)))
    view_complex_data(
        pupil, title="Inverse Fourier Transform of padded PSF", plot_ampl_phase=True
    )

    psf_recov = be.fft.fftshift(be.fft.fft2(be.fft.ifftshift(pupil)))
    view_complex_data(
        psf_recov, title="Recovered PSF", plot_ampl_phase=True
    )
    
    # Testing the Fourier transform and its inverse with a simple pupil test function
    padding_factor = 5
    R = 1
    n_test_grid = 501
    x_arr = be.linspace(-R*padding_factor, R*padding_factor, n_test_grid)
    y_arr = be.linspace(-R*padding_factor, R*padding_factor, n_test_grid)
    x, y = be.meshgrid(x_arr, y_arr)
    # sigma = R / 2
    # test_pupil = be.exp(-(x**2 + y**2) / (2 * sigma**2))
    test_pupil = (x**2 + y**2) < R**2
    psf_test = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(test_pupil)))
    recovered = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(psf_test)))

    for data, title in zip(
        (test_pupil, psf_test, recovered),
        ("Test Pupil", "Test PSF", "Recovered Pupil"),
    ):
        view_complex_data(data, title=title, plot_ampl_phase=True, wrap_phase=False)
    

def generate_4fcoverslip_phase(params: InputParams = InputParams(), num_points: int = 129):
    """
    Compare the phase pattern generated by the cover slip aberration correction function with the phase pattern obtained from the 4f system with a cover slip.
    """
    # Create the 4f system with a cover slip
    optical_setup = create_cover_slip_4f_system(params=params) if params.coverslip_thickness > 0 or params.coverslip_IOR != params.immersion_IOR else create_4f_system(params=params)

    # Determine the input field 
    field = resolve_fields(optical_setup, "all")
    field = field[0].coord

    # Determine the OPD 
    setup_opd = wavefront.OPD(optical_setup, field=(field[0], field[1]), wavelength=params.wavelength)
    setup_opd = setup_opd.generate_opd_map(num_points=num_points)

    # Convert OPD" from number of wavelengths to phase pattern in radians
    setup_phase_map = 2 * be.pi * setup_opd["z"]
    pupil_x = setup_opd["x"]
    
    # Generate phase pattern for coverslip aberration correction
    ASM_phase = cover_slip_aberration_phase_pattern(
        pupil_shape = (num_points, num_points),
        pupil_extent = 2,
        numerical_aperture = params.objective_NA,
        wavelength = params.wavelength * 1e-3 * u.m,  # m
        expected_index = params.immersion_IOR,
        expected_plate_thickness = 0.0 * u.m,  # m
        aberration_index = params.coverslip_IOR,
        aberration_thickness = params.coverslip_thickness * 1e-3 * u.m,  # m
        refractive_index_medium = params.immersion_IOR,
    )

    # plt.figure(figsize=(8, 6))
    # plt.imshow(ASM_phase, cmap="viridis", origin="lower", extent=(-1, 1, -1, 1))
    # plt.title("Phase pattern from 4f system with coverslip")
    # plt.xlabel("Pupil x (-)")
    # plt.ylabel("Pupil y (-)")
    # plt.show()

    # Take cross-section along the center of the phase patterns
    center_index = int(num_points // 2 + 1)
    setup_phase_section = setup_phase_map[center_index, :]
    ASM_phase_section = ASM_phase[center_index, :]
    pupil_x = pupil_x[center_index, :]

    # Remove NaN values from both phase patterns to ensure valid comparison
    valid_points = ~be.isnan(setup_phase_section)
    setup_phase_section = setup_phase_section[valid_points]
    ASM_phase_section = ASM_phase_section[valid_points]
    pupil_x = pupil_x[valid_points]

    # Subtract offset from both phase patterns to center them around zero
    setup_phase_section = -1 * setup_phase_section
    ASM_phase_section = ASM_phase_section - be.min(ASM_phase_section)
    
    # plt.figure(figsize=(8, 6))
    # plt.plot(pupil_x, ASM_phase_section, label=r"$\varphi_{\text{ASM}}$", color="blue")
    # plt.plot(pupil_x, setup_phase_section, label=r"$\varphi_{\text{optiland}}$", color="orange")
    # plt.title("Phase pattern from 4f system with coverslip")
    # plt.legend()
    # plt.xlabel("Pupil x (-)")
    # plt.ylabel("Pupil y (-)")
    # plt.show()

    return setup_phase_section, ASM_phase_section, pupil_x, setup_opd

def compare_2phase_patterns(phase1, phase2, pupil_x, phase1_map=None):
    """
    Compare the cross-section of two phase patterns by visualizing their difference.

    Parameters:
    - phase1: First phase pattern (1D array).
    - phase2: Second phase pattern (1D array).
    - pupil_x: Corresponding x-coordinates for the phase patterns (1D array).
    - phase1_map: First phase pattern as a 2D array (optional).
    Returns:
    - None
    """
    # Generate phase maps
    if phase1_map is not None:
        plt.figure(figsize=(8, 6))
        plt.imshow(2 * be.pi * phase1_map["z"], cmap="viridis", origin="lower", extent=(-1, 1, -1, 1))
        plt.colorbar(r"$\varphi_{\text{optiland}}$ (rad)")
        plt.title("Phase pattern with offset removed")
        plt.xlabel("Pupil x (-)")
        plt.ylabel("Pupil y (-)")
        plt.show()

    # Calculate the difference between the two phase patterns
    phase_difference = phase1 - phase2

    # Visualize the difference
    plt.figure(figsize=(8, 6))
    plt.plot(pupil_x, phase_difference, ".-")
    plt.xlabel("Pupil x (-)")
    plt.ylabel(r"$\varphi_{\text{optiland}} - \varphi_{\text{ASM}}$ (rad)")
    plt.title("Difference between phase patterns with offsets removed")
    plt.grid()
    plt.show()

def compare_phase_coverslips(
    params: InputParams | None = None,
    num_points: int = 129,
    vary: str = "thickness",
    variation_range=None,
    save_fig: bool = False,
):
    """Compare phase patterns while varying coverslip thickness or IOR difference."""
    # Either the coverslip thickness or the IOR difference can be varied, but not both at the same time.
    if params is None:
        params = InputParams()
    if vary not in {"thickness", "IOR"}:
        raise ValueError("vary must be either 'thickness' or 'IOR'")
    if variation_range is None:
        variation_range = [0.17] if vary == "thickness" else [0.0]

    values = np.asarray(variation_range, dtype=float)
    if values.size == 0:
        raise ValueError("variation_range must contain at least one value")

    plt.figure(figsize=(4, 4))
    # Create a unique timestamp for the filename to avoid overwriting previous figures
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    value_label = f"{values.min():g}-{values.max():g}"
    color_values = plt.cm.viridis(np.linspace(0, 1, len(values)))

    # Loop through the values and compute the phase patterns for each variation and plot the difference
    for i, value in enumerate(values):
        if vary == "thickness":
            params.coverslip_thickness = value
            curve_label = f"{value:.2f} mm"
        else:
            params.coverslip_IOR = params.immersion_IOR + value
            curve_label = f"{value:.3f}"
        # Compute the phase using both the ray tracer and the angular spectrum method (ASM) and plot the difference
        phase_setup, phase_ASM, pupil_x, _ = generate_4fcoverslip_phase(
            params=params, num_points=num_points
        )
        plt.plot(pupil_x, phase_setup - phase_ASM, ".-", label=curve_label, color=color_values[i])

    plt.xlabel("Pupil x (-)")
    plt.ylabel(r"$\varphi_{\text{optiland}} - \varphi_{\text{ASM}}$ (rad)")
    plt.title("Difference between ASM and ray tracing \n phase patterns with offsets removed")
    label = "Coverslip thickness" if vary == "thickness" else "IOR difference"
    plt.legend(bbox_to_anchor=(1.7, 1), loc="upper right", framealpha=1.0, title=label)
    plt.grid()

    # Save the figure in the appropriate directory based on the variation type
    folder = "coverslip_thickness" if vary == "thickness" else "coverslip_IOR"
    figures_dir = Path(__file__).resolve().parent / "figures/validation_coverslip/cross_sections" / folder
    figures_dir.mkdir(parents=True, exist_ok=True)
    if vary == "thickness":
        filename = (
            f"phase_difference_ASM_optiland_thickness_{value_label}mm_"
            f"IOR_difference_{params.coverslip_IOR - params.immersion_IOR:.3f}_{timestamp}.png"
        )
    else:
        filename = (
            f"phase_difference_ASM_optiland_thickness_{params.coverslip_thickness:g}mm_"
            f"IOR_difference_{value_label}_{timestamp}.png"
        )
    if save_fig:
        plt.savefig(figures_dir / filename, bbox_inches="tight")
    plt.show()


def compare_phase_coverslips_thickness(params: InputParams | None = None, num_points: int = 129, coverslip_thickness_range=None, save_fig: bool = False):
    """Compatibility wrapper for varying coverslip thickness."""
    return compare_phase_coverslips(
        params=params, num_points=num_points, vary="thickness",
        variation_range=coverslip_thickness_range, save_fig=save_fig,
    )

def compare_phase_coverslips_IOR(params: InputParams | None = None, num_points: int = 129, IOR_difference_range=None, save_fig: bool = False):
    """Compatibility wrapper for varying coverslip IOR difference."""
    return compare_phase_coverslips(
        params=params, num_points=num_points, vary="IOR",
        variation_range=IOR_difference_range, save_fig=save_fig,
    )

def compare_RMSE_coverslips(params: InputParams | None = None, num_points: int = 129, vary: str = "thickness", variation_range=None, save_fig: bool = False):
    """Plot the RMSE of the phase difference (ray tracing vs. ASM) as a function of
    coverslip thickness (vary="thickness") or coverslip IOR difference (vary="IOR")."""
    # Either the coverslip thickness or the IOR difference can be varied, but not both at the same time.
    if params is None:
        params = InputParams()
    if vary not in ("thickness", "IOR"):
        raise ValueError("vary must be 'thickness' or 'IOR'")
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
            else:
                params.coverslip_IOR = params.immersion_IOR + value
            # Compute the phase using both the ray tracer and the angular spectrum method (ASM) and determine the RMSE of the phase difference
            phase_setup, phase_ASM, _, _ = generate_4fcoverslip_phase(params=params, num_points=num_points)
            phase_difference = np.asarray(phase_setup - phase_ASM, dtype=float)
            rmse_values.append(float(np.sqrt(np.mean(phase_difference**2))))
    finally:
        params.coverslip_thickness = original_thickness
        params.coverslip_IOR = original_IOR

    # create and optionally save the RMSE plot
    plt.plot(values, rmse_values, ".-")
    plt.ylabel("RMSE of phase difference (rad)")
    plt.title("RMSE between ASM and ray tracing \n phase patterns with offsets removed")
    plt.grid()
    value_label = f"{values.min():g}-{values.max():g}"
    if vary == "thickness":
        plt.xlabel("Coverslip thickness (mm)")
        subdir = "coverslip_thickness_RMSE"
        filename = f"phase_RMSE_ASM_optiland_thickness_{value_label}mm_IOR_difference_{n_difference:.3f}_{timestamp}.png"
    else:
        plt.xlabel("Coverslip IOR difference")
        subdir = "coverslip_IOR_RMSE"
        filename = f"phase_RMSE_ASM_optiland_thickness_{original_thickness:g}mm_IOR_difference_{value_label}_{timestamp}.png"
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
                phase_setup, phase_ASM, _, _ = generate_4fcoverslip_phase(params=params, num_points=num_points)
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
    params.coverslip_thickness = 0.17  # Thickness of the coverslip in millimeters
    params.coverslip_IOR = 1.515  # Index of refraction of the coverslip

    # Create the optical setup
    compare_phase_coverslips_thickness(params=params, num_points=129, coverslip_thickness_range=be.linspace(0.0, 0.5, 5), save_fig=False)
    compare_phase_coverslips_IOR(params=params, num_points=129, IOR_difference_range=be.linspace(-0.5, 0.5, 5), save_fig=True)
    compare_RMSE_coverslips_thickness(params=params, num_points=129, coverslip_thickness_range=be.linspace(0.0, 0.2, 20), save_fig=False)
    compare_RMSE_coverslips_IOR(params=params, num_points=129, IOR_difference_range=be.linspace(-0.5, 0.5, 20), save_fig=True)
    compare_RMSE_thickness_IOR_colorplot(params=params, num_points=129, coverslip_thickness_range=be.linspace(0.0, 0.2, 50), IOR_difference_range=be.linspace(-0.5, 0.5, 50), save_fig=False)
