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
def create_defocus_objective(params: InputParams = InputParams(), defocus_distance: float = 0.0):
    """
    Generate a phase pattern for a 4f system with a defocus distance. The defocus distance can be positive or negative, resulting in a phase shift in the PSF.
    The setup is as follows: 4f system, immersion medium, sample. The medium in which the sample is immersed is assumed to be the same as the immersion medium.

    The defocus distance is applied to the sample plane, resulting in a phase shift in the PSF.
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
        thickness=f1 + defocus_distance,
        material=IdealMaterial(n=immersion_IOR),
    )  # Starting point with defocus

    system.surfaces.add(
        index=1,
        surface_type="abbe_lens",
        f=f1,
        thickness=f1,
        is_stop=True,
        material=IdealMaterial(n=immersion_IOR),
    )  # Objective lens

    system.surfaces.add(index=2, radius=be.inf, material=IdealMaterial(n=immersion_IOR))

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

    # TODO: assert that the cover slip thickness < f1
    system = optic.Optic()

    # Initialize light parameters
    system.wavelengths.add(wavelength)
    system.fields.set_type(field_type="object_height")
    system.fields.add(y=0)

    system.set_aperture(
        aperture_type="EPD",
        value=params.objective_NA * 2 * f1,  # Since f1 is scaled with 1/magnification, the aperture should also be scaled accordingly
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
    assert (num_points % 2) == 1, "num_points must be an odd number to ensure a central point in the grid."
    # Create an optical system
    # optical_setup = create_cover_slip_4f_system(params=params) #if params.coverslip_thickness > 0 or params.coverslip_IOR != params.immersion_IOR else create_4f_system(params=params)
    defocus_factor = params.defocus_factor
    optical_setup = create_defocus_objective(params=params, defocus_distance=defocus_factor*params.objective_f/params.magnification)

    # Set ray aimer
    optical_setup.ray_tracer.set_aiming(mode="robust", max_iter=20, tol=1e-9)
    
    # Determine the input field 
    field = resolve_fields(optical_setup, "all")
    field = field[0].coord

    # Determine the OPD 
    N = num_points
    u_array = np.linspace(-1, 1, N)
    X, Y = np.meshgrid(u_array, u_array, indexing="xy")
    r = np.hypot(X, Y)

    R = _compute_objective_diameter(params) / 2     # physical lens radius
    f1 = params.objective_f / params.magnification  # source-to-lens distance
    sin_max = params.objective_NA / params.immersion_IOR

    # Keep only the in-pupil points
    inside = r <= 1.0
    Xi, Yi = X[inside], Y[inside]

    # Sample points in entrance pupil points such that rays are sampled uniformly in the back focal plane
    PX_in = f1 * be.tan(be.arcsin(-Xi * sin_max)) / R
    PY_in = f1 * be.tan(be.arcsin(-Yi * sin_max)) / R

    # Edge check: in-pupil points must map inside the physical lens
    max_rho = np.max(np.hypot(PX_in, PY_in))
    if max_rho > 1.0 + 1e-9:
        raise ValueError(
            f"Edge maps to {max_rho:.4f} of the lens radius. "
            f"Use sin_max = R / sqrt(R^2 + f1^2) = {R / np.sqrt(R**2 + f1**2):.4f}."
        )

    # Reference from the chief ray
    chief = optical_setup.trace_generic(Px=0.0, Py=0.0, Hx=field[0], Hy=field[1], wavelength=params.wavelength)
    opd_ref = float(be.to_numpy(chief.opd).ravel()[0])

    # Trace only the in-pupil points
    # rays = optical_setup.trace_generic(Px=Xi, Py=Yi, Hx=field[0], Hy=field[1], wavelength=params.wavelength)
    # rays = optical_setup.trace(Hx=field[0], Hy=field[1], wavelength=params.wavelength, num_rays=num_points, distribution="uniform")
    rays = optical_setup.trace_generic(Px=PX_in, Py=PY_in, Hx=field[0], Hy=field[1], wavelength=params.wavelength)
    opd_in = np.asarray(be.to_numpy(rays.opd)).ravel()

    # Scatter back onto a square grid, rays outside the pupil stay NaN
    opd_full = np.full(X.shape, np.nan)
    opd_full[inside] = opd_in - opd_ref

    setup_phase_map = 2 * np.pi * opd_full / (params.wavelength * 1e-3)
    pupil_x = X

    setup_opd = wavefront.OPD(optical_setup, field=(field[0], field[1]), wavelength=params.wavelength, afocal=True, distribution="uniform", num_rays=num_points)
    setup_opd.view()
    setup_opd = setup_opd.generate_opd_map()
    print(setup_opd)
    # setup_phase_map = 2 * np.pi * setup_opd["z"]
    
    # Generate phase pattern for coverslip aberration correction
    ASM_phase = propagation(
        shape=(num_points, num_points),
        extent=2,
        wavelength=params.wavelength * u.um,
        numerical_aperture=params.objective_NA,
        distance=defocus_factor* params.objective_f * u.mm,
        refractive_index=params.immersion_IOR,
    )
    # ASM_phase = cover_slip_aberration_phase_pattern(
    #     pupil_shape = (num_points, num_points),
    #     pupil_extent = 2,
    #     numerical_aperture = params.objective_NA,
    #     wavelength = params.wavelength * u.um,
    #     expected_index = params.coverslip_IOR,
    #     expected_plate_thickness = 0.0 * u.mm,
    #     aberration_index = params.coverslip_IOR,
    #     aberration_thickness = params.coverslip_thickness * u.mm,
    #     refractive_index_medium = params.immersion_IOR,
    # )
    # ASM_phase = radial_pca_aberration_correction(
    #     pupil_shape=(num_points, num_points),
    #     wavelength=params.wavelength * u.um,
    #     numerical_aperture=params.objective_NA,
    #     extent=2,
    #     expected_index=params.coverslip_IOR,
    #     expected_plate_thickness=0.0 * u.mm,
    #     refractive_index_medium=params.immersion_IOR,
    #     n_start=1,
    #     n_end=1.99,
    #     n_steps=50,
    #     plate_thickness_start=0.0 * u.mm,
    #     plate_thickness_end=params.coverslip_thickness * u.mm * 1.2,
    #     plate_thickness_steps=50,
    # )
    
    ASM_phase_map = ASM_phase*disk((num_points, num_points), radius=1, extent=2)
    # Subtract offset from pupil if present
    if be.sum(ASM_phase_map) != 0:
        center_ASM_phase = ASM_phase_map[int((num_points // 2) + 1), int((num_points // 2) + 1)]
        ASM_phase_map[np.isfinite(ASM_phase_map) & (ASM_phase_map != 0)] = ASM_phase_map[np.isfinite(ASM_phase_map) & (ASM_phase_map != 0)] - center_ASM_phase
    # ASM_phase_map = ASM_phase_map*disk((num_points, num_points), radius=1, extent=2)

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

    # Subtract offset from both phase patterns to center them around zero
    # ASM_phase_section = ASM_phase_section - be.min(ASM_phase_section)

    # For debugging purposes, visualize the cross-section of the phase patterns from both methods
    # plt.figure(figsize=(5, 5))
    # plt.plot(pupil_x, ASM_phase_section, label=r"$\varphi_{\text{ASM}}$", color="blue")
    # plt.plot(pupil_x, setup_phase_section, label=r"$\varphi_{\text{optiland}}$", color="orange")
    # plt.title("Phase pattern from 4f system with coverslip")
    # plt.legend()
    # plt.xlabel("Pupil x (-)")
    # plt.ylabel(r"$\varphi$ (rad)")
    # plt.show()

    return setup_phase_section, ASM_phase_section, pupil_x, setup_phase_map

def generate_coverslip_phase(params: InputParams = InputParams(), num_points: int = 129):
    assert (num_points % 2) == 1, "num_points must be an odd number to ensure a central point in the grid."
    # Create an optical system
    optical_setup = create_cover_slip_4f_system(params=params) #if params.coverslip_thickness > 0 or params.coverslip_IOR != params.immersion_IOR else create_4f_system(params=params)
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

def check_angle_mapping(params, f1, R, num_points=41):
    """
    Compare the lens-hit radius of a point source at distance f1 against the
    two candidate mappings from angle to normalized pupil coordinate.

    f1 : source-to-lens distance (geometric, in the same units as R)
    R  : physical lens (entrance pupil) radius
    """
    # Normalized pupil coordinates on a 1D line through the center (x only)
    x = np.linspace(-1, 1, num_points)

    # Physical hit point on the lens for each pupil coordinate
    rho = x * R

    # True ray angle in the source region: the ray leaves the on-axis
    # source at distance f1 and hits the lens at radius rho
    theta_true = np.arctan2(np.abs(rho), f1)

    theta_max = np.arctan2(R, f1)

    # Normalized angle coordinates under each mapping
    x_tan = np.tan(theta_true) / np.tan(theta_max)  # linear in tan (geometry)
    x_sin = np.sin(theta_true) / np.sin(theta_max)  # linear in sin (ASM assumption)

    # Sign-preserving versions for comparison with x
    x_tan = np.sign(x) * x_tan
    x_sin = np.sign(x) * x_sin

    print("max |x - x_tan| =", np.max(np.abs(x - x_tan)))
    print("max |x - x_sin| =", np.max(np.abs(x - x_sin)))

    return x, x_tan, x_sin

def compare_wavefront(params: InputParams = InputParams(), num_points: int = 129):
    assert (num_points % 2) == 1, "num_points must be an odd number to ensure a central point in the grid."
    # Create an optical system
    optical_setup = create_cover_slip_4f_system(params=params) #if params.coverslip_thickness > 0 or params.coverslip_IOR != params.immersion_IOR else create_4f_system(params=params)
    defocus_factor = params.defocus_factor
    # Create the optical setup
    # compare_phase_coverslips_thickness(params=params, num_points=num_points, coverslip_thickness_range=be.linspace(0.0, 0.5, 5), use_relative_diff=False, save_fig=True)
    # compare_phase_defocus(params=params, num_points=num_points, defocus_factor_range=be.linspace(-0.1, 0.1, 5), use_relative_diff=False, save_fig=False)
    # compare_phase_coverslips_IOR(params=params, num_points=num_points, IOR_difference_range=be.linspace(-0.5, 0.5, 5), save_fig=True)
    # compare_RMSE_coverslips_thickness(params=params, num_points=num_points, coverslip_thickness_range=be.linspace(0.0, 0.5, 20), save_fig=False)
    # compare_RMSE_coverslips_IOR(params=params, num_points=num_points, IOR_difference_range=be.linspace(-0.5, 0.5, 20), save_fig=False)
    # compare_RMSE_thickness_IOR_colorplot(params=params, num_points=num_points, coverslip_thickness_range=be.linspace(0.0, 0.2, 50), IOR_difference_range=be.linspace(-0.5, 0.5, 50), save_fig=True)
    # x, x_tan, x_sin = check_angle_mapping(params, f1=params.objective_f, R=_compute_objective_diameter(params)/2, num_points=41)
    # optical_setup = create_defocus_objective(params=params, defocus_distance=defocus_factor*params.objective_f/params.magnification)
    optical_setup.draw(num_rays=5)

    # Set ray aimer
    optical_setup.ray_tracer.set_aiming(mode="robust", max_iter=20, tol=1e-9)
    
    # Determine the input field 
    field = resolve_fields(optical_setup, "all")
    field = field[0].coord

    setup_opd = wavefront.OPD(optical_setup, field=(field[0], field[1]), wavelength=params.wavelength, afocal=True, distribution="uniform", num_rays=num_points)
    setup_opd = setup_opd.generate_opd_map(num_points)
    
    # Remove NaN values from OPD map
    pupil_mask = np.isfinite(setup_opd["z"])
    setup_phase_mask = np.where(pupil_mask, setup_opd["z"], 0.0)
    setup_phase_map = - 2 * np.pi * setup_phase_mask
    pupil_x = setup_opd["x"]

    # Check position of the back focal plane and last surface
    back_focal_plane_loc = optical_setup.surfaces.surfaces[-1].z
    entrance_pupil_loc = optical_setup.paraxial.entrance_pupil_point_gcs()
    print(f"BFP z-position: {back_focal_plane_loc}, entrance pupil z-position: {entrance_pupil_loc[-1][0]}")
    print(f"Distance between back focal plane and entrance pupil: {back_focal_plane_loc - entrance_pupil_loc[-1][0]} mm")
    print(f" Distance betwen BFP and lens: {back_focal_plane_loc - optical_setup.surfaces.surfaces[-3].z} mm, focal length: {params.objective_f} mm")

    # Add a correction such that the coords of the pupil are the same for the pupil coords of optiland
    coord_extent = 0 #2 / (num_points - 1)

    ASM_grid = coordinate_range(num_points, extent=2+coord_extent)
    ASM_pupil_x = ASM_grid[0].T
    print(f"Number of non-zero differences in the pupil x coordinates: {np.sum(pupil_x[0] - ASM_pupil_x[0] != 0 )}")
    
    plt.figure(figsize=(5, 5))
    plt.plot(pupil_x[0] - ASM_pupil_x[0], ".-")
    # plt.plot(pupil_x[0], ASM_pupil_x[0], ".-")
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
    # plt.plot(pupil_x, ASM_phase_section, label=r"$\varphi_{\text{ASM}}$", color="blue")
    # plt.plot(pupil_x, setup_phase_section, label=r"$\varphi_{\text{optiland}}$", color="orange")
    plt.plot(pupil_x, setup_phase_section - ASM_phase_section, label=r"$\varphi_{\text{optiland}}$ - $\varphi_{\text{ASM}}$", color="blue")
    plt.title(f"Phase patterns for {params.coverslip_thickness:.2f} mm \n aberration coverslip thickness")
    plt.legend()
    plt.xlabel("Pupil x (-)")
    plt.ylabel(r"$\varphi$ (rad)")
    plt.show()

def create_optical_system(params: InputParams = InputParams(), lens_type="abbe_lens"):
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

    # TODO: assert that the cover slip thickness < f1
    system = optic.Optic()

    # Initialize light parameters
    system.wavelengths.add(wavelength)
    system.fields.set_type(field_type="object_height")
    system.fields.add(y=0)

    system.set_aperture(
        aperture_type="EPD",
        value=params.objective_NA * 2 * f1,  # Since f1 is scaled with 1/magnification, the aperture should also be scaled accordingly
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
        surface_type=lens_type,
        f=f1,
        thickness=f1,
        material=IdealMaterial(n=immersion_IOR),
    )  # Objective lens

    # Screen surface at the BFP
    system.surfaces.add(index=4, radius=be.inf, material=IdealMaterial(n=immersion_IOR), thickness=0, is_stop=True)
    system.surfaces.add(index=5, radius=be.inf, material=IdealMaterial(n=immersion_IOR))

    return system
@profile
def OPD_abbe_lens(params: InputParams, lens_type: str = "abbe_lens"):
    # Create an optical system with a coverslip
    optical_setup = create_optical_system(params=params, lens_type=lens_type)

    # Determine the input field
    field = resolve_fields(optical_setup, "all")
    field = field[0].coord

    # Compute the OPD using the wavefront module
    setup_opd = wavefront.OPD(optical_setup, field=(field[0], field[1]), wavelength=params.wavelength, afocal=True, distribution="uniform", num_rays=129)
    opd_map = setup_opd.generate_opd_map(num_points=129)

    return opd_map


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

    OPD_abbe_lens(params=params, lens_type="abbe_lens")

    