from optiland import analysis, optic, psf, wavefront, rays
from optiland.materials import IdealMaterial
from optiland.samples.objectives import ObjectiveUS008879901
from optiland.utils import globalize_coordinates, resolve_fields

from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt

# Test Optiland installation
import optiland
import optiland.backend as be

# set backend
BACKEND = "torch"  # "torch"or "numpy"
HARDWARE = "cuda"  # "cpu" or "cuda"
be.set_backend(BACKEND)
be.set_device(HARDWARE)
if BACKEND == "torch":
    be.grad_mode.enable()

be.set_precision("float64")

# Uncomment below to see which Optiland library is used
# print(f"Optiland file location: {optiland.__file__} \n")


@dataclass
class InputParams:
    """Configuration values for the optical simulation.

    Parameters:
        objective_NA (float): Numerical aperture of the objective lens.
        objective_diameter (float): Diameter of the objective lens in millimeters.
        magnification (float): Lateral magnification of the objective.
        wavelength (float): Wavelength of the illumination in micrometers.
        coverslip_thickness (float): Thickness of the coverslip in millimeters.
        coverslip_IOR (float): Refractive index of the coverslip.
        microbead_diameter (float): Diameter of the microbead in millimeters.
        immersion_IOR (float): Refractive index of the immersion medium (e.g., water).
        coverslip_presence (bool): Whether a coverslip is present in the optical path.
        second_lens_IOR (float): Refractive index of the second lens element.
        dist_lenses (float): Distance between the objective and the second lens in millimeters.
    """

    # Microscope objective parameters
    objective_NA: float = 0.82  # Numerical aperture of the objective lens
    objective_f: float = 20.0  # Focal length of the objective in millimeters
    magnification: float = 25.0  # Magnification of the objective
    wavelength: float = 882e-3  # Wavelength in micrometers
    # Sample parameters
    coverslip_thickness: float = 0.17  # Thickness of the coverslip in millimeters
    coverslip_IOR: float = 1.515  # Index of refraction of the coverslip
    microbead_diameter: float = 0.01  # Diameter of the microbead in millimeters
    immersion_IOR: float = 1.33  # Index of refraction of the medium (water)
    coverslip_presence: bool = False  # Whether the coverslip is present or not
    # Second lens parameters
    second_lens_IOR: float = 1.0  # Index of refraction of the second lens
    dist_lenses: float = (
        10.0  # Distance from the objective to the second lens in millimeters
    )

    assert (
        objective_NA <= immersion_IOR
    ), f"Objective NA must be less than or equal to the immersion medium's index of refraction. Current values: objective_NA = {objective_NA}, immersion_IOR = {immersion_IOR}"


# Helper functions
def view_complex_data(data, title=None, plot_ampl_phase=False):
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
        be.ndim(data) == 2
    ), f"Data must be a 2D array, but the provided data is a {be.ndim(data)}D array."

    if plot_ampl_phase:
        figure, axes = plt.subplots(1, 2, figsize=(12, 5))

        amplitude_plot = axes[0].imshow(be.abs(data), cmap="viridis", origin="lower")
        figure.colorbar(amplitude_plot, ax=axes[0], label="Amplitude")
        axes[0].set_xlabel("X index")
        axes[0].set_ylabel("Y index")
        axes[0].set_title("Amplitude")

        wrapped_phase = be.angle(
            data
        )  # TODO: use wrapping to enforce phase values between 0 and 2π
        phase_plot = axes[1].imshow(
            wrapped_phase, cmap="viridis", origin="lower", vmin=0, vmax=2 * be.pi
        )
        phase_colorbar = figure.colorbar(
            phase_plot, ax=axes[1], label="Phase (radians)"
        )
        phase_colorbar.set_ticks(
            [0, 2 * be.pi],
            labels=["0", r"$2\pi$"],
        )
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


def _extract_data_from_trace(trace):  # TODO typechecking
    """
    Helper function to extract data from a trace object.

    Returns the positions, directions, and optical path lengths of the rays at the last surface in the trace.
    Disregards rays with zero intensity (i.e., rays that were blocked or invalid).
    Args:
        trace: Trace object containing ray positions, directions, intensities, and optical path lengths.

    Returns:
        A tuple containing the filtered x, y, and z positions, x, y, and z direction components,
        and optical path lengths of valid rays.

    """
    trace_opl = trace.opd

    # Determine position of rays at screen
    trace_pos_x = trace.x
    trace_pos_y = trace.y
    trace_pos_z = trace.z

    # Determine direction of rays at screen
    trace_dir_x = trace.L
    trace_dir_y = trace.M
    trace_dir_z = trace.N

    # Only consider valid rays (non-zero intensity)
    mask = trace.i > 0
    trace_pos_x = trace_pos_x[mask]
    trace_pos_y = trace_pos_y[mask]
    trace_pos_z = trace_pos_z[mask]
    trace_dir_x = trace_dir_x[mask]
    trace_dir_y = trace_dir_y[mask]
    trace_dir_z = trace_dir_z[mask]
    trace_opl = trace_opl[mask]

    return (
        trace_pos_x,
        trace_pos_y,
        trace_pos_z,
        trace_dir_x,
        trace_dir_y,
        trace_dir_z,
        trace_opl,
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
        psf.numrays == psf.gird_size
    ), "This function only works when num_rays equals grid_size. TODO: make it work for other cases."

    psf_field = psf.psf_field
    # ift_psf_field = be.fft.fftshift(be.fft.ifft2(psf_field))
    ift_psf_field = be.fft.ifft2(psf_field)

    # Determine the difference between the pupil function and the inverse Fourier transform of the PSF
    difference = psf.pupils[0] - ift_psf_field

    view_complex_data(
        difference,
        title="Difference between pupil function and inverse Fourier transform of PSF",
        show_magnitude=show_magnitude,
    )

    return difference


# FUnctions that create different optical setups
def create_optical_setup(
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
    second_lens_IOR = params.second_lens_IOR
    dist_lenses = params.dist_lenses
    f_objective = params.objective_f
    objective_diameter = _compute_objective_diameter(params)

    f1 = f_objective / magnification
    f2 = f_objective

    print(f"[i]: Objective focal length: {f_objective:.2f} mm")
    print(f"[i]: First lens focal length: {f1:.2f} mm")
    print(f"[i]: Second lens focal length: {f2:.2f} mm")

    system = optic.Optic()

    # Initialize light parameters
    system.wavelengths.add(wavelength)
    system.fields.set_type(field_type="object_height")
    system.fields.add(y=0)
    # system.fields.add(y=5)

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
        surface_type="paraxial",
        f=f1
        / immersion_IOR,  # Distance is multiplied by IOR since the focal distances are defined for IOR=1
        thickness=dist_lenses,  # This is arbitrary since the light is collimated between the two lenses
        is_stop=True,
        material=IdealMaterial(n=second_lens_IOR),
    )  # Objective lens

    system.surfaces.add(
        index=2,
        surface_type="paraxial",
        f=f2
        / second_lens_IOR,  # Distance is multiplied by IOR since the focal distances are defined for IOR=1
        thickness=f2,
        material=IdealMaterial(n=second_lens_IOR),
    )  # Second lens

    system.surfaces.add(index=3, radius=be.inf)

    return system


def create_single_abbe_lens(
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
    second_lens_IOR = params.second_lens_IOR
    f_objective = params.objective_f
    objective_diameter = _compute_objective_diameter(params)

    print(f"[i]: Objective focal length: {f_objective} mm")

    system = optic.Optic()

    # Initialize light parameters
    system.wavelengths.add(wavelength)
    system.fields.set_type(field_type="angle")
    system.fields.add(y=10)

    system.set_aperture(
        aperture_type="EPD",
        value=objective_diameter / magnification,
    )  # Set the aperture to the entrance pupil diameter

    # Build the optical setup with surfaces
    system.surfaces.add(
        index=0,
        radius=be.inf,
        thickness=be.inf,
        # thickness=f_objective,
        material=IdealMaterial(n=immersion_IOR),
    )  # Starting point

    system.surfaces.add(
        index=1,
        surface_type="abbe_lens",
        f=f_objective,
        thickness=f_objective,
        is_stop=True,
        material=IdealMaterial(n=second_lens_IOR),
    )  # Objective lens

    system.surfaces.add(
        index=2, radius=be.inf, material=IdealMaterial(n=second_lens_IOR)
    )

    return system


def create_double_abbe_lens(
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
    second_lens_IOR = params.second_lens_IOR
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
        material=IdealMaterial(n=second_lens_IOR),
    )  # Objective lens

    system.surfaces.add(
        index=2,
        surface_type="abbe_lens",
        f=f2,
        thickness=f2,
        material=IdealMaterial(n=second_lens_IOR),
    )  # Second lens

    system.surfaces.add(
        index=3, radius=be.inf, material=IdealMaterial(n=second_lens_IOR)
    )

    return system


def test_collimated(n1, n2, beam_angle_x, beam_angle_y):
    """Test the pathlength of a collimated source and a single Abbe lens."""
    params = InputParams(
        objective_f=2.5,
        magnification=1.0,
        immersion_IOR=n1,
        second_lens_IOR=n2,
        wavelength=882e-3,
    )

    # Extract parameters from the InputParams dataclass
    magnification = params.magnification
    wavelength = params.wavelength
    immersion_IOR = params.immersion_IOR
    behind_lens_IOR = params.second_lens_IOR
    f_objective = params.objective_f
    objective_diameter = _compute_objective_diameter(params)

    # Create optical setup
    system = optic.Optic()

    # Initialize light parameters
    system.wavelengths.add(wavelength)

    # Create collimated beam with an angle
    system.fields.set_type(field_type="angle")
    system.fields.add(x=beam_angle_x, y=beam_angle_y)

    system.set_aperture(
        aperture_type="EPD",
        value=objective_diameter / magnification,
    )  # Set the aperture to the entrance pupil diameter

    # Build the optical setup with surfaces
    # Plane perpendicular to z-axis with collimated beam
    system.surfaces.add(
        index=0,
        radius=be.inf,
        thickness=be.inf,
        material=IdealMaterial(n=immersion_IOR),
    )

    # Abbe lens
    system.surfaces.add(
        index=1,
        surface_type="abbe_lens",
        f=f_objective,
        thickness=f_objective,
        is_stop=True,
        material=IdealMaterial(n=behind_lens_IOR),
    )

    # Screen
    system.surfaces.add(
        index=2, radius=be.inf, material=IdealMaterial(n=behind_lens_IOR)
    )

    # Uncomment when debugging
    # system.draw(xlim=(-f_objective * 2.5, f_objective * 2.5), num_rays=5)

    # Determine the field coordinates for the rays at the object plane (source)
    field = resolve_fields(system, "all")
    field = field[0].coord

    # Trace rays through system (source -> screen)
    frwrd_trace = system.trace(
        Hx=field[0], Hy=field[1], wavelength=wavelength, retain_launch=True
    )

    # Determine the starting positions and directions of the rays for OPL correction
    rays_start = frwrd_trace._launch_state

    # Determine the starting position at the front focal plane
    r0 = be.array(
        [
            rays_start.x
            - rays_start.L * (f_objective + rays_start.z) / (be.abs(rays_start.N)),
            rays_start.y
            - rays_start.M * (f_objective + rays_start.z) / (be.abs(rays_start.N)),
        ]
    )

    # Correct the OPL, since the rays are launched from a plane perpendicular to the optical axis,
    # the OPL should be the same for all rays if the starting plane is perpendicular to the beam direction
    k0 = be.array([rays_start.L, rays_start.M])
    opl_correction = n1 * be.sum(k0 * r0, axis=0)

    frwrd_trace.opd = frwrd_trace.opd + opl_correction

    (  # Extract data from traced rays
        trace_pos_x,
        trace_pos_y,
        trace_pos_z,
        trace_dir_x,
        trace_dir_y,
        trace_dir_z,
        trace_opl,
    ) = _extract_data_from_trace(frwrd_trace)

    # Uncomment the following when debugging
    # plt.figure()
    # plt.scatter(trace_pos_x, trace_pos_y)
    # plt.xlabel("x position (mm)")
    # plt.ylabel("y position (mm)")
    # plt.title("Forward trace ray positions at screen")
    # plt.grid(True)
    # plt.axis("equal")
    # plt.show()

    # Uncomment below when debugging
    # print("Tests:\n")
    # print(be.sin(be.deg2rad(beam_angle_y)) * (f_objective * n1))
    # print(rays_start.M * (f_objective * n1))
    # print(trace_pos_y)
    # print(f"Positions: {trace_pos_x}, {trace_pos_y}")

    # nan_indices = be.sum(be.isnan(trace_pos_y))
    # if nan_indices.size:
    #     print(f"Number of NaNs in trace_pos_y: {nan_indices}")
    # else:
    #     print("No NaNs in trace_pos_y")

    # Determine the difference in pathlength between the rays for forward trace
    error_threshold = 1e-6
    assert be.allclose(
        trace_opl, trace_opl[0], atol=error_threshold
    ), "Forward trace rays do not have equal pathlength."
    assert (
        be.allclose(be.std(trace_pos_x), 0, atol=error_threshold)
        and be.allclose(be.std(trace_pos_y), 0, atol=error_threshold)
        and be.allclose(be.std(trace_pos_z), 0, atol=error_threshold)
    ), "Forward trace rays do not converge to a single point on the screen."
    assert be.allclose(
        trace_dir_x**2 + trace_dir_y**2 + trace_dir_z**2,
        be.ones_like(trace_dir_x),
        atol=error_threshold,
    ), "Direction cosines do not sum to 1."
    assert be.allclose(
        trace_pos_x,
        n1 * f_objective * be.sin(be.deg2rad(beam_angle_x)),
        atol=error_threshold,
    ) and be.allclose(
        trace_pos_y,
        n1 * f_objective * be.sin(be.deg2rad(beam_angle_y)),
        atol=error_threshold,
    ), "Forward trace rays do not converge to the expected position on the screen."

    print("Passed all tests for collimated source and single Abbe lens.")


def test_pointsource(n1, n2, height_x, height_y):
    """Test the pathlength of a collimated source and a single Abbe lens."""
    params = InputParams(
        objective_f=2.5,
        magnification=1.0,
        immersion_IOR=n1,
        second_lens_IOR=n2,
        wavelength=882e-3,
    )

    # Extract parameters from the InputParams dataclass
    magnification = params.magnification
    wavelength = params.wavelength
    immersion_IOR = params.immersion_IOR
    behind_lens_IOR = params.second_lens_IOR
    f_objective = params.objective_f
    objective_diameter = _compute_objective_diameter(params)

    # Create optical setup
    system = optic.Optic()

    # Initialize light parameters
    system.wavelengths.add(wavelength)

    # Create point source at (x,y) = (0.1, 0.1) mm in object space
    system.fields.set_type(field_type="object_height")
    system.fields.add(x=height_x, y=height_y)

    system.set_aperture(
        aperture_type="EPD",
        value=objective_diameter / magnification,
    )  # Set the aperture to the entrance pupil diameter

    # Build the optical setup with surfaces
    # Point source
    system.surfaces.add(
        index=0,
        radius=be.inf,
        thickness=f_objective,
        material=IdealMaterial(n=immersion_IOR),
    )

    # Lens
    system.surfaces.add(
        index=1,
        surface_type="abbe_lens",
        f=f_objective,
        thickness=f_objective,
        is_stop=True,
        material=IdealMaterial(n=behind_lens_IOR),
    )

    # Screen
    system.surfaces.add(
        index=2, radius=be.inf, material=IdealMaterial(n=behind_lens_IOR)
    )  # Screen

    # Uncomment when debugging
    # system.draw(xlim=(-f_objective * 2.5, f_objective * 2.5), num_rays=5)

    # Determine the field coordinates for the rays at the object plane (source)
    field = resolve_fields(system, "all")
    field = field[0].coord

    # Trace rays through system (source -> screen)
    frwrd_trace = system.trace(
        Hx=field[0], Hy=field[1], wavelength=wavelength, retain_launch=True
    )
    # Determine the starting positions and directions of the rays for the OPL correction
    # rays_start = frwrd_trace._launch_state

    # Correct the OPL, since the rays land on a screen perpendicular to the optical (z-)axis.
    # The OPL should be the same for all rays if the screen is perpendicular to the outgoing beam direction
    # r0 = be.array(
    #     [
    #         rays_start.x - rays_start.L * f_objective / (be.abs(rays_start.N)),
    #         rays_start.y - rays_start.M * f_objective / (be.abs(rays_start.N)),
    #     ]
    # )
    # k0 = be.array([rays_start.L, rays_start.M])
    # opl_correction1 = n1 * be.sum(k0 * r0, axis=0)

    r = be.array(
        [
            frwrd_trace.x + f_objective * frwrd_trace.L / (be.abs(frwrd_trace.N)),
            frwrd_trace.y + f_objective * frwrd_trace.M / (be.abs(frwrd_trace.N)),
        ]
    )
    k = be.array([frwrd_trace.L, frwrd_trace.M])
    opl_correction2 = n2 * be.sum(k * r, axis=0)

    # print(f"OPL: {frwrd_trace.opd}")

    frwrd_trace.opd = frwrd_trace.opd - opl_correction2

    # print(f"OPL correction 1: {opl_correction1}")
    # print(f"OPL correction 2: {opl_correction2}")
    # print(f"OPL new: {frwrd_trace.opd}")

    # print(
    #     f"Difference between OPL and correction difference: { (opl_correction1 + opl_correction2)}"
    # )

    (
        trace_pos_x,
        trace_pos_y,
        trace_pos_z,
        trace_dir_x,
        trace_dir_y,
        trace_dir_z,
        trace_opl,
    ) = _extract_data_from_trace(frwrd_trace)

    # print(f"Ray directions at screen: {trace_dir_x}, {trace_dir_y}, {trace_dir_z}")

    # Uncomment the lines below when debugging
    # plt.figure()
    # plt.scatter(trace_dir_x, trace_dir_y)
    # plt.xlabel("x direction (mm)")
    # plt.ylabel("y direction (mm)")
    # plt.title("Ray directions at image")
    # plt.grid(True)
    # plt.axis("equal")
    # plt.show()

    # Determine the difference in pathlength between the rays for forward trace
    error_threshold = 1e-6
    assert be.allclose(
        trace_opl, trace_opl[0], atol=error_threshold
    ), "Forward trace rays do not have equal pathlength."
    assert (
        be.allclose(be.std(trace_dir_x), 0, atol=error_threshold)
        and be.allclose(be.std(trace_dir_y), 0, atol=error_threshold)
        and be.allclose(be.std(trace_dir_z), 0, atol=error_threshold)
    ), "Forward trace rays do not have the same direction."
    assert be.allclose(
        trace_dir_x, -height_x / (n2 * f_objective), atol=error_threshold
    ) and be.allclose(
        trace_dir_y, -height_y / (n2 * f_objective), atol=error_threshold
    ), "Forward trace rays do not have the expected direction."
    assert be.allclose(
        trace_dir_x**2 + trace_dir_y**2 + trace_dir_z**2,
        be.ones_like(trace_dir_x),
        atol=error_threshold,
    ), "Direction cosines do not sum to 1."
    print("Passed all tests for point source and single Abbe lens.")


def test_lens_law_positive(n1, n2):
    """Test the lens equation for a single Abbe lens with a point source."""
    params = InputParams(
        objective_f=3,
        magnification=1.0,
        immersion_IOR=n1,
        second_lens_IOR=n2,
        wavelength=882e-3,
        objective_NA=0.05,
    )

    # Extract parameters from the InputParams dataclass
    magnification = params.magnification
    wavelength = params.wavelength
    immersion_IOR = params.immersion_IOR
    second_lens_IOR = params.second_lens_IOR
    f_objective = params.objective_f
    objective_diameter = _compute_objective_diameter(params)

    # Define object distance
    s1 = 2.6 * f_objective
    # Predicted image distance using the lens law
    # s2 = n2 * f_objective + (n1 * n2 * f_objective**2) / (s1 - n1 * f_objective)
    s2 = f_objective + (n1 * n2 * f_objective**2) / (s1 - f_objective)
    # Note: reduces to s2 = 1 / ((1 / f_objective) - (1 / s1)) if n1=n2=1

    # Create optical setup
    system = optic.Optic()

    # Initialize light parameters
    system.wavelengths.add(wavelength)

    # Create point source at (x,y) = (0.0, 0.5) mm in object space
    height_x, height_y = 0.0, 0.5
    system.fields.set_type(field_type="object_height")
    system.fields.add(x=height_x, y=height_y)

    system.set_aperture(
        aperture_type="EPD",
        value=objective_diameter / magnification,
    )  # Set the aperture to the entrance pupil diameter

    # Build the optical setup with surfaces
    system.surfaces.add(
        index=0,
        radius=be.inf,
        thickness=s1,
        # thickness=f_objective,
        material=IdealMaterial(n=immersion_IOR),
    )  # Starting point

    system.surfaces.add(
        index=1,
        surface_type="abbe_lens",
        f=f_objective,
        thickness=s2,
        is_stop=True,
        material=IdealMaterial(n=second_lens_IOR),
    )  # Objective lens

    system.surfaces.add(
        index=2, radius=be.inf, material=IdealMaterial(n=second_lens_IOR)
    )  # Screen

    # Uncomment when debugging
    # system.draw()

    # Determine the field coordinates for the rays at the object plane (source)
    field = resolve_fields(system, "all")
    field = field[0].coord

    # Trace the two sequences
    frwrd_trace = system.trace(Hx=field[0], Hy=field[1], wavelength=wavelength)
    (
        trace_pos_x,
        trace_pos_y,
        trace_pos_z,
        trace_dir_x,
        trace_dir_y,
        trace_dir_z,
        trace_opl,
    ) = _extract_data_from_trace(frwrd_trace)

    # Determine the difference in pathlength between the rays for forward trace
    # The lens is not perfect here, since it is an infiinity-corrected lens
    # Hence, a lower threshold is used
    error_threshold_1 = 1e-2
    error_threshold_2 = 1e-3
    error_threshold_3 = 1e-6
    assert be.allclose(
        trace_opl,
        be.ones_like(trace_opl) * trace_opl[0],
        atol=error_threshold_1,
        rtol=0,
    ), "Forward trace rays do not have equal pathlength."
    assert (
        be.allclose(
            trace_pos_x,
            be.ones_like(trace_pos_x) * trace_pos_x[0],
            atol=error_threshold_2,
            rtol=0,
        )
        and be.allclose(
            trace_pos_y,
            be.ones_like(trace_pos_y) * trace_pos_y[0],
            atol=error_threshold_2,
            rtol=0,
        )
        and be.allclose(
            trace_pos_z,
            be.ones_like(trace_pos_z) * trace_pos_z[0],
            atol=error_threshold_2,
            rtol=0,
        )
    ), "Forward trace rays do not converge to a single point on the screen."
    assert be.allclose(
        trace_dir_x**2 + trace_dir_y**2 + trace_dir_z**2,
        be.ones_like(trace_dir_x),
        atol=error_threshold_3,
        rtol=0,
    ), "Direction cosines do not sum to 1."
    print("Passed all tests for lens law with a single Abbe lens.")


def test_4f_system(n1, n2, angle_x, angle_y):
    """Test the 4f system with two Abbe lenses."""
    params = InputParams(
        objective_f=3,
        magnification=1.0,
        immersion_IOR=n1,
        second_lens_IOR=n2,
        wavelength=882e-3,
        objective_NA=0.05,
    )

    # Extract parameters from the InputParams dataclass
    wavelength = params.wavelength
    immersion_IOR = params.immersion_IOR
    second_lens_IOR = params.second_lens_IOR
    second_lens_IOR = params.second_lens_IOR

    system = optic.Optic()

    # Scale the focal lengths of the lenses based on the magnification
    f1 = 0.5
    f2 = 0.25
    mag = -f1 / f2  # Magnification of the 4f system

    system = optic.Optic()

    # Initialize light parameters
    system.wavelengths.add(wavelength)
    system.fields.set_type(field_type="angle")
    system.fields.add(x=angle_x, y=angle_y)

    system.set_aperture(
        aperture_type="EPD", value=0.01
    )  # Set the aperture to the entrance pupil diameter

    # Build the optical setup with surfaces
    system.surfaces.add(
        index=0,
        thickness=be.inf,
        material=IdealMaterial(n=immersion_IOR),
    )  # Starting point

    system.surfaces.add(
        index=1,
        surface_type="abbe_lens",
        f=f1,
        thickness=f1 + f2,
        is_stop=True,
        material=IdealMaterial(n=second_lens_IOR),
    )  # Objective lens

    system.surfaces.add(
        index=2,
        surface_type="abbe_lens",
        f=f2,
        thickness=f2,
        material=IdealMaterial(n=immersion_IOR),
    )  # Second lens

    system.surfaces.add(index=3, radius=be.inf, material=IdealMaterial(n=immersion_IOR))

    # Uncomment when debugging
    # system.draw(num_rays=5)

    # Determine the field coordinates for the rays at the object plane (source)
    field = resolve_fields(system, "all")
    field = field[0].coord

    # Trace the two sequences
    frwrd_trace = system.trace(
        Hx=field[0], Hy=field[1], wavelength=wavelength, retain_launch=True
    )

    # Only take valid rays
    (
        trace_pos_x,
        trace_pos_y,
        trace_pos_z,
        trace_dir_x,
        trace_dir_y,
        trace_dir_z,
        trace_opl,
    ) = _extract_data_from_trace(frwrd_trace)

    # Extract the initial ray state
    rays_start = frwrd_trace._launch_state

    # Calculate ray position at front focal plane
    # Note: rays start not exactly at the lens
    surface_1_x = rays_start.x - (f1 + rays_start.z) * rays_start.L / be.abs(
        rays_start.N
    )
    surface_1_y = rays_start.y - (f1 + rays_start.z) * rays_start.M / be.abs(
        rays_start.N
    )

    # Take initial rays (only the ones that are not extinguished) TODO: we want rays at FP1, not the lens
    surface_1_mask = frwrd_trace.i > 0
    surface_1_x = surface_1_x[surface_1_mask]
    surface_1_y = surface_1_y[surface_1_mask]

    # nan_indices = be.flatnonzero(be.isnan(surface_1_y))
    # if nan_indices.size:
    #     print(f"NaNs in surface_1_y at indices: {len(nan_indices)}")
    # else:
    #     print("No NaNs in surface_1_y")

    # print(f"Ray positions at surface 1 (x, y, z): {surface_1_x}, {surface_1_y}")
    # print(f"Ray postitions at screen: {mag * trace_pos_x}, {mag *trace_pos_y}")

    # print(
    #     f"Difference in ray positions at surface 1 and screen: {surface_1_x - mag *trace_pos_x}, {surface_1_y - mag * trace_pos_y}"
    # )

    # expected = mag * be.sin(be.deg2rad(angle_y))
    # print("trace_dir_y, first 3:", trace_dir_y[:3])
    # print("mag*sin(angle_y):", expected)
    # print("ratio trace_dir_y / (mag*sin):", be.mean(trace_dir_y / expected))
    # print(
    #     "ratio trace_dir_y / (immersion_IOR*mag*sin):",
    #     be.mean(trace_dir_y / (immersion_IOR * expected)),
    # )

    # Determine the difference in pathlength between the rays for forward trace
    error_threshold = 1e-6
    assert be.allclose(
        trace_dir_y,
        (mag * be.sin(be.deg2rad(angle_y))) * be.ones_like(trace_dir_y),
        atol=error_threshold,
    ) and be.allclose(
        trace_dir_x,
        (mag * be.sin(be.deg2rad(angle_x))) * be.ones_like(trace_dir_x),
        atol=error_threshold,
    ), "The direction of the rays is not the expected value."
    assert be.allclose(
        surface_1_x, mag * trace_pos_x, atol=error_threshold
    ) and be.allclose(
        surface_1_y, mag * trace_pos_y, atol=error_threshold
    ), "The ray position is not correctly scaled by the magnification of the 4f system."
    assert be.allclose(
        be.std(trace_opl), 0, atol=error_threshold
    ), "Forward trace rays do not have equal pathlength."
    assert be.allclose(
        trace_dir_x**2 + trace_dir_y**2 + trace_dir_z**2,
        be.ones_like(trace_dir_x),
        atol=error_threshold,
    ), "Direction cosines do not sum to 1."
    print("Passed all tests for 4f system with two Abbe lenses.")


if __name__ == "__main__":
    # Initialize input parameters
    # params = InputParams()
    # params.wavelength = 882e-3  # Wavelength in micrometers
    # params.magnification = 1
    # params.second_lens_IOR = 1.0  # Index of refraction of the second lens
    # params.immersion_IOR = 1.0  # Index of refraction of the immersion medium (water)
    # params.objective_NA = 0.8
    # params.objective_f = 10.0  # Focal length of the objective lens in millimeters

    n1, n2 = 1.0, 1.0
    angle_x, angle_y = 0.0, 0.0
    test_collimated(n1, n2, angle_x, angle_y)

    n1, n2 = 1.0, 1.0
    angle_x, angle_y = 0.0, 20
    test_collimated(n1, n2, angle_x, angle_y)

    n1, n2 = 1.2, 1.6
    angle_x, angle_y = 0.0, 0.0
    test_collimated(n1, n2, angle_x, angle_y)

    n1, n2 = 1.2, 1.6
    angle_x, angle_y = 0.0, 20
    test_collimated(n1, n2, angle_x, angle_y)

    n1, n2 = 1.0, 1.0
    height_x, height_y = 0.0, 0.0
    test_pointsource(n1, n2, height_x, height_y)

    n1, n2 = 1.6, 1.2
    height_x, height_y = 0.0, 0.0
    test_pointsource(n1, n2, height_x, height_y)

    n1, n2 = 1.0, 1.0
    height_x, height_y = 0.0, 0.5
    test_pointsource(n1, n2, height_x, height_y)

    n1, n2 = 1.6, 1.2
    height_x, height_y = 0.0, 0.5
    test_pointsource(n1, n2, height_x, height_y)

    n1, n2 = 1.0, 1.0
    test_lens_law_positive(n1, n2)

    n1, n2 = 1.0, 1.5
    test_lens_law_positive(n1, n2)

    n1, n2 = 1.5, 1.0
    test_lens_law_positive(n1, n2)

    n1, n2, angle_x, angle_y = 1.0, 1.0, 0.0, 0.0
    test_4f_system(n1, n2, angle_x, angle_y)

    n1, n2, angle_x, angle_y = 1.2, 0.9, 0.0, 0.0
    test_4f_system(n1, n2, angle_x, angle_y)

    n1, n2, angle_x, angle_y = 0.9, 1.2, 0.0, 0.0
    test_4f_system(n1, n2, angle_x, angle_y)

    n1, n2, angle_x, angle_y = 1.0, 1.0, 0.0, 10.0
    test_4f_system(n1, n2, angle_x, angle_y)

    n1, n2, angle_x, angle_y = 0.9, 1.2, 0.0, 10.0
    test_4f_system(n1, n2, angle_x, angle_y)

    n1, n2, angle_x, angle_y = 1.2, 0.9, 0.0, 10.0
    test_4f_system(n1, n2, angle_x, angle_y)

    # Create the optical setup
    # optical_setup = create_double_abbe_lens(
    #     params=params
    # )
    # optical_setup = create_single_abbe_lens(params=params)
    # optical_setup = ObjectiveUS008879901()
    # optical_setup.info()

    # Add polarization to test vectorial Huygens
    # state = rays.PolarizationState(is_polarized=False)
    # optical_setup.updater.set_polarization(state)

    # View setup
    # optical_setup.draw(num_rays=11)
    # plt.show()

    # # Inspect wavefront error via ray fan
    # rayfan = analysis.RayFan(
    #     optical_setup,
    #     wavelengths=[params.wavelength],
    #     fields=(0, 0),
    # )
    # rayfan.view()
    # plt.show()

    # opd_fan = wavefront.OPD(optical_setup, wavelength=params.wavelength, field=(0, 0))
    # opd_fan.view()
    # plt.show()

    # # Compute the PSF
    # psf_setup = psf.HuygensPSF(
    #     optical_setup,
    #     field=(0, 0),
    #     wavelength=params.wavelength,
    #     num_rays=25,
    #     grid_size=100,
    # )
    # print(f"Strehl ratio: {psf_setup.strehl_ratio():.5f}")
    # psf_setup.view(projection="2d")
    # plt.show()

    # norm_fac = psf_setup._get_normalization() / 100
    # norm_fac = be.sqrt(norm_fac)

    # view_complex_data(
    #     psf_setup.psf_field / norm_fac, title="PSF Field", plot_ampl_phase=True
    # )
    # view_complex_data(psf_setup.pupils[0], title="Pupil Field", plot_ampl_phase=True)

    # diff_psfs = psf_setup.psf - (be.abs(psf_setup.psf_field / norm_fac)) ** 2

    # plt.figure()
    # plt.imshow(diff_psfs, cmap="viridis", origin="lower")
    # plt.colorbar(label="PSF difference")
    # plt.title("Difference between PSFs")
    # plt.show()

    # # difference = compare_psf_to_pupil(psf=psf_setup, show_magnitude=True)
    # ift_psf_field = be.fft.fftshift(be.fft.fft2(psf_setup.psf_field))
    # view_complex_data(
    #     ift_psf_field, title="Inverse Fourier Transform of PSF", plot_ampl_phase=True
    # )
