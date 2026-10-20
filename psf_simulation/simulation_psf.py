from optiland import analysis, optic, psf, wavefront, rays
from optiland.materials import IdealMaterial
from optiland.samples.objectives import ObjectiveUS008879901
from optiland.utils import globalize_coordinates

from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt

# Test Optiland installation
import optiland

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
    ), "Objective NA must be less than or equal to the immersion medium's index of refraction. Current values: objective_NA = {}, immersion_IOR = {}".format(
        objective_NA, immersion_IOR
    )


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
        ), "Title must be a string, but the provided title is a {}.".format(
            type(title).__name__
        )

    assert (
        np.ndim(data) == 2
    ), "Data must be a 2D array, but the provided data is a {}D array.".format(
        np.ndim(data)
    )

    if plot_ampl_phase:
        figure, axes = plt.subplots(1, 2, figsize=(12, 5))

        amplitude_plot = axes[0].imshow(np.abs(data), cmap="viridis", origin="lower")
        figure.colorbar(amplitude_plot, ax=axes[0], label="Amplitude")
        axes[0].set_xlabel("X index")
        axes[0].set_ylabel("Y index")
        axes[0].set_title("Amplitude")

        wrapped_phase = np.angle(
            data
        )  # TODO: use wrapping to enforce phase values between 0 and 2π
        phase_plot = axes[1].imshow(
            wrapped_phase, cmap="viridis", origin="lower", vmin=0, vmax=2 * np.pi
        )
        phase_colorbar = figure.colorbar(
            phase_plot, ax=axes[1], label="Phase (radians)"
        )
        phase_colorbar.set_ticks(
            [0, 2 * np.pi],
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
    real_plot = axes[0].imshow(np.real(data), cmap=cmap_str, origin="lower")
    figure.colorbar(real_plot, ax=axes[0], label="Real component")
    axes[0].set_xlabel("X index")
    axes[0].set_ylabel("Y index")
    axes[0].set_title("Real component")

    # Plot imaginary component of the data
    imaginary_plot = axes[1].imshow(np.imag(data), cmap=cmap_str, origin="lower")
    figure.colorbar(imaginary_plot, ax=axes[1], label="Imaginary component")
    axes[1].set_xlabel("X index")
    axes[1].set_ylabel("Y index")
    axes[1].set_title("Imaginary component")

    # Plot absolute magnitude of the data
    magnitude = np.real(data * np.conj(data))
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
    # return params.objective_diameter * params.immersion_IOR / (2 * params.objective_NA)
    return (
        2
        * params.objective_f
        * np.tan(np.arcsin(params.objective_NA / params.immersion_IOR))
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
    # ift_psf_field = np.fft.fftshift(np.fft.ifft2(psf_field))
    ift_psf_field = np.fft.ifft2(psf_field)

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

    print("[i]: Objective focal length: {:.2f} mm".format(f_objective))
    print("[i]: First lens focal length: {:.2f} mm".format(f1))
    print("[i]: Second lens focal length: {:.2f} mm".format(f2))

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
        thickness=f1,  # Distance is multiplied by IOR since the focal distances are defined for IOR=1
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

    system.surfaces.add(index=3, radius=np.inf)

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

    print("[i]: Objective focal length: {:.2f} mm".format(f_objective))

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
        radius=np.inf,
        thickness=np.inf,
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

    system.surfaces.add(index=2, radius=np.inf)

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

    print("[i]: Objective focal length: {:.2f} mm".format(f_objective))
    print("[i]: First lens focal length: {:.2f} mm".format(f1))
    print("[i]: Second lens focal length: {:.2f} mm".format(f2))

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
        thickness=f1,  # Distance is multiplied by IOR since the focal distances are defined for IOR=1
        material=IdealMaterial(n=immersion_IOR),
    )  # Starting point

    system.surfaces.add(
        index=1,
        surface_type="abbe_lens",
        f=f1,  # Distance is multiplied by IOR since the focal distances are defined for IOR=1
        thickness=f1 + f2,
        is_stop=True,
        material=IdealMaterial(n=second_lens_IOR),
    )  # Objective lens

    system.surfaces.add(
        index=2,
        surface_type="abbe_lens",
        f=f2,  # Distance is multiplied by IOR since the focal distances are defined for IOR=1
        thickness=f2,
        material=IdealMaterial(n=second_lens_IOR),
    )  # Second lens

    system.surfaces.add(index=3, radius=np.inf)

    return system


def test_collimated(n1, n2):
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

    # Create collimated beam with an angle of 0.5 degrees in the y-direction
    beam_angle_x = 0.0
    beam_angle_y = 5.0

    system.fields.set_type(field_type="angle")
    system.fields.add(x=beam_angle_x, y=beam_angle_y)

    system.set_aperture(
        aperture_type="EPD",
        value=objective_diameter / magnification,
    )  # Set the aperture to the entrance pupil diameter

    # Build the optical setup with surfaces
    system.surfaces.add(
        index=0,
        radius=np.inf,
        thickness=np.inf,
        # thickness=f_objective,
        material=IdealMaterial(n=immersion_IOR),
    )  # Starting point

    system.surfaces.add(
        index=1,
        surface_type="abbe_lens",
        f=f_objective,
        thickness=f_objective,
        is_stop=True,
        material=IdealMaterial(n=behind_lens_IOR),
    )  # Objective lens

    system.surfaces.add(index=2, radius=np.inf)  # Screen

    # Uncomment when debugging
    # system.draw()

    # Define the trace sequence (source -> screen)
    frwrd_seq = system.add_sequence("forward", steps=[0, 1, 2])

    # Trace the two sequences
    frwrd_trace = frwrd_seq.trace(Hx=0, Hy=0, wavelength=wavelength)
    (
        trace_pos_x,
        trace_pos_y,
        trace_pos_z,
        trace_dir_x,
        trace_dir_y,
        trace_dir_z,
        trace_opl,
    ) = _extract_data_from_trace(frwrd_trace)

    # Convert the ray positions to global coordinates TODO get it working
    # ref_surface = system.surfaces[
    #     2
    # ]  # Reference surface is the last surface in the sequence
    # frwrd_pos_x, frwrd_pos_y, frwrd_pos_z = globalize_coordinates(
    #     ref_surface, frwrd_pos_x, frwrd_pos_y, frwrd_pos_z
    # )

    print(f"Forward trace positions: {trace_pos_x}, {trace_pos_y}, {trace_pos_z}")

    # Uncomment the following when debugging
    plt.figure()
    plt.scatter(trace_pos_x, trace_pos_y)
    plt.xlabel("x position (mm)")
    plt.ylabel("y position (mm)")
    plt.title("Forward trace ray positions at screen")
    plt.grid(True)
    plt.axis("equal")
    plt.show()

    # Determine the difference in pathlength between the rays for forward trace
    error_threshold = 1e-6
    assert (
        np.abs(np.std(trace_opl)) < error_threshold
    ), "Forward trace rays do not have equal pathlength."
    assert (
        np.abs(np.std(trace_pos_x)) < error_threshold
        and np.abs(np.std(trace_pos_y)) < error_threshold
        and np.abs(np.std(trace_pos_z)) < error_threshold
    ), "Forward trace rays do not converge to a single point on the screen."
    assert (
        trace_dir_x**2 + trace_dir_y**2 + trace_dir_z**2 - np.ones_like(trace_dir_x)
        < error_threshold
    ).all(), "Direction cosines do not sum to 1."

    # TODO: somehow extract global lateral coordinates
    # assert (
    #     np.abs(
    #         np.mean(trace_pos_x) - f_objective * n2 * np.sin(np.deg2rad(beam_angle_x))
    #     )
    #     < error_threshold
    #     and np.abs(
    #         np.mean(trace_pos_y) - f_objective * n2 * np.sin(np.deg2rad(beam_angle_y))
    #     )
    #     < error_threshold
    # ), "Forward trace rays do not converge to the expected position on the screen."


def test_pointsource(n1, n2):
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
    height_x, height_y = 0.1, 0.1
    system.fields.set_type(field_type="object_height")
    system.fields.add(x=height_x, y=height_y)

    system.set_aperture(
        aperture_type="EPD",
        value=objective_diameter / magnification,
    )  # Set the aperture to the entrance pupil diameter

    # Build the optical setup with surfaces
    system.surfaces.add(
        index=0,
        radius=np.inf,
        thickness=f_objective,
        # thickness=f_objective,
        material=IdealMaterial(n=immersion_IOR),
    )  # Starting point

    system.surfaces.add(
        index=1,
        surface_type="abbe_lens",
        f=f_objective,
        thickness=f_objective,
        is_stop=True,
        material=IdealMaterial(n=behind_lens_IOR),
    )  # Objective lens

    system.surfaces.add(index=2, radius=np.inf)  # Screen

    # Uncomment when debugging
    # system.draw()

    # Trace through system (source -> screen)
    frwrd_seq = system.add_sequence("forward", steps=[0, 1, 2])

    # Trace the two sequences
    frwrd_trace = frwrd_seq.trace(Hx=0, Hy=0, wavelength=wavelength)

    (
        trace_pos_x,
        trace_pos_y,
        trace_pos_z,
        trace_dir_x,
        trace_dir_y,
        trace_dir_z,
        trace_opl,
    ) = _extract_data_from_trace(frwrd_trace)

    print(f"Ray directions at screen: {trace_dir_x}, {trace_dir_y}, {trace_dir_z}")

    # Uncomment the lines below when debugging
    plt.figure()
    plt.scatter(trace_dir_x, trace_dir_y)
    plt.xlabel("x direction (mm)")
    plt.ylabel("y direction (mm)")
    plt.title("Ray directions at image")
    plt.grid(True)
    plt.axis("equal")
    plt.show()

    # Determine the difference in pathlength between the rays for forward trace
    error_threshold = 1e-6
    assert (
        np.abs(np.std(trace_opl)) < error_threshold
    ), "Forward trace rays do not have equal pathlength."
    assert (
        np.abs(np.std(trace_dir_x)) < error_threshold
        and np.abs(np.std(trace_dir_y)) < error_threshold
        and np.abs(np.std(trace_dir_z)) < error_threshold
    ), "Forward trace rays do not have the same direction."
    # assert (  # TODO: get global lateral directions
    #     np.abs(np.mean(trace_dir_x) - height_x / (n2 * f_objective)) < error_threshold
    #     and np.abs(np.mean(trace_dir_y) - height_y / (n2 * f_objective))
    #     < error_threshold
    # ), "Forward trace rays do not have the expected direction."
    assert (
        trace_dir_x**2 + trace_dir_y**2 + trace_dir_z**2 - np.ones_like(trace_dir_x)
        < error_threshold
    ).all(), "Direction cosines do not sum to 1."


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
    s2 = f_objective + (n2 * f_objective**2) / (s1 - f_objective)
    # s2 = 1 / ((1 / f_objective) - (1 / s1))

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
        radius=np.inf,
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

    system.surfaces.add(index=2, radius=np.inf)  # Screen

    # Uncomment when debugging
    # system.draw()

    # Define the trace sequence (source -> screen)
    frwrd_seq = system.add_sequence("forward", steps=[0, 1, 2])

    # Trace the two sequences
    frwrd_trace = frwrd_seq.trace(Hx=0, Hy=0, wavelength=wavelength)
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
    assert (
        np.abs(np.std(trace_opl)) < error_threshold_1
    ), "Forward trace rays do not have equal pathlength."
    assert (
        np.abs(np.std(trace_pos_x)) < error_threshold_2
        and np.abs(np.std(trace_pos_y)) < error_threshold_2
        and np.abs(np.std(trace_pos_z)) < error_threshold_2
    ), "Forward trace rays do not converge to a single point on the screen."
    assert (
        trace_dir_x**2 + trace_dir_y**2 + trace_dir_z**2 - np.ones_like(trace_dir_x)
        < error_threshold_3
    ).all(), "Direction cosines do not sum to 1."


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
        thickness=np.inf,  # Distance is multiplied by IOR since the focal distances are defined for IOR=1
        material=IdealMaterial(n=immersion_IOR),
    )  # Starting point

    system.surfaces.add(
        index=1,
        surface_type="abbe_lens",
        f=f1,  # Distance is multiplied by IOR since the focal distances are defined for IOR=1
        thickness=f1 + f2,
        is_stop=True,
        material=IdealMaterial(n=immersion_IOR),
    )  # Objective lens

    system.surfaces.add(
        index=2,
        surface_type="abbe_lens",
        f=f2,  # Distance is multiplied by IOR since the focal distances are defined for IOR=1
        thickness=f2,
        material=IdealMaterial(n=second_lens_IOR),
    )  # Second lens

    system.surfaces.add(index=3, radius=np.inf)

    # Uncomment when debugging
    # system.draw()

    # Define the trace sequence (source -> screen)
    frwrd_seq = system.add_sequence("forward", steps=[0, 1, 2])

    # Trace the two sequences
    frwrd_trace = frwrd_seq.trace(Hx=0, Hy=0, wavelength=wavelength)

    (
        trace_pos_x,
        trace_pos_y,
        trace_pos_z,
        trace_dir_x,
        trace_dir_y,
        trace_dir_z,
        trace_opl,
    ) = _extract_data_from_trace(frwrd_trace)

    # Trace only as far as surface 1 and report the ray positions there.
    surface_1_seq = system.add_sequence("surface_1", steps=[0])
    surface_1_trace = surface_1_seq.trace(Hx=0, Hy=0, wavelength=wavelength)
    surface_1_mask = surface_1_trace.i > 0
    surface_1_x = surface_1_trace.x[surface_1_mask]
    surface_1_y = surface_1_trace.y[surface_1_mask]
    surface_1_z = surface_1_trace.z[surface_1_mask]

    print(
        f"Ray positions at surface 1 (x, y, z): {surface_1_x}, {surface_1_y}, {surface_1_z}"
    )

    print(f"Ray directions at screen: {trace_dir_x}, {trace_dir_y}")
    print(
        f"Expected ray directions at screen: {mag * np.sin(angle_x)}, {mag * np.sin(angle_y)}"
    )

    # Determine the difference in pathlength between the rays for forward trace
    error_threshold = 1e-6
    # assert (  # TODO: try the find the global coordinates
    #     np.abs((trace_dir_y / n2) - (mag * np.sin(angle_y)) * np.ones_like(trace_dir_y))
    #     < error_threshold
    #     and np.abs(
    #         (trace_dir_x / n2) - (mag * np.sin(angle_x)) * np.ones_like(trace_dir_x)
    #     )
    #     < error_threshold
    # ).all(), "Lateral position of rays is not at the expected position."
    # assert (  # TODO: try the find the global coordinates
    #     np.abs(surface_1_x * mag - trace_pos_x).all() < error_threshold
    #     and np.abs(surface_1_y * mag - trace_pos_y).all() < error_threshold
    # ), "The ray position is not correctly scaled by the magnification of the 4f system."
    assert (
        np.abs(np.std(trace_opl)) < error_threshold
    ), "Forward trace rays do not have equal pathlength."
    assert (
        trace_dir_x**2 + trace_dir_y**2 + trace_dir_z**2 - np.ones_like(trace_dir_x)
        < error_threshold
    ).all(), "Direction cosines do not sum to 1."


if __name__ == "__main__":
    # Initialize input parameters
    # params = InputParams()
    # params.wavelength = 882e-3  # Wavelength in micrometers
    # params.magnification = 1
    # params.second_lens_IOR = 1.0  # Index of refraction of the second lens
    # params.immersion_IOR = 1.0  # Index of refraction of the immersion medium (water)
    # params.objective_NA = 0.8
    # params.objective_f = 10.0  # Focal length of the objective lens in millimeters

    # n1, n2 = 1.0, 1.0
    # test_collimated(n1, n2)

    # n1, n2 = 1.6, 1.2
    # test_collimated(n1, n2)

    # n1, n2 = 1.0, 1.0
    # test_pointsource(n1, n2)

    # n1, n2 = 1.3, 1.0
    # test_pointsource(n1, n2)

    # n1, n2 = 1.0, 1.0
    # test_lens_law_positive(n1, n2)

    # n1, n2 = 1.0, 1.5
    # test_lens_law_positive(n1, n2)

    # n1, n2 = 0.9, 1.0
    # test_lens_law_positive(n1, n2)

    n1, n2, angle_x, angle_y = 1.0, 1.0, 0.0, 5.0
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
    # norm_fac = np.sqrt(norm_fac)

    # view_complex_data(
    #     psf_setup.psf_field / norm_fac, title="PSF Field", plot_ampl_phase=True
    # )
    # view_complex_data(psf_setup.pupils[0], title="Pupil Field", plot_ampl_phase=True)

    # diff_psfs = psf_setup.psf - (np.abs(psf_setup.psf_field / norm_fac)) ** 2

    # plt.figure()
    # plt.imshow(diff_psfs, cmap="viridis", origin="lower")
    # plt.colorbar(label="PSF difference")
    # plt.title("Difference between PSFs")
    # plt.show()

    # # difference = compare_psf_to_pupil(psf=psf_setup, show_magnitude=True)
    # ift_psf_field = np.fft.fftshift(np.fft.fft2(psf_setup.psf_field))
    # view_complex_data(
    #     ift_psf_field, title="Inverse Fourier Transform of PSF", plot_ampl_phase=True
    # )
