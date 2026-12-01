""" "
This python file was used to write and debug the testfunctions for the new Abbe lens in the custom Optiland package.
This custom Optiland package can be found in the private github repo:https://github.com/m-bronkhorst/optiland_clone.

Note: when using the custom Optiland package, make sure the environment uses the correct custom version of Optiland.
"""

import optiland.backend as be
import torch
from optiland import optic
from optiland.materials import IdealMaterial
from optiland.rays import RealRays
from optiland.utils import resolve_fields
from matplotlib import pyplot as plt

from params_module import InputParams
from line_profiler import profile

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
    ), f"Objective NA must be less than or equal to the immersion medium's index of refraction. Current values: objective_NA = {params.objective_NA}, immersion_IOR = {params.immersion_IOR}"

    # return params.objective_diameter * params.immersion_IOR / (2 * params.objective_NA)
    return (
        2
        * params.objective_f
        * be.tan(be.arcsin(params.objective_NA / params.immersion_IOR))
    )


def _extract_data_from_trace(trace: RealRays):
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


def test_collimated(n1: float, n2: float, beam_angle_x: float, beam_angle_y: float):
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
        Hx=field[0],
        Hy=field[1],
        wavelength=wavelength,
        retain_launch=True,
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


def test_pointsource(n1: float, n2: float, height_x: float, height_y: float):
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

    # Determine the field coordinates for the rays at the object plane (source)
    field = resolve_fields(system, "all")
    field = field[0].coord

    # Trace rays through system (source -> screen)
    frwrd_trace = system.trace(
        Hx=field[0], Hy=field[1], wavelength=wavelength, retain_launch=True
    )

    # Correct the OPL, since the rays land on a screen perpendicular to the optical (z-)axis.
    # The OPL should be the same for all rays IF the screen is perpendicular to the outgoing beam direction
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

    (
        _,
        _,
        _,
        trace_dir_x,
        trace_dir_y,
        trace_dir_z,
        trace_opl,
    ) = _extract_data_from_trace(frwrd_trace)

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


def test_lens_law_positive(n1: float, n2: float):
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


@profile
def test_4f_system(n1: float, n2: float, angle_x: float, angle_y: float):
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
        _,
        trace_dir_x,
        trace_dir_y,
        trace_dir_z,
        trace_opl,
    ) = _extract_data_from_trace(frwrd_trace)

    # Extract the initial ray state
    rays_start = frwrd_trace._launch_state

    # Calculate ray position at front focal plane
    # Note: rays start not exactly at the lens, hence rays_start.z is used to calculate the position at the front focal plane
    surface_1_x = rays_start.x - (f1 + rays_start.z) * rays_start.L / be.abs(
        rays_start.N
    )
    surface_1_y = rays_start.y - (f1 + rays_start.z) * rays_start.M / be.abs(
        rays_start.N
    )

    # Take initial rays (only the ones that are not extinguished)
    surface_1_mask = frwrd_trace.i > 0
    surface_1_x = surface_1_x[surface_1_mask]
    surface_1_y = surface_1_y[surface_1_mask]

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


def test_bidirectional_tracing(n1: float, n2: float):
    """Test bidirectional tracing with two Abbe lenses."""
    params = InputParams(
        objective_f=3,
        magnification=1.0,
        immersion_IOR=n1,
        second_lens_IOR=n2,
        wavelength=882e-3,
        objective_NA=0.5,
    )

    # Extract parameters from the InputParams dataclass
    wavelength = params.wavelength
    f = params.objective_f

    system = optic.Optic()

    # Initialize light parameters
    system.wavelengths.add(wavelength)
    system.fields.set_type(field_type="object_height")
    system.fields.add(y=0)

    system.set_aperture(
        aperture_type="EPD", value=23
    )  # Set the aperture to the entrance pupil diameter

    # Build the optical setup with surfaces
    system.surfaces.add(
        index=0,
        thickness=f,
        material=IdealMaterial(n=n1),
    )  # Starting point

    system.surfaces.add(
        index=1,
        surface_type="abbe_lens",
        f=f,
        thickness=f,
        is_stop=True,
        material=IdealMaterial(n=n2),
    )  # Pass through lens

    system.surfaces.add(
        index=2,
        thickness=-f,
        radius=-be.inf,
        material="mirror",
        is_stop=False,
    )  # Reflected by mirror

    system.surfaces.add(
        index=3,
        surface_type="abbe_lens",
        f=f,
        thickness=-f,
        is_stop=True,
        material=IdealMaterial(n=n1),
    )  # Pass through lens again

    # Final surface
    system.surfaces.add(index=4, radius=be.inf, material=IdealMaterial(n=n1))

    # Determine the field coordinates for the rays at the object plane (source)
    field = resolve_fields(system, "all")
    field = field[0].coord

    # Trace the two sequences
    frwrd_trace = system.trace(
        Hx=field[0], Hy=field[1], wavelength=wavelength, retain_launch=True
    )

    # Get original rays
    trace_start = frwrd_trace._launch_state

    # Only take valid rays
    (
        trace_pos_x,
        trace_pos_y,
        _,
        trace_dir_x,
        trace_dir_y,
        trace_dir_z,
        trace_opl,
    ) = _extract_data_from_trace(frwrd_trace)

    # Apply the same mask to the starting state of the rays
    launch_mask = frwrd_trace.i > 0
    start_pos_x = trace_start.x[launch_mask]
    start_pos_y = trace_start.y[launch_mask]
    start_dir_x = trace_start.L[launch_mask]
    start_dir_y = trace_start.M[launch_mask]
    start_dir_z = trace_start.N[launch_mask]

    # Rays must have the same position and direction after the forward and backward trace
    error_threshold = 1e-6
    expected_opl = 2 * (n1 + n2) * f * be.ones_like(trace_opl)

    assert be.allclose(trace_pos_x, start_pos_x, atol=error_threshold)
    assert be.allclose(trace_pos_y, start_pos_y, atol=error_threshold)
    assert be.allclose(trace_dir_x, -start_dir_x, atol=error_threshold)
    assert be.allclose(trace_dir_y, -start_dir_y, atol=error_threshold)
    assert be.allclose(trace_dir_z, -start_dir_z, atol=error_threshold)
    assert be.allclose(trace_opl, expected_opl, atol=error_threshold)
    print("Passed all tests for bidirectional tracing of an Abbe lenses.")


def sigmoid_func(x):
    """Sigmoid function that works for both backends"""
    return 1 / (1 + be.exp(-x))


def plot_smooth_tophat():
    """Plot the smooth tophat function for visualization."""

    x = be.linspace(-5, 5, 1000)
    L = 1.0
    x0 = 0.7
    K_values = [1.0, 2.0, 5.0, 10.0, 20.0]
    # For varying constant, compute a tophat function and add to plot
    for K in K_values:
        amp = L / ((1 / (1 + be.exp(K * x0))) - (1 / (1 + be.exp(-K * x0))))
        y = amp * (sigmoid_func(K * (x - x0)) - sigmoid_func(K * (x + x0)))
        plt.plot(be.to_numpy(x), be.to_numpy(y), label=f"K={K:g}")

    plt.plot([-5, -1, -1, 1, 1, 5], [0, 0, 1, 1, 0, 0], "k--", label="Valid rays")
    plt.title("Smooth Tophat Function")
    plt.xlabel("x")
    plt.ylabel("Amplitude")
    plt.grid()
    plt.legend()
    plt.show()


if __name__ == "__main__":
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

    plot_smooth_tophat()

    n1, n2 = 1.0, 1.0
    test_bidirectional_tracing(n1, n2)

    n1, n2 = 1.0, 1.5
    test_bidirectional_tracing(n1, n2)

    n1, n2 = 1.5, 1.0
    test_bidirectional_tracing(n1, n2)
