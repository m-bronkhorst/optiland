import optiland.backend as be
from optiland import optic, optimization
from optiland.materials import IdealMaterial

# set backend
BACKEND = "torch"  # "torch"or "numpy"
HARDWARE = "cpu"  # "cpu" or "cuda"
be.set_backend(BACKEND)
if BACKEND == "torch":
    be.grad_mode.enable()
    be.set_device(HARDWARE)

be.set_precision("float64")


def create_optical_system(
    n1: float, n2: float, f: float, defocus_distance: float = 0.0
):
    """ "
    Create an optical system with a perfect lens and a point source.

    Parameters:
    - n1: the refractive index of the medium before the lens.
    - n2: the refractive index of the medium after the lens.
    - f: the focal length of the lens in mm.
    - defocus_distance: the defocus distance in mm to be applied to the system. Default is 0.0.
    """
    wavelength = 882e-3  # Wavelength in micrometers
    objective_NA = 0.82  # Numerical aperture of the objective lens

    system = optic.Optic()

    # Initialize light parameters
    system.wavelengths.add(wavelength)
    system.fields.set_type(field_type="object_height")
    system.fields.add(y=-5)

    aperture_radius = f * be.tan(be.arcsin(objective_NA / n1))

    system.set_aperture(
        aperture_type="float_by_stop_size",
        value=2 * aperture_radius,
    )  # Set the aperture to the entrance pupil diameter

    # Build the optical setup with surfaces
    system.surfaces.add(
        index=0,
        radius=be.inf,
        thickness=f + defocus_distance,
        material=IdealMaterial(n=n1),
    )  # Starting point in medium

    system.surfaces.add(
        index=1,
        surface_type="abbe_lens",
        f=f,
        thickness=f,
        material=IdealMaterial(n=n2),
        is_stop=False,
    )  # Objective lens

    # Screen surface at the BFP
    system.surfaces.add(
        index=2,
        radius=be.inf,
        material=IdealMaterial(n=n2),
        thickness=0,
        is_stop=True,
        surface_type="standard",
    )
    system.surfaces.add(index=3, radius=be.inf, material=IdealMaterial(n=n2))

    # Set semi-aperture to the surface that forms the aperture stop (essential)
    system.surfaces.surfaces[1].set_semi_aperture(r_max=aperture_radius)

    return system


def compute_perp_ray_directions(
    optic: optic.Optic, optimize_for_0N, n_pupil: int = 225
):
    """
    Custom merit function to compute the mean of the squared perpendicular ray directions (L^2 + M^2) for rays traced from
    an on-axis source through the optical system.

    Parameters:
    - optic: The optical system to be evaluated.
    - optimize_for_0N: A boolean flag to determine the optimization target (default is False).
    - n_pupil: The number of points in the pupil grid (default is 225).
    """
    p = be.linspace(-1.0, 1.0, n_pupil)
    Px, Py = be.meshgrid(p, p)
    mask = Px**2 + Py**2 <= 1.0
    rays = optic.trace_generic(
        Hx=0.0,
        Hy=0.0,
        Px=Px[mask],
        Py=Py[mask],
        wavelength=optic.wavelengths.primary_wavelength.value,
    )

    # Ignore extinguished rays
    valid = rays.i > 0
    mean_squared_direction = be.mean((rays.L**2 + rays.M**2)[valid])

    # Either optimize such that N -> 0 or N -> 1, depending on the optimize_for_0N flag
    return 1 - mean_squared_direction if optimize_for_0N else mean_squared_direction


def _initialize_custom_optimization(optic: optic.Optic, optimize_for_0N: bool = False):
    """
    Initializes the optimization problem and optimizer object. The problem contains the variable to be optimized and
    merit function. The optimizer object actually performs the optimization using the problem object.

    Parameters:
    - optic: The optical system to be optimized.
    """
    merit_history = []

    # Helper function is used to define and track the merit function value during optimization for plotting later
    # Needs to be inside this function to append merit_history values
    def _track_merit(optic, optimize_for_0N):
        merit = compute_perp_ray_directions(optic, optimize_for_0N)
        value = merit.detach() if hasattr(merit, "detach") else merit
        value = value.cpu() if hasattr(value, "cpu") else value
        merit_history.append(float(value.item() if hasattr(value, "item") else value))
        return merit

    # register custom operand for optimization
    optimization.operand.operand_registry.register(
        "ray_directions", _track_merit, overwrite=True
    )

    # Initialize problem to be optimized
    problem = optimization.OptimizationProblem()

    # Add thickness as a variable to be optimized
    problem.add_variable(optic, "thickness", surface_number=0)

    # Register the custom merit function
    problem.add_operand(
        "ray_directions",
        target=0.0,
        weight=1.0,
        input_data={"optic": optic, "optimize_for_0N": optimize_for_0N},
    )

    # Initialize the optimizer using the defined problem
    optimizer = optimization.OptimizerGeneric(problem)

    return optimizer, problem, merit_history


def test_abbe_optimization_collimated_rays(
    n1: float,
    n2: float,
    defocus_distance: float = 15.0,
):
    """Optimize an optical system containing a point source in front of an Abbe lens.
    In the optimization, the position of the point source is varied to achieve rays with the z-direction cosine
    (n) as close to 1 as possible.

    Parameters:
    - n1: The refractive index of the medium before the lens.
    - n2: The refractive index of the medium after the lens.
    - defocus_distance: The initial point source defocus distance in mm.
    """
    # Build the optical system with a defocus distance of -10.0 mm
    objective_f = 20.0  # Focal length of the objective lens in mm

    optic = create_optical_system(
        n1, n2, objective_f, defocus_distance=defocus_distance
    )

    # Initialize optimization problem with custom merit function and merit value tracking
    optimizer, problem, merit_history = _initialize_custom_optimization(
        optic, optimize_for_0N=False
    )

    # Optimize the system
    optimizer.optimize(maxiter=200, tol=1e-9)

    # Check whether the resulting point source position is close to the focal plane of the lens
    assert be.allclose(
        optic.surfaces.surfaces[0].thickness, objective_f, rtol=1e-3, atol=1e-6
    )
    assert be.allclose(
        optic.surfaces.surfaces[0].thickness, objective_f, rtol=1e-3, atol=1e-6
    )

    # Check whether the merit function has reached zero
    assert be.allclose(merit_history[-1], 0.0, rtol=1e-8)

    # Check whether the rays have the expected z-directions
    ray_z_directions = optic.surfaces.surfaces[-1].N
    assert be.allclose(ray_z_directions, 1.0, rtol=1e-3, atol=1e-6)

    print("Passed optimization tests for converging to a collimated beam.")


def test_abbe_optimization_perpendic_rays(
    n1: float,
    n2: float,
    defocus_distance: float = 15.0,
):
    """Optimize an optical system containing a point source in front of an Abbe lens.
    In the optimization, the position of the point source is varied to achieve rays with the z-direction cosine
    (n) as close to 0 as possible.

    Parameters:
    - n1: The refractive index of the medium before the lens.
    - n2: The refractive index of the medium after the lens.
    - defocus_distance: The initial point source defocus distance in mm.
    """
    # Build the optical system with a defocus distance of -10.0 mm
    objective_f = 20.0  # Focal length of the objective lens in mm
    optic = create_optical_system(
        n1, n2, objective_f, defocus_distance=defocus_distance
    )

    # Initialize optimization problem with custom merit function and merit value tracking
    optimizer, problem, merit_history = _initialize_custom_optimization(
        optic, optimize_for_0N=True
    )

    # Optimize the system
    optimizer.optimize(maxiter=200, tol=1e-9)

    # Check whether the resulting point source position is far away from the lens
    assert optic.surfaces.surfaces[0].thickness < -60 * be.ones_like(
        optic.surfaces.surfaces[0].thickness
    )

    # Check whether the merit function has reached zero (it will not in this case)
    assert merit_history[-1] > 0.1

    # Check whether the merit value is oscillating around a value greater than zero, indicating that total internal reflection is occurring
    assert be.std(be.array(merit_history[-10:]), axis=0) > 0.2

    # Check whether the rays have the expected z-directions. Except for the chief ray, all rays should have N < 0.001
    ray_z_directions = optic.surfaces.surfaces[-1].N
    assert be.sum(be.abs(ray_z_directions) >= 1e-3) <= 1

    print("Passed optimization test where total internal reflection occurs")


if __name__ == "__main__":
    defocus = -10.0  # Defocus distance in mm

    n1, n2 = 1.3, 1.0  # Refractive indices for the two media
    test_abbe_optimization_collimated_rays(n1, n2, defocus_distance=defocus)

    n1, n2 = 1.0, 0.3  # Refractive indices for the two media
    test_abbe_optimization_collimated_rays(n1, n2, defocus_distance=defocus)

    n1, n2 = 1.0, 0.3  # Refractive indices for the two media
    test_abbe_optimization_perpendic_rays(n1, n2, defocus_distance=defocus)
