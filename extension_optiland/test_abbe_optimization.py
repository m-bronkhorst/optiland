import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
import optiland.backend as be
import optiland
from optiland import optic, wavefront, optimization
from optiland.materials import IdealMaterial
from optiland.utils import resolve_fields
from optiland.analysis import SpotDiagram
import utils.plot_figures as util_fig
from openwfs.utilities.patterns import coordinate_range
from params_module import InputParams

plt.rcParams.update({"font.size": 14})

# set backend
BACKEND = "torch"  # "torch"or "numpy"
HARDWARE = "cpu"  # "cpu" or "cuda"
be.set_backend(BACKEND)
if BACKEND == "torch":
    be.grad_mode.enable()
    be.set_device(HARDWARE)

be.set_precision("float64")


def create_optical_system(
    params: InputParams = InputParams(), defocus_distance: float = 0.0
):
    """ "
    Create an optical system with a perfect lens and a point source.

    Parameters:
    - params: An instance of the InputParams dataclass containing the optical system parameters.
    - defocus_distance: A float representing the defocus distance in mm to be applied to the system. Default is 0.0.
    """
    # Extract parameters from the InputParams dataclass
    wavelength = params.wavelength
    n1 = params.immersion_IOR
    n2 = params.second_lens_IOR
    f = params.objective_f

    system = optic.Optic()

    # Initialize light parameters
    system.wavelengths.add(wavelength)
    system.fields.set_type(field_type="object_height")
    system.fields.add(y=-20)

    aperture_radius = params.objective_f * be.tan(
        be.arcsin(params.objective_NA / params.immersion_IOR)
    )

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
    # system.draw()

    return system


def compute_perp_ray_directions(optic: optic.Optic, n_pupil: int = 15):
    """
    Custom merit function to compute the mean of the squared perpendicular ray directions (L^2 + M^2) for rays traced from
    an on-axis source through the optical system.

    Parameters:
    - optic: The optical system to be evaluated.
    - n_pupil: The number of points in the pupil grid (default is 15).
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
    valid = be.isfinite(rays.L) & be.isfinite(rays.M)
    return 1 - be.mean((rays.N**2)[valid])


def compute_perp_ray_positive_dir(optic: optic.Optic, n_pupil: int = 15):
    """
    Custom merit function to compute the mean of the perpendicular ray x-directions in the positive x-region (L for rays.x > 0) for rays traced from
    an on-axis source through the optical system. Merit is zero when these directions are 0.1 mm.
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
    valid = be.isfinite(rays.L) & be.isfinite(rays.M) & (rays.x > 0)
    return be.mean((rays.L)[valid]) - 0.1


def _initialize_custom_optimization(
    optic: optic.Optic, use_positive_x_dir: bool = False
):
    """
    Initializes the optimization problem and optimizer object. The problem contains the variable to be optimized and
    merit function. The optimizer object actually performs the optimization using the problem object.

    Parameters:
    - optic: The optical system to be optimized.
    - use_positive_x_dir: Whether to optimize for a ray x-direction of 0 (False) or 0.1 mm (True).
    """
    merit_history = []

    # Helper function is used to define and track the merit function value during optimization for plotting later
    # Needs to be inside this function to append merit_history values
    def _track_merit(optic):
        if use_positive_x_dir:
            merit = compute_perp_ray_positive_dir(optic)
        else:
            merit = compute_perp_ray_directions(optic)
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
        "ray_directions", target=0.0, weight=1.0, input_data={"optic": optic}
    )

    # Initialize the optimizer using the defined problem
    optimizer = optimization.OptimizerGeneric(problem)

    return optimizer, problem, merit_history


def optimize_optical_system(
    params: InputParams = InputParams(),
    defocus_distance: float = -10.0,
    use_positive_x_dir: bool = False,
):
    """
    Optimize an optical system to achieve a desired ray direction.

    Parameters:
    - params: The input parameters for the optical system.
    - defocus_distance: the defocus distance in mm (default is -10.0).
    - use_positive_x_dir: whether to optimize for a ray x-direction of 0 (False) or 0.1 mm (True).
    """
    # Build the optical system with a defocus distance of -10.0 mm
    optic = create_optical_system(params=params, defocus_distance=defocus_distance)

    # Initialize optimization problem with custom merit function and merit value tracking
    optimizer, problem, merit_history = _initialize_custom_optimization(
        optic, use_positive_x_dir
    )

    # Optimize the system
    optimizer.optimize(maxiter=200, tol=1e-9)

    return optic, problem, merit_history


if __name__ == "__main__":
    # Example usage
    params = InputParams()
    params.immersion_IOR = 1.0  # Refractive index of the medium before the lens
    params.second_lens_IOR = (
        0.3 * params.immersion_IOR
    )  # Refractive index of the medium after the lens, chosen to cause total internal reflection
    defocus = 15.0  # Defocus distance in mm

    # Start with a defocused system and then optimize to create a collimated beam
    optimized_optic, problem, merit_history = optimize_optical_system(
        params=params, defocus_distance=defocus, use_positive_x_dir=False
    )

    # Print some values
    print(
        f"Initial distance between source and lens: {params.objective_f + defocus} for a lens with a focal length of {params.objective_f}, \n Difference between final thickness and focal length: {optimized_optic.surfaces.surfaces[0].thickness - params.objective_f} mm after {len(merit_history)} iterations"
    )

    plt.figure()
    plt.plot(range(1, len(merit_history) + 1), merit_history, ".-")
    plt.xlabel("Merit evaluation")
    plt.ylabel("Merit value")
    plt.title("Merit value during optimization")
    plt.grid(True)
    plt.show()

    # optimized_optic.draw(
    #     xlim=(-20, 20), ylim=(-20, 20), title="Optimized Optical System", figsize=(8, 6)
    # )
