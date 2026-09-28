from optiland import optic, analysis
from optiland.materials import IdealMaterial
import numpy as np
import matplotlib.pyplot as plt
import optiland.backend as be

from optiland.phase import (
    RadialPhaseProfile,
    HeightProfile,
    GridPhaseProfile,
    ConstantPhaseProfile,
)

# Set backend
be.set_backend("numpy")

# Enable the gradient mode: to tell autograd to begin recording operations on a Tensor tensor
# be.grad_mode.disable()
# be.set_device("cpu")  # run on gpu if possible


def create_tube(
    wavelength: float = 550e-3,  # Illumination wavelength in micrometers
    numerical_aperture: float = 0.2,  # Numerical aperture of the objective lens TODO: currently not being used in the simulation
    cube_IOR: float = 1.4,  # Index of refraction of the cube. Standard is PDSM
    cube_diameter: float = 1.1,  # Width of the cube in millimeters
    tube_diameter: float = 800e-3,  # Diameter of the tube (cylinder) in millimeters
    tube_IOR: float = 1.33,  # Index of refraction inside the tube (water)
):
    """ "
    Function to create a scene that is made of a cube, with a cylindrical tube inside it. The tube is centered inside the cube.
    For the default values, the tube is smaller than the cube, and the tube is filled with water. The cube is made of PDSM.

    Parameters:
    - wavelength: Illumination wavelength in micrometers.
    - numerical_aperture: Numerical aperture of the objective lens.
    - cube_IOR: Index of refraction of the cube. Standard is PDSM.
    - cube_diameter: Width of the cube in millimeters.
    - tube_diameter: Diameter of the tube (cylinder) in millimeters.
    - tube_IOR: Index of refraction inside the tube (water).

    Returns:
    - scene: An Optic object representing the optical setup with the cube and tube.

    """
    # Initialize scene
    scene = optic.Optic()

    tube_radius = tube_diameter / 2.0

    # Add surfaces
    scene.surfaces.add(
        index=0,
        z=tube_diameter * 0.2,
        radius=np.inf,
        thickness=np.inf,
        material=IdealMaterial(n=tube_IOR),
    )

    scene.surfaces.add(
        index=1,
        thickness=tube_radius * 2.0,
        radius_x=np.inf,  # Infinite x radius to make the toroidal a cylinder
        radius_y=tube_radius,
        is_stop=True,
        material=IdealMaterial(n=tube_IOR),
        surface_type="toroidal",
        conic=0.0,
        toroidal_coeffs_poly_y=[],
    )
    scene.surfaces.add(
        index=2,
        radius_x=np.inf,  # Infinite x radius to make the toroidal a cylinder
        radius_y=-tube_radius,
        material=IdealMaterial(n=cube_IOR),
        surface_type="toroidal",
        conic=0.0,
        toroidal_coeffs_poly_y=[],
    )
    scene.surfaces.add(index=3, z=tube_diameter * 1.2, radius=np.inf)

    # Add aperture
    scene.set_aperture(
        aperture_type="EPD", value=tube_diameter * 0.9
    )  # NOTE: the aperture is slightly smaller than the tube diameter to avoid rays going outside the rube resulting in NaN's

    # Add field
    scene.fields.set_type(field_type="angle")
    scene.fields.add(y=0)
    scene.fields.add(y=20)
    scene.fields.add(y=40)

    # Add wavelength
    scene.wavelengths.add(value=wavelength, is_primary=True)

    return scene


def create_tube_objective(
    wavelength: float = 550e-3,  # Illumination wavelength in micrometers
    numerical_aperture: float = 0.2,  # Numerical aperture of the objective lens TODO: currently not being used in the simulation
    cube_IOR: float = 1.4,  # Index of refraction of the cube. Standard is PDSM
    cube_diameter: float = 1.1,  # Width of the cube in millimeters
    tube_diameter: float = 800e-3,  # Diameter of the tube (cylinder) in millimeters
    tube_IOR: float = 1.33,  # Index of refraction inside the tube (water)
    N_grid_phase: int = 100,  # Number of grid points for the phase mask
):
    """ "
    Function to create a scene that is made of a cube, with a cylindrical tube inside it. The light initially travels through a phase mask before reaching the tube.
    The tube is centered inside the cube. For the default values, the tube is smaller than the cube, and the tube is filled with water. The cube is made of PDSM.

    Parameters:
    - wavelength: Illumination wavelength in micrometers.
    - numerical_aperture: Numerical aperture of the objective lens.
    - cube_IOR: Index of refraction of the cube. Standard is PDSM.
    - cube_diameter: Width of the cube in millimeters.
    - tube_diameter: Diameter of the tube (cylinder) in millimeters.
    - tube_IOR: Index of refraction inside the tube (water).
    - N_grid_phase: Number of grid points for the phase mask. The phase mask is a square grid of size (N_grid_phase, N_grid_phase).

    Returns:
    - scene: An Optic object representing the optical setup with the cube and tube.

    """

    # Initialize scene
    scene = optic.Optic()

    tube_radius = tube_diameter / 2.0

    # Add surfaces
    scene.surfaces.add(
        index=0, radius=np.inf, thickness=np.inf, material=IdealMaterial(n=cube_IOR)
    )

    scene.surfaces.add(
        index=1,
        thickness=tube_radius * 2.0,
        radius_x=np.inf,  # Infinite x radius to make the toroidal a cylinder
        radius_y=tube_radius,
        is_stop=True,
        material=IdealMaterial(n=tube_IOR),
        surface_type="toroidal",
        conic=0.0,
        toroidal_coeffs_poly_y=[],
    )
    scene.surfaces.add(
        index=2,
        radius_x=np.inf,  # Infinite x radius to make the toroidal a cylinder
        radius_y=-tube_radius,
        material=IdealMaterial(n=cube_IOR),
        surface_type="toroidal",
        conic=0.0,
        toroidal_coeffs_poly_y=[],
        thickness=tube_radius,
    )

    scene.surfaces.add(
        index=3,
        surface_type="paraxial",
        f=tube_diameter,
        thickness=tube_diameter,
    )

    scene.surfaces.add(index=4, z=tube_diameter * 3.5, radius=np.inf)

    # Add aperture
    scene.set_aperture(
        aperture_type="EPD", value=tube_diameter * 0.9
    )  # NOTE: the aperture is slightly smaller than the tube diameter to avoid rays going outside the rube resulting in NaN's

    # Add field
    scene.fields.set_type(field_type="angle")
    scene.fields.add(y=0)
    scene.fields.add(y=20)
    scene.fields.add(y=40)

    # Add wavelength
    scene.wavelengths.add(value=wavelength, is_primary=True)

    return scene


def create_tube_pointsource(
    wavelength: float = 550e-3,  # Illumination wavelength in micrometers
    numerical_aperture: float = 0.2,  # Numerical aperture of the objective lens TODO: currently not being used in the simulation
    cube_IOR: float = 1.4,  # Index of refraction of the cube. Standard is PDSM
    cube_diameter: float = 1.1,  # Width of the cube in millimeters
    tube_diameter: float = 800e-3,  # Diameter of the tube (cylinder) in millimeters
    tube_IOR: float = 1.33,  # Index of refraction inside the tube (water)
    N_grid_phase: int = 100,  # Number of grid points for the phase mask
    z_point: float = 200e-3,  # Z-coordinate of the point source
):
    """ "
    Function to create a scene that is made of a cube, with a cylindrical tube inside it. The light initially travels through a phase mask before reaching the tube.
    The tube is centered inside the cube. For the default values, the tube is smaller than the cube, and the tube is filled with water. The cube is made of PDSM.

    Parameters:
    - wavelength: Illumination wavelength in micrometers.
    - numerical_aperture: Numerical aperture of the objective lens.
    - cube_IOR: Index of refraction of the cube. Standard is PDSM.
    - cube_diameter: Width of the cube in millimeters.
    - tube_diameter: Diameter of the tube (cylinder) in millimeters.
    - tube_IOR: Index of refraction inside the tube (water).
    - N_grid_phase: Number of grid points for the phase mask. The phase mask is a square grid of size (N_grid_phase, N_grid_phase).

    Returns:
    - scene: An Optic object representing the optical setup with the cube and tube.

    """

    # Initialize scene
    scene = optic.Optic()

    tube_radius = tube_diameter / 2.0

    # Add surfaces
    scene.surfaces.add(
        index=0, radius=np.inf, thickness=np.inf, material=IdealMaterial(n=cube_IOR)
    )

    scene.surfaces.add(
        index=1,
        z=-z_point,
        radius_x=np.inf,  # Infinite x radius to make the toroidal a cylinder
        radius_y=tube_radius,
        is_stop=True,
        material=IdealMaterial(n=tube_IOR),
        surface_type="toroidal",
        conic=0.0,
        toroidal_coeffs_poly_y=[],
    )
    scene.surfaces.add(
        index=2,
        radius_x=np.inf,  # Infinite x radius to make the toroidal a cylinder
        radius_y=-tube_radius,
        material=IdealMaterial(n=cube_IOR),
        surface_type="toroidal",
        conic=0.0,
        toroidal_coeffs_poly_y=[],
        z=-z_point + tube_diameter,
    )

    scene.surfaces.add(
        index=3,
        surface_type="paraxial",
        f=tube_diameter,
        z=z_point + tube_diameter,
    )

    scene.surfaces.add(index=4, z=tube_diameter * 3.5, radius=np.inf)

    # Add aperture
    scene.set_aperture(
        aperture_type="EPD", value=tube_diameter * 0.9
    )  # NOTE: the aperture is slightly smaller than the tube diameter to avoid rays going outside the rube resulting in NaN's

    # Add field
    scene.fields.set_type(field_type="angle")
    scene.fields.add(y=0)
    scene.fields.add(y=20)
    scene.fields.add(y=40)

    # Add wavelength
    scene.wavelengths.add(value=wavelength, is_primary=True)

    return scene


# Create scene with tube and cube
microscope = create_tube_pointsource()

# Plot image
microscope.draw(num_rays=15)
# microscope.draw3D()
plt.show()

microscope.info()
# microscope.plot_surface_sag(surface_index=1, max_extent=8, num_points_grid=51)
# plt.show()

# Show spot diagram
# spotdiag = analysis.SpotDiagram(microscope, num_rings=15)
# spotdiag.view()
