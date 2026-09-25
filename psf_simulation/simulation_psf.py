from optiland import optic
from optiland.materials import IdealMaterial
import numpy as np
import matplotlib.pyplot as plt


# Input parameters
def _compute_focal_length(
    objective_NA: float, objective_diameter: float, medium_IOR: float
) -> float:
    """
    Compute the focal length of the objective lens based on its numerical aperture (NA),
    diameter, and the index of refraction of the medium.

    Parameters:
    - objective_NA: Numerical aperture of the objective lens.
    - objective_diameter: Diameter of the objective lens in millimeters.
    - medium_IOR: Index of refraction of the medium (e.g., water).

    Returns:
    - Focal length of the objective lens in millimeters.
    """
    return objective_diameter / (2 * np.tan(np.arcsin(objective_NA / medium_IOR)))


def create_optical_setup(
    # Microsocpe objective parameters
    objective_NA: float = 0.82,
    objective_diameter: float = 18.61,  # Diameter of the objective in millimeters
    magnification: float = 25.0,
    wavelength: float = 882e-3,  # Wavelength in micrometers
    # Sample parameters
    coverslip_thickness: float = 0.17,  # Thickness of the coverslip in millimeters
    coverslip_IOR: float = 1.515,  # Index of refraction of the coverslip
    microbead_diameter: float = 0.01,  # Diameter of the microbead in millimeters NOTE: is probably not used in the simulation, but is here for reference
    medium_IOR: float = 1.33,  # Index of refraction of the medium (water)
    coverslip_presence: bool = True,  # Whether the coverslip is present or not
    # Second lens parameters
    second_lens_NA: float = 0.75,  # Numerical aperture of the second lens
    second_lens_IOR: float = 1.515,  # Index of refraction of the second lens (BK7)
    dist_lenses: float = 10.0,  # Distance from the objective to the second lens in millimeters
):
    """
    Build a simplified microscope model using two ideal (paraxial) lenses:
    1. A microscope objective, defined by its NA and magnification.
    2. A tube/second lens, defined by its NA, used to relay/focus the image.

    Object space medium can be water (immersion) with an optional coverslip
    modeled as a plane-parallel plate between the sample and the objective.
    """
    # Determine focal distance lens
    f_objective = _compute_focal_length(
        objective_NA, objective_diameter, medium_IOR
    )  # Focal length of the objective lens in millimeters
    f_second_lens = _compute_focal_length(
        second_lens_NA, objective_diameter, second_lens_IOR
    )  # Focal length of the second lens in millimeters

    print("[i]: Objective focal length: {:.2f} mm".format(f_objective))
    print("[i]: Second lens focal length: {:.2f} mm".format(f_second_lens))

    system = optic.Optic()

    # Initialize light parameters
    system.wavelengths.add(wavelength)
    system.fields.set_type(field_type="angle")
    system.fields.add(y=0)
    system.fields.add(y=10)
    system.fields.add(y=14)

    system.set_aperture(
        aperture_type="EPD", value=objective_diameter / 2
    )  # Set the aperture to the entrance pupil diameter

    # Build the optical setup with surfaces
    system.surfaces.add(
        index=0, thickness=np.inf, material=IdealMaterial(n=medium_IOR)
    )  # Starting point

    system.surfaces.add(index=1, radius=np.inf, thickness=f_objective)

    system.surfaces.add(
        index=2,
        surface_type="paraxial",
        f=f_objective,
        thickness=f_objective + f_second_lens,
        is_stop=True,
    )  # Objective lens

    system.surfaces.add(
        index=3,
        surface_type="paraxial",
        f=f_second_lens,
        thickness=f_second_lens,
    )  # Second lens

    system.surfaces.add(index=4, radius=np.inf)

    return system


if __name__ == "__main__":
    optical_setup = create_optical_setup()

    # View setup
    optical_setup.draw()
    plt.show()
