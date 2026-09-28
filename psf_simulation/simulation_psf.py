from optiland import optic, psf
from optiland.materials import IdealMaterial
from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt


@dataclass
class InputParams:
    """Configuration values for the optical simulation."""

    # Microscope objective parameters
    objective_NA: float = 0.82  # Numerical aperture of the objective lens
    objective_diameter: float = 18.61  # Diameter of the objective in millimeters
    magnification: float = 25.0  # Magnification of the objective
    wavelength: float = 882e-3  # Wavelength in micrometers
    # Sample parameters
    coverslip_thickness: float = 0.17  # Thickness of the coverslip in millimeters
    coverslip_IOR: float = 1.515  # Index of refraction of the coverslip
    microbead_diameter: float = 0.01  # Diameter of the microbead in millimeters
    medium_IOR: float = 1.33  # Index of refraction of the medium (water)
    coverslip_presence: bool = False  # Whether the coverslip is present or not
    # Second lens parameters
    second_lens_IOR: float = 1.0  # Index of refraction of the second lens
    dist_lenses: float = (
        10.0  # Distance from the objective to the second lens in millimeters
    )


# Input parameters
def _compute_focal_length(params: InputParams) -> float:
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
    return params.objective_diameter / (
        2 * np.tan(np.arcsin(params.objective_NA / params.medium_IOR))
    )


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
    objective_diameter = params.objective_diameter
    magnification = params.magnification
    wavelength = params.wavelength
    medium_IOR = params.medium_IOR
    second_lens_IOR = params.second_lens_IOR
    dist_lenses = params.dist_lenses

    # Determine focal distance lens
    f_objective = _compute_focal_length(
        params=params
    )  # Focal length of the objective lens in millimeters

    f1 = f_objective
    f2 = f_objective * magnification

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
        aperture_type="EPD", value=objective_diameter
    )  # Set the aperture to the entrance pupil diameter

    # Build the optical setup with surfaces
    system.surfaces.add(
        index=0,
        thickness=f1 * medium_IOR,
        material=IdealMaterial(
            n=medium_IOR
        ),  # Distance is multiplied by IOR since the focal distances are defined for IOR=1
    )  # Starting point

    system.surfaces.add(
        index=1,
        surface_type="paraxial",
        f=f1,
        thickness=dist_lenses,  # This is arbitrary since the light is collimated between the two lenses
        is_stop=True,
        material=IdealMaterial(n=second_lens_IOR),
    )  # Objective lens

    system.surfaces.add(
        index=2,
        surface_type="paraxial",
        f=f2,
        thickness=f2
        * second_lens_IOR,  # Distance is multiplied by IOR since the focal distances are defined for IOR=1
        material=IdealMaterial(n=second_lens_IOR),
    )  # Second lens

    system.surfaces.add(index=3, radius=np.inf)

    return system


if __name__ == "__main__":
    # Initialize input parameters
    params = InputParams()
    params.magnification = 5
    params.second_lens_IOR = 1.33  # Index of refraction of the second lens
    print(params)

    # Create the optical setup
    optical_setup = create_optical_setup(params=params)
    optical_setup.info()

    # View setup
    optical_setup.draw()
    plt.show()

    # Compute the PSF
    psf_setup = psf.FFTPSF(
        optical_setup,
        field=(0, 0),
        wavelength=params.wavelength,
        num_rays=500,
        grid_size=10000,
    )
    print(f"Strehl ratio: {psf_setup.strehl_ratio():.5f}")
    psf_setup.view(projection="2d")
    plt.show()
