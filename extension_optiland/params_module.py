"""
Module for defining input parameters for the optical simulation.
"""

from dataclasses import dataclass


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
    """

    # Microscope objective parameters
    objective_NA: float = 0.82  # Numerical aperture of the objective lens
    objective_f: float = 20.0  # Focal length of the objective in millimeters
    magnification: float = 1.0  # Magnification of the objective
    wavelength: float = 882e-3  # Wavelength in micrometers
    # Sample parameters
    coverslip_thickness: float = 0.17  # Thickness of the coverslip in millimeters
    coverslip_IOR: float = 1.515  # Index of refraction of the coverslip
    immersion_IOR: float = 1.33  # Index of refraction of the medium (water)
    # Second lens parameters
    second_lens_IOR: float = 1.0  # Index of refraction of the second lens (air)

    def __setattr__(self, name, value):
        if name == "objective_NA" and "immersion_IOR" in self.__dict__:
            objective_NA, immersion_IOR = value, self.immersion_IOR
        elif name == "immersion_IOR" and "objective_NA" in self.__dict__:
            objective_NA, immersion_IOR = self.objective_NA, value
        else:
            objective_NA = immersion_IOR = None

        if objective_NA is not None and objective_NA > immersion_IOR:
            raise ValueError(
                f"Objective NA must be less than or equal to the immersion medium's index of refraction. Current values: objective_NA = {objective_NA}, immersion_IOR = {immersion_IOR}"
            )
        object.__setattr__(self, name, value)
