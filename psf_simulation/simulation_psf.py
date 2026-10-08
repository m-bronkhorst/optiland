from optiland import analysis, optic, psf, wavefront, rays
from optiland.materials import IdealMaterial
from optiland.samples.objectives import ObjectiveUS008879901

from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt

# Test Optiland installation
import optiland

print(f"Optiland file location: {optiland.__file__} \n")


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
    objective_diameter: float = 18.61  # Diameter of the objective in millimeters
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


def _compute_focal_length(params: InputParams) -> float:
    """
    Compute the focal length of the objective lens based on its numerical aperture (NA),
    diameter, and the index of refraction of the medium.

    Parameters:
    - objective_NA: Numerical aperture of the objective lens.
    - objective_diameter: Diameter of the objective lens in millimeters.
    - immersion_IOR: Index of refraction of the immersion medium (e.g., water).

    Returns:
    - Focal length of the objective lens in millimeters.
    """
    # return params.objective_diameter * params.immersion_IOR / (2 * params.objective_NA)
    return params.objective_diameter / (
        2
        * np.tan(
            np.arcsin(params.objective_NA / params.immersion_IOR)
        )  # TODO: might be a problem when be = torch. And sine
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
    objective_diameter = params.objective_diameter
    magnification = params.magnification
    wavelength = params.wavelength
    immersion_IOR = params.immersion_IOR
    second_lens_IOR = params.second_lens_IOR
    dist_lenses = params.dist_lenses

    # Determine focal distance lens
    f_objective = _compute_focal_length(
        params=params
    )  # Focal length of the objective lens in millimeters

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
    objective_diameter = params.objective_diameter
    magnification = params.magnification
    wavelength = params.wavelength
    immersion_IOR = params.immersion_IOR
    second_lens_IOR = params.second_lens_IOR
    dist_lenses = params.dist_lenses

    # Determine focal distance lens
    f_objective = _compute_focal_length(
        params=params
    )  # Focal length of the objective lens in millimeters

    print("[i]: Objective focal length: {:.2f} mm".format(f_objective))

    system = optic.Optic()

    # Initialize light parameters
    system.wavelengths.add(wavelength)
    system.fields.set_type(field_type="object_height")
    system.fields.add(y=0)
    # system.fields.add(y=5)

    system.set_aperture(
        aperture_type="EPD",
        value=objective_diameter / magnification,
    )  # Set the aperture to the entrance pupil diameter

    # Build the optical setup with surfaces
    system.surfaces.add(
        index=0,
        radius=np.inf,
        thickness=f_objective,  # Distance is multiplied by IOR since the focal distances are defined for IOR=1
        material=IdealMaterial(n=immersion_IOR),
    )  # Starting point

    system.surfaces.add(
        index=1,
        interaction_type="abbe_lens",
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
    objective_diameter = params.objective_diameter
    magnification = params.magnification
    wavelength = params.wavelength
    immersion_IOR = params.immersion_IOR
    second_lens_IOR = params.second_lens_IOR
    dist_lenses = params.dist_lenses

    # Determine focal distance lens
    f_objective = _compute_focal_length(
        params=params
    )  # Focal length of the objective lens in millimeters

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


if __name__ == "__main__":
    # Initialize input parameters
    params = InputParams()
    params.wavelength = 882e-3  # Wavelength in micrometers
    params.magnification = 1
    params.second_lens_IOR = 1.52  # Index of refraction of the second lens
    params.immersion_IOR = 1.52  # Index of refraction of the immersion medium (water)

    # Create the optical setup
    optical_setup = create_double_abbe_lens(
        params=params
    )  # NOTE: does not work with polarization
    # optical_setup = ObjectiveUS008879901()
    optical_setup.info()

    # Add polarization to test vectorial Huygens
    # state = rays.PolarizationState(is_polarized=False)
    # optical_setup.updater.set_polarization(state)

    # View setup
    optical_setup.draw()
    plt.show()

    # Inspect wavefront error via ray fan
    rayfan = analysis.RayFan(
        optical_setup,
        wavelengths=[params.wavelength],
        fields=(0, 0),
    )
    rayfan.view()
    plt.show()

    opd_fan = wavefront.OPD(optical_setup, wavelength=params.wavelength, field=(0, 0))
    opd_fan.view()
    plt.show()

    # Compute the PSF
    psf_setup = psf.HuygensPSF(
        optical_setup,
        field=(0, 0),
        wavelength=params.wavelength,
        num_rays=25,
        grid_size=100,
    )
    print(f"Strehl ratio: {psf_setup.strehl_ratio():.5f}")
    psf_setup.view(projection="2d")
    plt.show()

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
