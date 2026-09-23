# Comparison between Mitsuba 3 and Optiland
The goal of this folder is to compare the [Mitsuba 3](https://mitsuba.readthedocs.io/en/stable/) (refered to as Mitsuba from now on) and [Optiland](https://optiland.readthedocs.io/en/latest/index.html) ray tracers to determine which will be used in a project. More details on the project are discussed later in this README. 

### Content of this README:

- [Project context](#project-context)
- [File structure](#file-structure)
- [Dependencies](#dependencies)
    - [Optiland environment](#optiland-environment)
    - [Mitsuba environment](#mitsuba-environment)


## Project context
The context of this endavour is that I aim to have a ray-tracer that:

1. Can simulate a wavefront shaping microscope. This includes the light path inside the microscope, a (turbid) sample, (diffractive) optical components like lenses and a spatial light modulator and a camera or sensor.
2. Can use inverse rendering and optimization to determine a 3D sample model that fits the output reference data (microscope image or point-spread-function (PSF)), or be combined with.
3. Can be combined with other simulations such as wavesim, to function as a complementary simulation.

Having to expand an existing ray-tracer is no problem. The goal of this folder is to see:
- How hard is it to use the software in general?
- How hard is it to employ the software for custom setups such like specific microsocpes.
- What physics aspects are included?
    - If not, how hard will it be to implement?
- How will the integration of this system with other simulations and microscope control libraries?
- How challenging will the expansion of the simulation be? For example, adding an approximation of diffraction

## File structure
This repository contains the following folder:
- comparison_raytracers/
- psf_simulation/

The first folder "comparison_raytracers" contains 4 folders containing notebooks in which the ray tracers Optiland and Mitsuba 3 are explored. In these folders, different aspects of the ray tracer are explored, like: creating an optical setup or scene, rendering an image from a scene, applying a phase mask to light, etc. For these notebooks two different environments are used to prevent conflicts in the dependencies.

The second folder "psf_simulation" contains code that uses Optiland to compute the point-spread-function (PSF) for a specific optical setup.

## Dependencies
The files in this folder have been written and tested on a Windows 11 OS in Visual Studio Code with the following packages. To prevent compatbility problems, separate environments are being used for running Optiland and Mitsuba. Hence, different notebooks for the Optiland and Mitsuba tests. These environments are managed through anaconda.

Optiland environment
Note to self: named `optilandTest` on my machine. For the installation of Optiland and its dependencies, see [the documentation](https://optiland.readthedocs.io/en/latest/installation.html). It is important to follow the instructions there, to ensure that the backend can run properly on packages like CUDA and Pytorch.
- `Python` 3.12.13
- `Optiland` 0.6.1
- `Numpy` 3.6.3
- `Matplotlib` 3.11.1
- `Torch` 2.13.0+cu132 (depends on the machine as well) 
- `tqdm` 4.70.0

Mitsuba environment
No`te` to self: named `mitsubaTest` on my machine. For the installation of Mitsuba, see [the documentation](https://mitsuba.readthedocs.io/en/stable/). It is important to follow the instructions there, to ensure that the backend can run properly on packages like CUDA and Pytorch.
- `Python` 3.12.13
- `Mitsuba` 3.9.1
- `Numpy` 2.5.1
- `Matplotlib` 3.11.1