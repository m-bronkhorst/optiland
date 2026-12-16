# Design note: `AbbeLensInteractionModel` (ideal aplanatic thin lens)

Follow-up to optiland issue #1325. This note describes the ray mapping, the optical path length (OPL) correction, the known limitations of the model, the test cases and the relation to the existing thin paraxial lens.

---

## 1. Summary

The feature is an ideal, aberration-free lens that obeys Abbe's sine condition and performs an exact Fourier transform between its front focal plane (FP1) and its back focal plane (FP2). Following Goodman (*Introduction to Fourier Optics*, 2nd ed., 1996), a perfect lens of this kind has no spherical aberration: paraxial and non-paraxial rays behave identically. An OPL correction ensures that, when a plane wave is focused to a point in FP2, all rays arrive with equal total optical path.

The goal is a reference lens for ray tracing when the lens itself should not introduce aberrations. Typical uses are:

- isolating wavefront aberrations caused by the rest of the system,
- demonstrating how an optical setup built from perfect components behaves,
- wavefront shaping microscopy, where the lens must be perfect for both paraxial and non-paraxial rays when properly aligned.

The lens has no physical diameter, only a focal length `f` and a numerical aperture. A physical diameter can be imposed with an aperture stop. It is added as a single surface with `surface_type="abbe_lens"`.

---

## Table of contents

1. [Summary](#1-summary)
2. [The interaction model](#2-the-interaction-model)
3. [Relation to the thin paraxial lens](#3-relation-to-the-thin-paraxial-lens)
4. [Notes on the interaction model](#4-notes-on-the-interaction-model)
5. [Test cases](#5-test-cases)
6. [AI usage declaration](#6-ai-usage-declaration)
7. [Appendix: derivation of the OPL correction](#7-appendix-derivation-of-the-opl-correction)
8. [References](#8-references)

---

## 2. The interaction model

### 2.1 Conventions
- f is the focal length of the lens
- Lens plane at $z = 0$. FP1 at $z = -f$, FP2 at $z = +f$.
- $n_1$, $n_2$: refractive indices in front of and behind the lens.
- Ray direction cosines $(L, M, N)$ with $L^2 + M^2 + N^2 = 1$. The lateral wave-vector components are $k_x = nL$, $k_y = nM$, and $N = \sqrt{1 - L^2 - M^2}$ in each medium.
- $|N|$ is used such that the model behaves the same for rays travelling in $-z$.

![Ray mapping steps 1 to 4](figures/fig1_mapping.svg)

*Figure 1. The four steps of the interaction model. The incoming ray is back-traced to FP1 (step 2), transformed to FP2 (step 3), and back-traced to the back of the lens (step 4).*

### 2.2 Ray mapping


**Step 1 – Incoming ray.** Position $(x, y, z=0)$ and direction $(L, M, N)$ on the front side of the lens.

**Step 2 – Back-trace to FP1.** The ray is traced backwards to $z = -f$:

$$
x_{FP1} = x - f\,\frac{L}{|N|}, \qquad y_{FP1} = y - f\,\frac{M}{|N|}
$$

**Step 3 – Fourier transform FP1 → FP2.** From the matrix form of the perfect lens for a 2D ($y, z$) system [1]:

$$
\begin{pmatrix} y_2 \\ \sin\theta_2 \end{pmatrix}
=
\begin{pmatrix} 0 & n_1 f \\ -\dfrac{1}{n_2 f} & 0 \end{pmatrix}
\begin{pmatrix} y_1 \\ \sin\theta_1 \end{pmatrix}
$$

In direction-cosine form:

$$
L_{FP2} = -\frac{x_{FP1}}{n_2 f}, \qquad M_{FP2} = -\frac{y_{FP1}}{n_2 f}, \qquad
x_{FP2} = n_1 f\, L, \qquad y_{FP2} = n_1 f\, M
$$

$$
N_{FP2} = \pm\sqrt{1 - \left(L_{FP2}^2 + M_{FP2}^2\right)}
$$

Rays with $L_{FP2}^2 + M_{FP2}^2 \ge 1$ are evanescent. They are extinguished (`i = 0`). The sign of $N_{FP2}$ is copied from the incoming $N$.

**Step 4 – Back-trace from FP2 to the back of the lens.**

$$
x_{new} = x_{FP2} - f\,\frac{L_{FP2}}{|N_{FP2}|}, \qquad y_{new} = y_{FP2} - f\,\frac{M_{FP2}}{|N_{FP2}|}
$$

The OPL is corrected in the same step (Section 2.3).

### 2.3 OPL rule

The correction added to the OPL of each ray is

$$
\Delta\mathrm{opl} = f\,n_1\left(1 - \frac{1}{|N_{FP1}|}\right) + f\,n_2\left(1 - \frac{1}{|N_{FP2}|}\right) - n_1\left(x_{FP1}\,L + y_{FP1}\,M\right)
$$

This is the `d_opd` term in the model. The derivation is in the appendix (Section 8).

Three properties follow directly:

- For a plane wave focused to a point in FP2, the total OPL is the same for all rays, so the OPD is zero.
- For a point source focused to a plane wave in FP2, the total OPL is the same for all rays in the surface at FP2 perpendicular to the plane wave direction.
- Due to the sine condition, the ray position at the lens surface is discontinuous. This is a direct consequence of enforcing the sine condition. 

### 2.4 Code summary
The core of the function `interact_real_rays()` of the interaction model is:

```python
f = self.f
n1 = self.material_pre.n(rays.w)
n2 = self.material_post.n(rays.w)

# Propagation direction (+1 forward, -1 backward) and mirrored |N|, so the
# lens behaves identically for rays travelling along -z.
L, M, N = rays.L, rays.M, rays.N
N_fwd = be.abs(N)

# Backtrace rays from lens plane to front focal plane (FP1)
x_FP1 = rays.x - f * L / N_fwd
y_FP1 = rays.y - f * M / N_fwd

# Apply Fourier transform to go from front to back focal plane (FP2)
L_FP2 = -x_FP1 / (f * n2)
M_FP2 = -y_FP1 / (f * n2)
x_FP2 = n1 * f * L
y_FP2 = n1 * f * M

LM_hypot = L_FP2 * L_FP2 + M_FP2 * M_FP2
valid = LM_hypot < 1.0 - 1e-8  # evanescent rays are extinguished

N_new_fwd = be.sqrt(1.0 - LM_hypot)
N_new = be.copysign(N_new_fwd, N)  # preserve the sign of the z-component

# Back propagate rays from back focal plane (FP2) to lens plane
x_new = x_FP2 - f * L_FP2 / N_new_fwd
y_new = y_FP2 - f * M_FP2 / N_new_fwd

# Optical path correction to ensure every ray has the same total optical path
# if rays are focusd to a single point
d_opd = (
    f * (n1 + n2)  # OPL on-axis through center of lens
    - n1 * (x_FP1 * L + y_FP1 * M)  # Correction for off-axis + angled rays
    - f * n1 / N_fwd  # Correction for anlged rays
    - f * n2 / N_new_fwd  # Correction for off-axis rays
)
```

---

## 3. Relation to the thin paraxial lens

`ThinLensInteractionModel` uses the paraxial lens equation. It is exact only for small angles and small heights, and its error grows off axis (see issue #1248).

Theoretically, the Abbe lens reduces to the thin lens in the paraxial limit. For small angles, $\sin\theta \approx \theta$, $L \approx \theta$, $|N| \approx 1$, and with $n_1 = n_2 = 1$ the step 2–4 mapping becomes:

$$
x_{FP1} = x - f\theta, \qquad \theta_{2} = \theta - \frac{x}{f}, \qquad x_{FP2} = f\theta, \qquad x_{new} = f\theta - f\theta_2 = x
$$

So a ray at height $x$ with angle $\theta$ leaves the lens at the same height with angle $\theta - x/f$. In matrix form this is the thin lens ABCD matrix

$$
\begin{pmatrix} 1 & 0 \\ -1/f & 1 \end{pmatrix}.
$$

One other difference is that the focal distance of the Abbe lens is always f, independently of n1, n2. Whereas the thin paraxial lens has focal distances that scale with n1, n2. Although this might have changed since I have seen this behaviour.

I did not fully compare the two interaction models since I needed a non-pariaxal lens anyway. Feel free to investigate the difference between the two models if this is of value.

---

## 4. Notes on the interaction model

These are the known limitations and behaviours of the model. They should be read before the test cases, since several of the test tolerances depend on them.

### 4.1 Discontinuity in ray position at the lens

There is a discontinuity in $x, y$ for rays entering and exiting the lens. The effect grows with angle and is a direct consequence of the Abbe sine condition, where $y_{exit} \propto \sin\theta_{enter}$ (Figure 2). This is expected behavior of the model. This effect is shown in an exaggerated fashion in figure 1. See [this blog](https://www.keysight.com/blogs/en/tech/sim-des/continued-importance-abbe-sine-condition) for further discussion.

This is unphysical, but so is a perfect lens that satisfies the Abbe condition exactly for all angles. It is a property of the ideal model, not a numerical bug.

### 4.2 Effect on `.draw()`

The `.draw()` function does not properly render the rays, and I suspect due to the discontinuity of the rays. The x, y, z, L, M and N values of the rays are correct and were checked in all test cases. The rendering has not been investigated in depth, since `.draw()` is not central to this use case. Whether and how the rendering should be handled is left to the maintainers.

### 4.3 Sine condition

From the matrix relation from step 3 in section 2.2:

$$
y_2 = n_1 f \sin\theta_1, \qquad \sin\theta_2 = -\frac{y_1}{n_2 f}
$$

so

$$
\frac{y_2}{y_1} = -\frac{n_1\sin\theta_1}{n_2\sin\theta_2}
\quad\Rightarrow\quad
n_2 \sin\theta_2\, y_2 = -\,n_1 \sin\theta_1\, y_1.
$$

So the Fourier transform between FP1 and FP2 follows the sine condition. The minus sign comes from the inversion of the image. In the sine condition $y_1, y_2$ are taken as absolute heights, which removes the minus sign.

### 4.4 Lens equation and tolerances

This model struggles with finite conjugates and the lens does not always perform well with the lens equation. The error tolerances in `test_lens_law_positive` are therefore looser than in the other tests. This is considered acceptable in my project, however the maintainers should decide on whether this is acceptable for Optiland.

### 4.5 Evanescent rays and total internal reflection

When $n_2 < 1$, rays at large angles satisfy $L_{FP2}^2 + M_{FP2}^2 \ge 1$. These are extinguished. The optimisation test with $n_2 = 0.3$ shows this behaviour directly. However, the interaction model contains a square root, which can be problematic in autodifferentiation when its content becomes zero. So far I have not encountered issues with optimization but the optimization test has been very limited, there is room for improvement.

### 4.6 Other points

- The sign of $N$ is preserved so that rays travelling in $-z$ are handled.
- No physical diameter is imposed. Use an aperture stop for that.
- The front and back focal plane is always at a distance $f$ from the lens, independently of n1, n2.

---

## 5. Test cases

The tests are in `tests/test_abbe_lens.py`. The schematic setups for the test functions and the wavefront setup are in Figure 2.

![Schematic setups for the test functions](figures/fig6_test_setups.svg)

*Figure 2. Panels 1 to 5 are the test functions, panels 7 and 8 are the optimisation tests, and panel 6 is the wavefront setup used for the ASM comparison (Section 6).*

### 5.0 Fixture and initialisation

`test_init` checks that the `surface` fixture has the expected focal length, geometry, materials, coating and `surface_type="abbe_lens"`. The fixture takes the `set_test_backend` fixture, so the tests are run against the backend selected by that fixture.

### 5.1 `test_collimated`

Parametrised over $(n_1, n_2)$ = (1, 1) and (1.2, 1.6), and field angles (0, 0) and (0, 20) degrees. Panel 1 of Figure 2.

- Object at infinity, `f = 2.5`, wavelength 882 nm, `NA = 0.05`, EPD set from the objective diameter.
- The lens is `abbe_lens` at surface 1; the image is at the back focal plane.
- The OPL is corrected at the screen by adding $n_1\,\vec k_0\cdot\vec r_0$, where $\vec r_0$ is the FP1 position of the launch ray. That is, by adding $n_1 (xL + yM)$. This correction is applied since for a plane wave the rays are in phase on the wavefront. When the resulting plane wave is angled, the wavefront is as well.

Checks:

- OPL equal for all rays within $10^{-6}$.
- Positions at the focus have zero standard deviation.
- Direction cosines sum to 1.
- Focus at $(x, y) = (n_1 f\sin\theta_x,\ n_1 f\sin\theta_y)$.

### 5.2 `test_pointsource`

Parametrised over $(n_1, n_2)$ = (1, 1) and (1.6, 1.2), and object heights (0, 0) and (0, 0.5). Panel 2 of Figure 2.

- Point source at FP1 (`object_height` field, object distance $f$).
- The OPL correction $-n_2(x_{new}L_{FP2} + y_{new}M_{FP2})$ is applied to the rays at the output plane. This correction is applied since for a plane wave the rays are in phase on the wavefront. When the resulting plane wave is angled, the wavefront is as well.

Checks:

- OPL equal for all rays.
- All rays have the same direction.
- Direction equals $-h/(n_2 f)$ in $x$ and $y$.
- Direction cosines sum to 1.

### 5.3 `test_lens_law_positive` (finite conjugates)

Parametrised over $(n_1, n_2)$ = (1, 1), (1, 1.5), (1.5, 1). Panel 3 of Figure 2.

- Object at $s_1 = 2.6f$, image at $s_2 = f + \dfrac{n_1 n_2 f^2}{s_1 - f}$ from the lens equation.
- Object height 0.5 mm.
- Tolerances are looser than in the other tests: OPL $10^{-2}$, position $10^{-3}$, direction-cosine norm $10^{-6}$. The infinity-corrected lens is not perfect fro finite conjugates.

Checks:

- OPL equal for all rays within $10^{-2}$.
- Rays converge to a single point within $10^{-3}$.
- Direction cosines sum to 1.

This test is the only one that uses a finite object distance. It is relevant to the open question on finite conjugates (Section 4.5). As mentioned before, the tolerance for this test is lowered, since this lens does not handle finite conjugates well. For my work this is acceptable, however this is something to be aware of.

### 5.4 `test_4f_system`

Parametrised over $(n_1, n_2)$ = (1, 1), (0.9, 1.2), (1.2, 0.9) and field angles (0, 0) and (0, 10) degrees. Panel 4 of Figure 2.

- Two Abbe lenses with $f_1 = 0.5$ and $f_2 = 0.25$, separated by $f_1 + f_2$. Magnification $m = -f_1/f_2 = -2$.

Checks:

- Output direction is $m\sin\theta$.
- Output position is $m$ times the input position.
- OPL equal for all rays.
- Direction cosines sum to 1.

### 5.5 `test_bidirectional_trace`

Parametrised over $(n_1, n_2)$ = (1, 1), (1.2, 0.9), (0.9, 1.2). Panel 5 of Figure 2.

- Source at FP1 of the first lens, a mirror at FP2 (material `"mirror"`), and the same lens traversed again on the way back.

Checks:

- Returned rays match the launch rays in position within $10^{-6}$.
- Returned direction is the negative of the launch direction.
- Total OPL equals $2(n_1 + n_2) f$.

### 5.6 Optimisation tests (`TestAbbeLensOptimization`)

System: `f = 20` mm, `NA = 0.82`, source initially at distance $f + d$ with defocus $d = -10$ mm. The thickness of the source (surface 0) is optimised. Panels 7 and 8 of Figure 2.

| Test | $(n_1, n_2)$ | Merit | Expected result |
|---|---|---|---|
| `test_optimize_to_collimated_beam` | (1.3, 1.0), (1.0, 0.3) | drive $\langle L^2 + M^2\rangle \to 0$ | source ends at $f$; merit reaches 0; $N \approx 1$ |
| `test_optimize_to_perpendicular_rays` | (1.0, 0.3) | drive $\langle L^2 + M^2\rangle \to 1$ (i.e. $N \to 0$) | source moves beyond $-60$ mm; merit stays above 0.1 and oscillates; all but the chief ray have $\lvert N\rvert < 10^{-3}$ |

The second test is the case where $n_2 < 1$ makes $L_{FP2}^2 + M_{FP2}^2$ exceed 1 for large angles. Those rays are evanescent and extinguished. I think the oscillating merit is due to the rays reaching N=0 are extinguished, which makes the merit increase again, then making N slightly increase makes the rays valid again and the merit decrease, etc.

### 5.7 Test parameter summary

| Test | Parameters swept | Main checks |
|---|---|---|
| `test_init` | none | fixture attributes |
| `test_collimated` | $n_1, n_2$; field angle | equal OPL, focus position $n_1 f\sin\theta$, unit direction |
| `test_pointsource` | $n_1, n_2$; object height | equal OPL, equal direction $-h/(n_2 f)$, unit direction |
| `test_lens_law_positive` | $n_1, n_2$ | equal OPL (loose), convergence (loose), unit direction |
| `test_4f_system` | $n_1, n_2$; field angle | magnification $-2$, equal OPL, unit direction |
| `test_bidirectional_trace` | $n_1, n_2$ | round-trip position and direction, OPL $= 2(n_1+n_2)f$ |
| `test_optimize_to_collimated_beam` | $n_1, n_2$ | source at $f$, merit 0, $N \to 1$ |
| `test_optimize_to_perpendicular_rays` | $n_2 = 0.3$ | source far away, merit above 0.1, TIR behaviour |


---

## 6. AI usage declaration

AI has been used to generate this .md document, based on my code and images of my handwritten notes and derivations. I have proofread this file to ensure its correctness. Additionally, AI has been used to rewrite the pytest functions to be more similar to the pytest functions of the then paraxial interaction model.

---

## 7. Appendix: derivation of the OPL correction

This appendix follows the order of the handwritten derivation.

### 7.1 Setup: what the correction replaces

When an Abbe lens is used, the OPL must be corrected. A ray tracer traces every ray to the lens surface, and these extra paths are shown in Figure 2 [in this blog](https://www.keysight.com/blogs/en/tech/sim-des/continued-importance-abbe-sine-condition). A perfect lens does has zero OPD when light is focused to a point source, whether or not on the optical axis. Similarly, parallel rays in a collimated beam have the same OPL at the wavefront of the beam. The correction ensures this.


### 7.2 LMN notation

The direction of the ray from the point source at FP1 is written as $\hat{\mathrm{dir}}_1 = (L_1, M_1, N_1)$, with components along the axis and in the lateral direction. The ray is parametrised as

$$
\vec r(t) = \vec r_0 + t\,N_1, \qquad \text{take } z = 0 \text{ at the lens.}
$$

### 7.3 Backward trace to FP1 (absolute length)
This correction is determined by looking at an on-axis point source at FP1 that becomes a plane wave at FP2. $\Delta_1$ is the additional pathlength for rays compared to the chief ray that is present between FP1 and the lens.

At FP1, $z = -f$. The backward trace gives

$$
-f = t\,N_1 \quad\Rightarrow\quad t = \frac{f}{|N_1|}.
$$

This $t$ is the absolute length of the ray from FP1 to the lens. A triangle can be formed with lenghts $f$, $t=f+\Delta_1$ (hypothenuse) and one other length.



### 7.4 Extra path Delta_1

Since $f + \Delta_1 = t$,

$$
f + \Delta_1 = \frac{f}{|N_1|} \quad\Rightarrow\quad \Delta_1 = f\left(\frac{1}{|N_1|} - 1\right).
$$

The correction for the point source is therefore

$$
\text{correction}_{\Delta_1} = n_1\Delta_1 = n_1 f\left(\frac{1}{|N_1|} - 1\right).
$$


### 7.5 Collimated source (back side)

For a collimated source, the same triangle applies on the image side and the additional path length is $\Delta_2$.


$$
f + \Delta_2 = t = \frac{f}{|N_2|} \quad\Rightarrow\quad \Delta_2 = f\left(\frac{1}{|N_2|} - 1\right),
$$

$$
\text{correction}_{\Delta_2} = n_2\Delta_2 = n_2 f\left(\frac{1}{|N_2|} - 1\right).
$$

### 7.6 Off-axis point source or angled collimated beam
For an off-axis point source, the resulting plane wave is angled. A third OPL correction is determined such that the rays in this plane wave are in-phase on the wavefront. In this scenario this wavefront does not align with FP2. This correction also corrects for the opposite scenario where an angled plane wave is focused to an off-axis point.

using geometry, the correction was derived to be:

$$
\text{correction}_{\Delta_3} = n_1(x_1L_1 + y_1M_!)
$$

This is the projection of the position vector on the wave vector in FP1. Note that $n_1(x_1L_1 + y_1M_1) = -n_2(x_2L_2 + y_2M_2)$.

### 7.7 Combining the terms into the implemented rule

The additional path lengths are removed by subtracting $\text{correction}_{\Delta_1} + \text{correction}_{\Delta_2} + \text{correction}_{\Delta_3}$ from the OPL. Together,

$$
\Delta\mathrm{opl} = \big(n_1\Delta_1 + n_2\Delta_2\big) + n_1\big(x_{FP1}L + y_{FP1}M\big)
= f n_1\left( \frac{1}{|N_{FP1}|} - 1\right) + f n_2\left( \frac{1}{|N_{FP2}| - 1}\right) + n_1\big(x_{FP1}L + y_{FP1}M\big).
$$

$$
OPL = OPL - \Delta\mathrm{opl}
$$

---

## 8. References

1. J. W. Goodman, *Introduction to Fourier Optics*, 2nd ed., McGraw-Hill, 1996. Perfect lens and Fourier transform between focal planes; OPD discussion on p. 145.
2. Abbe sine condition. https://en.wikipedia.org/wiki/Abbe_sine_condition
3. optiland issue #1325. Feature request: A theoretical non-paraxial perfect lens that complies with the Abbe sine condition.
4. optiland issue #1248. Thin lens interaction model breaks down off axis.
