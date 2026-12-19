# mbd-core

English | [日本語](README.ja.md)

Multibody core with rigid bodies and a floating-frame modal body. Every body owns a variable-length coordinate block whose first seven entries are a floating frame. A modal body appends one coordinate per mode. Joints call the body for point and vector Jacobians, so the joint code does not change when a body grows modal columns.

The headline model is a single-cylinder slider-crank, first rigid, then with a beam Craig–Bampton piston, then with a 3D HEX20 solid piston. A simple pendulum and a double pendulum are the small sanity checks.

## System Architecture

![Rust CAE/MBD Whole-System Architecture](docs/figures/whole_system_architecture.svg)

This repository is part of a four-repository Rust CAE/MBD suite:

1. [rust-piston-cad](https://github.com/shvyac/rust-piston-cad) — Stage 1 — 3D parametric CAD
2. [rust-piston-mesher](https://github.com/shvyac/rust-piston-mesher) — Stage 2 — 3D hexahedral / tetrahedral mesher
3. **[mbd-rust](https://github.com/shvyac/mbd-rust)** (this repository) — Stage 3 — 3D FE Craig–Bampton reduction and MBD solver
4. [rust-piston-post](https://github.com/shvyac/rust-piston-post) — Stage 4 — 3D CAE/MBD post-processor

## Layout

| Module | Role |
| --- | --- |
| `body` | `Body` trait and `RigidBody`. Mass matrix, gyroscopic force, point and vector Jacobians. |
| `modal` | Floating-frame modal body, inertia shape integrals, and the `MBC 1` component file. |
| `reduction` | 3D Euler–Bernoulli beam and its Craig–Bampton reduction. No external FE package. |
| `fem3d` | `HEX8` / `HEX20` assembly, CalculiX `.inp` and JSON mesh import, built-in all-hex piston. |
| `cb3d` | Sparse Craig–Bampton reduction of a solid mesh to an `MBC 1` body. |
| `sparse` | Symmetric sparse matrix, Cholesky solve, and subspace eigeniteration. |
| `system` | Markers, joints, applied loads, rheonomic drives, assembly of `Φ` and `Φ_q`. |
| `solver` | Kinematic Newton solves, index-3 generalized-α, minimum-norm reactions. |
| `engine` | Single-cylinder geometry, gas pressure, and an independent planar inverse-dynamics check. |
| `pendulum` | Simple and double pendulum builders. |

A body owns `nq` coordinates. A rigid body has `nq = 7`, the block `[r (3), p (4)]`, with the center of mass at the body origin and `p` a scalar-first unit quaternion. A modal body has `nq = 7 + n_modes` and appends `η`. Joints never assume a block length. They ask the body for `∂p_world/∂q` and `∂u_world/∂q`. A stored node at the joint's local point contributes the modal columns `A(p) Φ_node`. A point that is not a node moves with the floating frame only. Orientation constraints follow the floating frame: elastic rotations at a node are not part of the joint.

## Rotation

Euler parameters, not a Lie-group update. They are the reference coordinates used by the floating-frame formulations this crate is aimed at (Shabana, Nikravesh, the EXUDYN style of FFRF), and the unit-norm constraint is polynomial. `ω_local = 2 G(p) ṗ` with Nikravesh's `G`, so `ṗ = (1/2) Gᵀ ω_local` on the unit sphere. `G` is linear, and `G Gᵀ = I`, `G p = 0` for a unit quaternion.

Constraint Jacobians use the algebraic derivative `∂(A(p) u)/∂p` of the quadratic rotation map. The virtual-rotation formula `-2 A skew(u) G` matches that derivative only for rates tangent to the unit sphere. The radial column differs, and a Newton correction has a radial component, so the residual uses the algebraic columns. The mass matrix, the gyroscopic force, and the map from a generalized moment back to a torque still use `G`, which annihilates the radial component.

## Constrained equations

Index-3 DAE, enforced at position level:

```text
M(q) a + Φ_q(q, t)ᵀ λ = Q(q, v, t)
Φ(q, t) = 0
```

`Q` contains the gyroscopic force, gravity, and the applied loads. The time integrator is the generalized-α method of Chung and Hulbert:

```text
α_m = (2 ρ_∞ − 1) / (ρ_∞ + 1)
α_f = ρ_∞ / (ρ_∞ + 1)
γ = 1/2 − α_m + α_f
β = 1/4 (1 − α_m + α_f)²
```

`ρ_∞ = 1` is the trapezoidal Newmark rule. Inside each step, Newton drives the position constraint with `r_λ = Φ / (β h²)`. The iteration matrix starts from

```text
[ (1 − α_m) M    (1 − α_f) Φ_qᵀ ]
[ Φ_q            −ε I            ]
```

and, unless `configuration_tangent` is set false, adds four central-difference blocks on the leading `n × n` part. With `q = q_pred + β h² a` and `v = v_pred + γ h a` the weights are

```text
(1 − α_m) β h² · ∂(M a)/∂q
−(1 − α_f) β h² · ∂Q/∂q
−(1 − α_f) γ h  · ∂Q/∂v
(1 − α_f) β h² · ∂(Φ_qᵀ λ)/∂q
```

`∂Q/∂v` is the quadratic-velocity Jacobian (gyroscopic force, plus damping when a modal body has it). `∂(Φ_qᵀ λ)/∂q` is the geometric stiffness. The difference step is `10⁻⁷`. Quaternions are not renormalized inside it, because the algebraic Jacobian is the derivative off the unit sphere as well as on it. The same difference reproduces `∂(Φ_qᵀ λ)/∂p = 2 λ I` for the unit-norm constraint exactly.

On the fired rigid engine (`ρ_∞ = 1`, `h = 10⁻⁴ s`, 769 steps, 4.0026 revolutions) the tangent does not move the converged step:

| | Tangent off | Tangent on |
| --- | ---: | ---: |
| Newton mean / max | 3.00 / 3 | 2.94 / 3 |
| Mechanical energy | 2240.439789 → 2256.049927 J | 2240.439789 → 2256.049922 J |
| Energy rise | 15.610138 J | 15.610134 J |
| Gas work + brake + rise | residual 15.840185 J | residual 15.840180 J |
| End speed | 3010.4221 rpm | 3010.4221 rpm |
| Wall clock | 0.0277 s | 0.2062 s |

The residual of 15.84 J is the trapezoidal truncation of the combustion spike together with the velocity projection. It is already the defect of a step whose residual Newton has driven to the tolerance, so a more accurate iteration matrix does not remove it. The tangent is what makes the iteration count drop, and it is the matrix the modal piston needs.

`rk4_step` is an explicit Runge–Kutta baseline with Baumgarte stabilization (`α = 20`, `β = α²`). It is not used for the numbers below.

## Redundant constraints

A planar mechanism written with spatial revolutes is overconstrained. Counting the engine with a revolute at the wrist as well as at the crank pin:

| Model | Coordinates | Constraints | Rank | DOF | Redundant |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kinematic, spherical wrist | 21 | 22 | 21 | 0 | 1 |
| Dynamic, spherical wrist | 21 | 21 | 20 | 1 | 1 |
| Dynamic, revolute wrist | 21 | 23 | 20 | 1 | 3 |

The 21 coordinates are three floating frames. Three of the constraints are the quaternion norms. The rest are the main-bearing revolute (5), the crank-pin revolute (5), the wrist (3 if spherical, 5 if revolute), the cylinder prismatic (5), and, in the kinematic model, one crank-angle drive.

The default wrist is spherical. That is the non-redundant joint set as far as a spherical joint can make it: the two bending constraints of a third revolute are never written. One geometric dependency remains, because the out-of-plane closure is already implied by the two parallel revolutes together with the cylinder guide. Rank is computed from the singular values of `Φ_q` with cutoff `10⁻⁸ σ_max`.

The solver does not require full rank either.

- Kinematic position, velocity, and acceleration use damped least squares, `Jᵀ J + ε I`, with `ε = 10⁻¹²` relative to the scale of the normal matrix.
- The index-3 Newton matrix puts a Tikhonov term `−ε I` (`ε = 10⁻⁸`) on the multiplier block.
- Reactions that are reported, or compared with the planar model, are recomputed from the Moore–Penrose pseudoinverse of `Φ_qᵀ` (SVD cutoff `10⁻¹⁰`). The Tikhonov shift is not left in those forces.

`WristModel::Revolute` keeps the all-revolute pin set, with three redundant constraints. It tracks the piston just as closely. Its minimum-norm reactions also match the planar inverse dynamics, to about a millinewton, because the redundant rows are the bending and out-of-plane constraints and the minimum-norm solution puts essentially no extra in-plane force on them.

## Single-cylinder model

Square 86 mm × 86 mm single, connecting rod 145 mm. Displacement `499.56 cm³`, rod ratio `λ = r/ℓ = 0.2966`. The crank is balanced, so its center of mass is on the main-bearing axis. The piston center of mass is at the wrist pin. Gravity is `(0, −9.81, 0)`. The cylinder axis is `+Y` and the crank axis is `+Z`. Crank angle is zero at top dead center; positive rotation about `+Z` moves the throw from `+Y` toward `−X`.

| | Mass | Inertia about the body origin |
| --- | ---: | --- |
| Crankshaft + flywheel | 6.00 kg | `Ixx = Iyy = 0.020`, `Izz = 0.045` kg·m² |
| Connecting rod | 0.45 kg | `Ixx = Izz = 9.0×10⁻⁴`, `Iyy = 1.2×10⁻⁴` kg·m² |
| Piston | 0.35 kg | `Ixx = Izz = 2.5×10⁻⁴`, `Iyy = 3.2×10⁻⁴` kg·m² |

`Izz` of the crank is a 5.2 kg disk of radius 125 mm (`½ m R² ≈ 0.0406`) plus the crank webs. The rod center of mass is 58 mm from the crank pin toward the wrist. `Izz` of the rod sits a little above the uniform-rod value `m ℓ²/12 ≈ 7.9×10⁻⁴`, for a big-end-heavy rod.

The gas load is not a calibrated combustion model. Absolute pressure is a polytropic motored curve referenced to bottom dead center (`n = 1.30`, `P_bdc = P_crankcase = 1×10⁵ Pa`, compression ratio 10) plus one Gaussian per revolution (peak `3.5 MPa`, center 12° after top dead center, `σ = 18°`). The force on the crown is `(P − P_crankcase) × area` along `−Y`. The cycle-mean indicated torque of that curve is **27.168 N·m**. The dynamic run applies the opposite torque as a brake, so the mean crank acceleration stays near zero.

![Single-cylinder engine model schematic](docs/figures/model_engine.svg)

## Running

```bash
cargo test
cargo clippy --all-targets -- -D warnings
cargo run --release --example pendulum
cargo run --release --example double_pendulum
cargo run --release --example engine
cargo run --release --example flexible_engine
cargo run --release --example solid_piston_engine
```

The examples write CSV and SVG under `output/` (gitignored) and the figures checked in below. Release timings are from one run on the machine that produced this file; they are wall-clock times of the loop named in each row, not of process startup.

## Validation

![Pendulum model schematics](docs/figures/model_pendulums.svg)

### Simple pendulum

Uniform rod, length 1 m, mass 1 kg, released from rest at 2° from the downward vertical. Small-angle period `2π √(2L / 3g) = 1.637947 s`. Generalized-α with `ρ_∞ = 1`.

| | |
| --- | --- |
| Size | 7 coordinates, 6 constraints, rank 6, 1 DOF |
| Step | `h = 2×10⁻³ s`, 4000 steps (8 s) |
| Wall clock | 0.017 s |
| Period | 1.638079 s, absolute error `1.33×10⁻⁴ s` (relative `8.1×10⁻⁵`) |
| Energy | drift `2.6×10⁻⁸ J` |
| Constraints | `\|Φ\|_∞ = 2.8×10⁻¹⁶` |

![Simple pendulum angle](docs/figures/pendulum_angle.svg)

### Double pendulum

Two rods of length 1 m and mass 1 kg, released from 30° and −20°. `h = 10⁻³ s`, 4000 steps (4 s), `ρ_∞ = 1`. 14 coordinates, 12 constraints, rank 12, 2 DOF. Wall clock 0.051 s. Constraint residual `2.3×10⁻¹⁵`. Mechanical energy starts at −17.353 J and drifts by at most `1.7×10⁻² J`.

![Double pendulum](docs/figures/double_pendulum.svg)

### Engine, constant 3000 rpm

Spherical wrist, crank driven at `ω = 3000 π / 30`. One revolution is sampled at every degree: 361 stations, `Δt = 5.556×10⁻⁵ s`. The wall clock of that sweep, including the velocity solve, the acceleration solve, and the pseudoinverse reactions, is **0.027 s**. The same sweep with a revolute wrist takes 0.030 s.

Against the closed-form slider-crank position, velocity, and acceleration, and against an independent planar Newton–Euler balance:

| | Spherical wrist | Revolute wrist |
| --- | ---: | ---: |
| max `\|y − y_ref\|` | `1.4×10⁻¹² m` | `1.4×10⁻¹² m` |
| max `\|v − v_ref\|` | `1.6×10⁻⁹ m/s` | `1.6×10⁻⁹ m/s` |
| max `\|a − a_ref\|` | `2.1×10⁻⁴ m/s²` | `2.1×10⁻⁴ m/s²` |
| max reaction error | `4.7×10⁻⁴ N` | `1.5×10⁻³ N` |
| max `\|Φ\|_∞` | `8.2×10⁻¹³` | `8.2×10⁻¹³` |

Piston acceleration at top dead center is `−5502.47 m/s²`. Peak cylinder side force is 539 N. Peak main-bearing resultant is 3995 N. A few stations:

| Angle | Piston y (m) | v (m/s) | a (m/s²) | Main bearing (N) | Side (N) |
| ---: | ---: | ---: | ---: | --- | ---: |
| 0° | 0.188000 | 0.000 | −5502.47 | (0, −3995.46) | 0.00 |
| 30° | 0.180636 | −8.509 | −4333.11 | (97.47, −3222.19) | 475.46 |
| 90° | 0.138477 | −13.509 | 1317.83 | (1061.00, 765.16) | 84.86 |
| 180° | 0.102000 | 0.000 | 2985.39 | (0, 2794.82) | 0.00 |
| 270° | 0.138477 | 13.509 | 1317.83 | (−1061.00, 765.16) | −84.86 |

At rest, the same reaction recovery puts the whole weight `(6 + 0.45 + 0.35) × 9.81 = 66.708 N` on the main bearing, matching the planar statics to `10⁻⁶ N`.

![Piston acceleration at 3000 rpm](docs/figures/engine_acceleration.svg)

![Main-bearing and cylinder side force](docs/figures/engine_reactions.svg)

### Engine, fired, with flywheel and brake

Spherical wrist, no drive. Initial speed 3000 rpm, gas force as above, brake torque `−27.168 N·m`. Generalized-α, `ρ_∞ = 1`, `h = 10⁻⁴ s`. The run stops at the first step past four revolutions: **769 steps**, 4.0026 revolutions. Mean Newton count is 3, maximum 3.

| | |
| --- | --- |
| Integration wall clock, tangent off | **0.028 s** (0.026 s before this term existed) |
| Same run with the tangent on | 0.156 s in `examples/engine`, 0.206 s in the side-by-side timer |
| Same run plus inverse dynamics at every step, tangent on | 0.210 s |
| `\|Φ\|_∞` | `2.2×10⁻¹⁶` |
| Piston y / v / a versus the analytical slider-crank at the instantaneous `ω`, `α` | `1.7×10⁻¹⁶ m`, `3.2×10⁻¹² m/s`, `8.3×10⁻⁴ m/s²` |
| Joint reactions versus planar inverse dynamics | `2.1×10⁻³ N` |
| Momentum residual of the KKT system | `8×10⁻¹²` |
| Crank speed | start 3000.00 rpm, min 2999.92, max 3181.95, end 3010.42 |
| Gas work / brake work | 683.05 J / −683.28 J |
| Mechanical energy | 2240.44 J → 2256.05 J |

Four revolutions of the pressure curve do `4 × 2π × 27.168 = 682.81 J` of gas work. Over the 4.0026 revolutions actually integrated that is 683.25 J, against 683.05 J measured from the piston force and displacement. The brake cancels it to 0.23 J. The mechanical energy nevertheless rises by 15.610 J. That rise is the integrator, not the gas model: it matches the 10.42 rpm the flywheel is fast at the end (`I_zz ω Δω ≈ 15.4 J`). Turning on geometric stiffness and the quadratic-velocity tangent leaves the rise at 15.610 J and the end speed at 3010.4221 rpm; see the table above. The constraint residual stays at roundoff, and the inverse-dynamics reactions stay within a few millinewtons of the planar balance.

![Crank speed, fired](docs/figures/engine_dynamic_rpm.svg)

![Cylinder pressure](docs/figures/engine_pressure.svg)

## Flexible piston

`ModalBody` is a floating-frame body. A material point is `r = R + A(p) (ū + Φ η)`. The mass matrix and the quadratic-velocity force are built from the shape integrals of Shabana's FFRF (mass, static moment `S`, inertia `J0 + J1 η + J2 η η`, modal angular-momentum coefficients `Γ`, and the outer products that make the centripetal modal force). Those integrals are checked against a direct sum over the same mass points. Modal stiffness and a diagonal damping `2 ζ ω` (or a Rayleigh matrix `α M + β K`) enter `Q`. Elastic energy `½ ηᵀ K η` is part of the mechanical energy. Gravity acts at the deformed center of mass.

The piston is not a commercial mesh. `reduction` builds a straight 3D Euler–Bernoulli beam (12 degrees of freedom per element, consistent mass), runs a Craig–Bampton reduction with the wrist and the crown as boundary nodes, and keeps the flexible eigenvectors of that reduced pencil. Constraint modes of a single free node are the rigid-body modes, so they leave the basis when the six rigid eigenvalues are dropped; the fixed-interface modes, together with both ends retained as boundaries, are what approximate the free-free spectrum. The component is written and read back through the text format below before the engine runs, so the file path is the one a later Nastran import would use.

![Craig–Bampton flexible piston model schematic](docs/figures/model_flexible_piston.svg)

### Component file `MBC 1`

Whitespace-separated, `#` comments. Row-major matrices.

```text
MBC 1
name piston
n_modes 4
stiffness <rows> <cols> <values...>
damping <rows> <cols> <values...>
modal_mass <rows> <cols> <values...>
mass <kg>
c0 <x> <y> <z>
s <3> <n_modes> <values...>
j0 <3> <3> <values...>
j1 <count> <nine values per 3×3 block>
j2 <count> ...
gamma0 <3> <n_modes> ...
gamma1 <count> <3*n_modes values per block>
u_phi <n>
b <count> ...
q_outer <count> ...
n_nodes <count>
nodes
<id> <x> <y> <z> <1 if interface> <3*n_modes shape values>
```

`ModalBody::write_mbc` and `ModalBody::read_mbc` are the codec. A Nastran, Code_Aster, or CalculiX exporter would fill the same fields and is not implemented:

- Nastran: DMIG mass and stiffness, or the OP2 matrices, plus the mode-shape columns at the interface grids.
- Code_Aster: `MODE_ITER_SIMULT` or `DEFI_BASE_MODALE` with `MODE_STAT`, and the reduced `MACR_ELEM_DYNA` matrices.
- CalculiX: `*FREQUENCY` and `*SUBSTRUCTURE GENERATE`, or the `.mtx` matrices, at the retained nodes.

### Beam checks

A rectangular aluminum beam, 20 mm × 40 mm, `E = 70 GPa`, `ρ = 2700 kg/m³`.

Cantilever, four elements, tip load 1000 N, length 0.8 m. The tip moves `9.142857142857×10⁻² m`. Euler–Bernoulli `P L³ / (3 E I)` is the same value; the relative error is `4.4×10⁻¹⁴`. One cubic element already contains that solution, and the mesh does not spoil it.

Free-free bending, 16 elements, Craig–Bampton with both ends as boundaries and eight fixed-interface modes, first three flexible frequencies of the reduced body:

| Mode | Reduced (rad/s) | Analytical `(βL)² √(EI/μ) / L²` | Relative |
| --- | ---: | ---: | ---: |
| 1 | 657.771737 | 657.712769 | `9.0×10⁻⁵` |
| 2 | 1315.969100 | 1315.425537 | `4.1×10⁻⁴` |
| 3 | 1814.723220 | 1813.010575 | `9.4×10⁻⁴` |

`βL` is 4.73004074, 7.85320462, 10.99560784. The two bending planes split mode 1 from mode 2 because the section is rectangular.

Stiff limit: the same piston with `K` multiplied by `10⁶` and `ζ = 0`, against a rigid body with the piston's mass and `J0` and the same wrist and crown. Over 40 steps at 3000 rpm the crank angle stays inside `10⁻⁴ rad` and the crank speed inside `0.02 rad/s`. The modal amplitudes stay under `10⁻⁶`.

### Fired engine with the modal piston

Skirt length 55 mm, mass 0.35 kg, aluminum (`E = 70 GPa`, `ν = 0.33`, `ρ = 2700`). The area is `m / (ρ L)`. Bending inertia is the circular tube of outer radius 40 mm with that area. Eight beam elements. Craig–Bampton boundaries at the wrist and the crown, four fixed-interface modes, four retained free-free modes, `ζ = 0.02`. The floating-frame origin is the undeformed center of mass, halfway between wrist and crown. Gas pressure is applied at the crown node. The cylinder joint still guides the frame, so the piston axis stays on `Y`.

Retained frequencies: 179998.451, 320697.129, 367508.676, 636373.213 rad/s (28.6 kHz to 101 kHz). A step of `10⁻⁴ s` spans several of those periods. With `ρ_∞ = 1` the axial reactions ring by about 2.6 kN. The fired comparison therefore uses `ρ_∞ = 0`, which dissipates the unresolved modes. The same setting on the rigid engine is the baseline, because `ρ_∞ = 0` also removes 715 J from the rigid flywheel; that loss is the integrator, and it is the same size in both runs.

| | Rigid, `ρ_∞ = 0` | Modal piston, `ρ_∞ = 0` |
| --- | ---: | ---: |
| Coordinates, constraints, rank, DOF | 21, 21, 20, 1 | 25, 21, 20, 5 |
| Steps / revolutions | 843 / 4.0007 | 843 / 4.0028 |
| Integration wall clock | 0.229 s | 0.428 s |
| Instrumented wall clock | — | 0.483 s |
| Newton mean / max | 2.99 / 3 | 2.97 / 3 |
| End / min / max rpm | 2475.2343 / 2475.2343 / 3127.4132 | 2478.0716 / 2478.0716 / 3127.6005 |
| Peak \|side\| / \|main\| / \|wrist\| | 2424.3683 / 27132.8703 / 28659.3634 N | 2426.8765 / 27130.8264 / 28660.4006 N |
| Change versus the rigid run | | +2.837 rpm, side +2.51 N, main −2.04 N, wrist +1.04 N |
| Peak crown \|Φ η\| | | `4.891575×10⁻⁶ m`, all of it axial |
| Peak \|η\| | | mode 1: `1.670791×10⁻⁶`; the other three stay under `10⁻¹⁷` |

The crown motion is the axial compression. `F L / (E A)` at 30 kN is about 10 μm of end-to-end shortening; the crown's `4.9 μm` relative to the center of mass is half of that. Bending is not excited: the gas force and the wrist lie on the cylinder axis. Over the first 8 ms, with the same `ρ_∞ = 0`, the side force stays within 10 N of the rigid engine and the main and wrist forces stay within 500 N. The 500 N bound is the startup of the axial mode, not a steady offset; the four-revolution peaks above differ by 1 to 3 N.

![Crown deformation](docs/figures/flexible_deformation.svg)

`cargo run --release --example flexible_engine` writes `output/flexible_summary.txt`, `output/piston.mbc`, and `output/flexible_engine.csv`.

## 3D solid piston

`fem3d` assembles isotropic `HEX8` (`C3D8`, 2×2×2 Gauss) and `HEX20` (`C3D20`, 3×3×3 Gauss) elements. Consistent mass is the default; lumped mass is available and both recover the total mass and the center of mass of a brick. A CalculiX / Abaqus deck may contain `*NODE`, `*ELEMENT, TYPE=C3D8` or `C3D20` with continuation lines, `*NSET` (including `GENERATE`), and optional `*ELASTIC` / `*DENSITY`. The JSON mesh uses `nodes`, `elements`, `element_type`, `node_sets`, and `material`.

The built-in piston is an all-hex solid: 86 mm bore, 55 mm height, crown, under-crown cavity, and a wrist-pin bore along `Z`. Default HEX20 mesh: 638 nodes, 88 elements, 1914 degrees of freedom, mass 0.33439 kg. Craig–Bampton retains every translational degree of freedom of `WRIST_PIN` and `CROWN` (339 boundary degrees of freedom) plus 12 fixed-interface modes, then keeps 8 free-free flexible modes. The wrist joint and the gas force use averaged master nodes. Shape integrals are Gauss integrals of the nodal modes. The component is written to `output/solid_piston_3d.mbc`.

HEX20 checks, release:

| Check | Result |
| --- | --- |
| Cantilever tip, 0.40 m × 16 mm × 20 mm, 200 N | 8.671674×10⁻³ m vs `PL³/(3EI)` 8.928571×10⁻³ m, relative 2.877×10⁻² |
| Free-free first bending | 3283.972 rad/s vs 3288.564 rad/s, relative 1.40×10⁻³ |
| Free-free first axial | 39985.470 rad/s vs `π/L √(E/ρ)` 39990.517 rad/s, relative 1.26×10⁻⁴ |
| Free-free rigid modes | 6 eigenvalues with `|ω²| < 2×10⁻⁴` |

Fired engine, `ρ_∞ = 0`, `h = 10⁻⁴ s`, 843 steps, about 4 revolutions. The catalog rigid piston is 0.35 kg; the solid mesh is 0.33439 kg, so the flexibility comparison uses a rigid body with the solid mass and inertia.

| | Catalog rigid | Mass-matched rigid | HEX20 piston |
| --- | ---: | ---: | ---: |
| Reduction wall clock | — | — | 1.359 s |
| Integration wall clock | 0.229 s | 0.232 s | 0.863 s |
| End rpm | 2475.2343 | 2475.2476 | 2473.2379 |
| Peak side / main / wrist (N) | 2424.368 / 27132.870 / 28659.363 | 2432.811 / 27198.626 / 28725.329 | 2431.985 / 27199.254 / 28915.564 |
| Change vs mass-matched rigid | | | −2.010 rpm, side −0.826 N, main +0.629 N, wrist +190.235 N |
| Peak crown / skirt deformation | | | 41.907 µm / 88.413 µm |

Retained frequencies: 6.158, 6.167, 10.496, 14.332, 14.332, 16.032, 18.725, 20.083 kHz. The labels from the nodal shapes are crown bending, skirt ovalization, axial crown compression, a crown-bending pair, skirt bending, wrist-pin deformation, and skirt bending. The fired response is carried by the axial mode (`|η|` peak 7.29×10⁻⁶) and the last skirt mode (`|η|` peak 1.60×10⁻⁵).

`cargo run --release --example solid_piston_engine` also writes `output/solid_piston_results.json`: mesh nodes, hex corners, surface quads, mode shapes, and a time history of crank angle, piston pose, and modal amplitudes.

## Roadmap

- Read Nastran DMIG/OP2 or a CalculiX results file. The `.inp` mesh importer is in place; the reduced matrices still come from the in-code assembler.
- A finer piston mesh. The demo mesh is coarse enough to reduce in about a second, and the pin bore is a projected stair-step.
- Elastic rotation at an interface node, so a fixed or revolute joint can clamp the boundary rotation and not only the boundary translation.
- A quasi-static (or much smaller) step for modes whose period is far below `h`, so a fired run can keep `ρ_∞ = 1` without the axial reaction ring.
- Contact, which wants a different constraint treatment than the bilateral joints here.
- An optional Lie-group update of the floating frame, beside the Euler-parameter coordinates.

## License

MIT. See [LICENSE](LICENSE).
