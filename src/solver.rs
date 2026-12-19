//! Index-3 constrained solver.
//!
//! The discrete equations are the generalized-α method of Chung and Hulbert applied
//! to the index-3 differential-algebraic system
//!
//! ```text
//! M(q) a + Φ_q(q)^T λ = Q(q, v, t)
//! Φ(q, t) = 0
//! ```
//!
//! with the Newmark relations between `a`, `v`, and `q`. Multipliers of redundant
//! constraints are regularized by a Tikhonov term `-ε I` on the constraint block
//! (a least-squares / minimum-norm multiplier). Reported reactions are recomputed
//! from the Moore-Penrose pseudoinverse so the regularization does not pollute them.
//! The Newton matrix adds the geometric stiffness `∂(Φ_qᵀ λ)/∂q` and the tangent of
//! `Q`, including the quadratic-velocity (gyroscopic) Jacobian.
//!
//! Kinematic analysis (prescribed motion, zero remaining degrees of freedom) solves
//! the constraint manifold directly: a damped least-squares Newton iteration for
//! position, then the same normal equations for velocity and acceleration.

use nalgebra::{DMatrix, DVector, Vector3};

use crate::math::{quat_normalize, Quat};
use crate::system::{ConstraintKind, System};

/// Integrator / assembly failure.
#[derive(Clone, Debug)]
pub struct SolverError {
    pub message: String,
}

impl SolverError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl std::fmt::Display for SolverError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for SolverError {}

/// Generalized coordinates, speeds, accelerations, and multipliers.
#[derive(Clone, Debug)]
pub struct State {
    pub t: f64,
    pub q: DVector<f64>,
    pub v: DVector<f64>,
    pub a: DVector<f64>,
    pub lambda: DVector<f64>,
}

/// Options for the kinematic (prescribed-motion) Newton solves.
#[derive(Clone, Debug)]
pub struct SolveOptions {
    pub tol: f64,
    pub max_iters: usize,
    /// Relative Tikhonov weight on `J^T J`.
    pub reg: f64,
    /// Maximum infinity-norm of a position correction before it is scaled down.
    pub max_step: f64,
}

impl Default for SolveOptions {
    fn default() -> Self {
        Self {
            tol: 1e-12,
            max_iters: 40,
            reg: 1e-12,
            max_step: 0.5,
        }
    }
}

/// Generalized-α integrator for the index-3 system.
#[derive(Clone, Debug)]
pub struct GeneralizedAlpha {
    /// High-frequency spectral radius in `[0, 1]`. `1` is the energy-conserving trapezoidal rule.
    pub rho_inf: f64,
    /// Tikhonov weight on the multiplier block of the KKT matrix.
    pub epsilon: f64,
    pub tol_phi: f64,
    /// Relative residual tolerance on the dynamic equation.
    pub tol_res: f64,
    pub max_newton: usize,
    /// Include geometric stiffness and the tangent of `Q` (gyroscopic and applied loads)
    /// in the Newton matrix. The accepted step is unchanged when both matrices converge;
    /// this is the iteration matrix, not an extra force.
    pub configuration_tangent: bool,
}

impl Default for GeneralizedAlpha {
    fn default() -> Self {
        Self {
            rho_inf: 0.8,
            epsilon: 1e-8,
            tol_phi: 1e-9,
            tol_res: 1e-8,
            max_newton: 25,
            configuration_tangent: true,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct AlphaCoefficients {
    pub alpha_m: f64,
    pub alpha_f: f64,
    pub gamma: f64,
    pub beta: f64,
}

impl GeneralizedAlpha {
    pub fn coefficients(&self) -> AlphaCoefficients {
        let rho = self.rho_inf.clamp(0.0, 1.0);
        let alpha_m = (2.0 * rho - 1.0) / (rho + 1.0);
        let alpha_f = rho / (rho + 1.0);
        let gamma = 0.5 - alpha_m + alpha_f;
        let beta = 0.25 * (1.0 - alpha_m + alpha_f).powi(2);
        AlphaCoefficients {
            alpha_m,
            alpha_f,
            gamma,
            beta,
        }
    }

    /// Consistent initial acceleration and multipliers for the current `(q, v)`.
    pub fn initialize(&self, sys: &System, state: &mut State) -> Result<(), SolverError> {
        let m = sys.num_constraints();
        if state.lambda.len() != m {
            state.lambda = DVector::zeros(m);
        }
        project_velocity(sys, &state.q, &mut state.v, state.t, self.epsilon)?;
        orthonormalize_quaternions(sys, &mut state.q, &mut state.v, true);
        let snap = dynamics_snapshot(sys, &state.q, &state.v, state.t, self.epsilon)?;
        state.a = snap.acceleration;
        state.lambda = snap.lambda;
        Ok(())
    }

    pub fn step(&self, sys: &System, state: &mut State, h: f64) -> Result<StepInfo, SolverError> {
        if h <= 0.0 {
            return Err(SolverError::new("time step must be positive"));
        }
        let coeff = self.coefficients();
        let n = sys.nq();
        let m = sys.num_constraints();
        if state.a.len() != n {
            state.a = DVector::zeros(n);
        }
        if state.lambda.len() != m {
            state.lambda = DVector::zeros(m);
        }

        let q_n = state.q.clone();
        let v_n = state.v.clone();
        let a_n = state.a.clone();
        let lambda_n = state.lambda.clone();
        let t_n = state.t;

        let inertia_n = &sys.mass_matrix(&q_n) * &a_n;
        let force_n = sys.generalized_force(&q_n, &v_n, t_n);
        let constraints_n = sys.constraints(&q_n, t_n);
        let constraint_force_n = &constraints_n.jac.transpose() * &lambda_n;

        let q_pred = &q_n + &v_n * h + &a_n * (h * h * (0.5 - coeff.beta));
        let v_pred = &v_n + &a_n * (h * (1.0 - coeff.gamma));

        let mut a = a_n.clone();
        let mut lambda = lambda_n.clone();
        let mut last_phi = f64::MAX;
        let mut last_res = f64::MAX;
        let mut iters = 0;

        while iters < self.max_newton {
            iters += 1;
            let q = &q_pred + &a * (coeff.beta * h * h);
            let v = &v_pred + &a * (coeff.gamma * h);
            let t = t_n + h;

            let mass = sys.mass_matrix(&q);
            let force = sys.generalized_force(&q, &v, t);
            let constraints = sys.constraints(&q, t);
            let r_q = &mass * &a * (1.0 - coeff.alpha_m) + &inertia_n * coeff.alpha_m
                - &force * (1.0 - coeff.alpha_f)
                - &force_n * coeff.alpha_f
                + &constraints.jac.transpose() * &lambda * (1.0 - coeff.alpha_f)
                + &constraint_force_n * coeff.alpha_f;
            let r_lambda = &constraints.phi / (coeff.beta * h * h);

            let scale = 1.0 + force.amax() + inertia_n.amax();
            last_phi = constraints.phi.amax();
            last_res = r_q.amax();
            if last_phi < self.tol_phi && last_res < self.tol_res * scale {
                state.q = q;
                state.v = v;
                state.a = a.clone();
                state.lambda = lambda.clone();
                state.t = t;
                project_velocity(sys, &state.q, &mut state.v, state.t, self.epsilon * 1e-2)?;
                orthonormalize_quaternions(sys, &mut state.q, &mut state.v, true);
                return Ok(StepInfo {
                    newton_iters: iters,
                    phi_inf: last_phi,
                    res_inf: last_res,
                    converged: true,
                });
            }

            let mut kkt = DMatrix::zeros(n + m, n + m);
            let mass_scaled = &mass * (1.0 - coeff.alpha_m);
            kkt.view_mut((0, 0), (n, n)).copy_from(&mass_scaled);
            let jt = constraints.jac.transpose() * (1.0 - coeff.alpha_f);
            if m > 0 {
                kkt.view_mut((0, n), (n, m)).copy_from(&jt);
                kkt.view_mut((n, 0), (m, n)).copy_from(&constraints.jac);
                for i in 0..m {
                    kkt[(n + i, n + i)] = -self.epsilon;
                }
            }
            if self.configuration_tangent {
                let beta_h2 = coeff.beta * h * h;
                let gamma_h = coeff.gamma * h;
                add_configuration_tangent(
                    sys,
                    &q,
                    &v,
                    &a,
                    &lambda,
                    t,
                    TangentScale {
                        mass_q: (1.0 - coeff.alpha_m) * beta_h2,
                        force_q: -(1.0 - coeff.alpha_f) * beta_h2,
                        force_v: -(1.0 - coeff.alpha_f) * gamma_h,
                        constraint_q: (1.0 - coeff.alpha_f) * beta_h2,
                    },
                    &mut kkt,
                );
            }
            let mut rhs = DVector::zeros(n + m);
            rhs.rows_mut(0, n).copy_from(&(-&r_q));
            if m > 0 {
                rhs.rows_mut(n, m).copy_from(&(-&r_lambda));
            }
            let delta = kkt.lu().solve(&rhs).ok_or_else(|| {
                SolverError::new(format!(
                    "singular generalized-α Jacobian at t = {t_n}, iteration {iters}"
                ))
            })?;
            let da = delta.rows(0, n).into_owned();
            a += &da;
            if m > 0 {
                lambda += delta.rows(n, m);
            }
        }

        Err(SolverError::new(format!(
            "Newton did not converge in {} iterations at t = {t_n} (h = {h}): |Φ|_∞ = {last_phi:.3e}, |r|_∞ = {last_res:.3e}",
            self.max_newton
        )))
    }
}

/// How each configuration derivative is scaled into `∂r/∂a` before it is added
/// to the Newton matrix. `q = q_pred + β h² a` and `v = v_pred + γ h a`.
#[derive(Clone, Copy, Debug)]
pub struct TangentScale {
    /// Multiplies `∂(M a)/∂q`.
    pub mass_q: f64,
    /// Multiplies `∂Q/∂q`. The residual carries `-Q`, so this scale is negative.
    pub force_q: f64,
    /// Multiplies `∂Q/∂v`. Quadratic-velocity (gyroscopic) and damping terms live here.
    pub force_v: f64,
    /// Multiplies `∂(Φ_qᵀ λ)/∂q`, the geometric stiffness.
    pub constraint_q: f64,
}

/// Add `∂(M a)/∂q`, `∂Q/∂q`, `∂Q/∂v`, and `∂(Φ_qᵀ λ)/∂q` to the leading block of `kkt`.
///
/// The derivatives are central differences of the same residuals Newton drives to zero.
/// Constraint residuals and the rigid-body mass matrix are polynomial of low degree, so
/// a step of `1e-7` is exact well past the truncation error that would affect the solve.
#[allow(clippy::too_many_arguments)]
pub fn add_configuration_tangent(
    sys: &System,
    q: &DVector<f64>,
    v: &DVector<f64>,
    a: &DVector<f64>,
    lambda: &DVector<f64>,
    t: f64,
    scale: TangentScale,
    kkt: &mut DMatrix<f64>,
) {
    let n = q.len();
    let eps = 1.0e-7;

    for column in 0..n {
        let mut q_plus = q.clone();
        let mut q_minus = q.clone();
        q_plus[column] += eps;
        q_minus[column] -= eps;
        if scale.mass_q != 0.0 {
            let deriv =
                (sys.mass_matrix(&q_plus) * a - sys.mass_matrix(&q_minus) * a) / (2.0 * eps);
            for row in 0..n {
                kkt[(row, column)] += scale.mass_q * deriv[row];
            }
        }
        if scale.force_q != 0.0 {
            let deriv = (sys.generalized_force(&q_plus, v, t)
                - sys.generalized_force(&q_minus, v, t))
                / (2.0 * eps);
            for row in 0..n {
                kkt[(row, column)] += scale.force_q * deriv[row];
            }
        }
        if scale.constraint_q != 0.0 && !lambda.is_empty() {
            let plus = sys.constraints(&q_plus, t).jac.transpose() * lambda;
            let minus = sys.constraints(&q_minus, t).jac.transpose() * lambda;
            let deriv = (plus - minus) / (2.0 * eps);
            for row in 0..n {
                kkt[(row, column)] += scale.constraint_q * deriv[row];
            }
        }
        if scale.force_v != 0.0 {
            let mut v_plus = v.clone();
            let mut v_minus = v.clone();
            v_plus[column] += eps;
            v_minus[column] -= eps;
            let deriv = (sys.generalized_force(q, &v_plus, t)
                - sys.generalized_force(q, &v_minus, t))
                / (2.0 * eps);
            for row in 0..n {
                kkt[(row, column)] += scale.force_v * deriv[row];
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct StepInfo {
    pub newton_iters: usize,
    pub phi_inf: f64,
    pub res_inf: f64,
    pub converged: bool,
}

/// Accelerations and minimum-norm multipliers consistent with `(q, v)` at the
/// acceleration level, including the Tikhonov term `ε`.
pub struct DynamicsSnapshot {
    pub acceleration: DVector<f64>,
    pub lambda: DVector<f64>,
    pub phi_inf: f64,
    pub velocity_phi_inf: f64,
    pub equation_inf: f64,
}

pub fn dynamics_snapshot(
    sys: &System,
    q: &DVector<f64>,
    v: &DVector<f64>,
    t: f64,
    epsilon: f64,
) -> Result<DynamicsSnapshot, SolverError> {
    let mass = sys.mass_matrix(q);
    let force = sys.generalized_force(q, v, t);
    let constraints = sys.constraints(q, t);
    let gamma = acceleration_rhs(sys, q, v, t);
    let (acceleration, lambda) = solve_kkt(&mass, &constraints.jac, &force, &gamma, epsilon)?;
    let residual = &mass * &acceleration + &constraints.jac.transpose() * &lambda - &force;
    let velocity_phi = &constraints.jac * v + &constraints.phi_t;
    Ok(DynamicsSnapshot {
        acceleration,
        lambda,
        phi_inf: constraints.phi.amax(),
        velocity_phi_inf: velocity_phi.amax(),
        equation_inf: residual.amax(),
    })
}

pub fn solve_position(
    sys: &System,
    q: &mut DVector<f64>,
    t: f64,
    options: &SolveOptions,
) -> Result<(), SolverError> {
    let n = q.len();
    let mut dummy_v = DVector::zeros(n);
    orthonormalize_quaternions(sys, q, &mut dummy_v, false);
    let mut last = f64::MAX;
    for _ in 0..options.max_iters {
        let constraints = sys.constraints(q, t);
        last = constraints.phi.amax();
        if last < options.tol {
            return Ok(());
        }
        let mut dq = least_squares_step(&constraints.jac, &(-&constraints.phi), options.reg)?;
        let step = dq.amax();
        if step > options.max_step {
            dq *= options.max_step / step;
        }
        let base = constraints.phi.norm();
        let mut alpha = 1.0;
        loop {
            let mut trial = q.clone();
            trial += &dq * alpha;
            orthonormalize_quaternions(sys, &mut trial, &mut dummy_v, false);
            let trial_phi = sys.constraints(&trial, t).phi;
            if trial_phi.norm() <= base * (1.0 - 1e-4 * alpha) || alpha <= 1.0 / 64.0 {
                *q = trial;
                break;
            }
            alpha *= 0.5;
        }
    }
    Err(SolverError::new(format!(
        "position Newton stopped at |Φ|_∞ = {last:.3e} (tolerance {})",
        options.tol
    )))
}

pub fn solve_velocity(
    sys: &System,
    q: &DVector<f64>,
    v: &mut DVector<f64>,
    t: f64,
    options: &SolveOptions,
) -> Result<(), SolverError> {
    let constraints = sys.constraints(q, t);
    *v = least_squares_step(&constraints.jac, &(-&constraints.phi_t), options.reg)?;
    Ok(())
}

pub fn solve_acceleration(
    sys: &System,
    q: &DVector<f64>,
    v: &DVector<f64>,
    a: &mut DVector<f64>,
    t: f64,
    options: &SolveOptions,
) -> Result<(), SolverError> {
    let constraints = sys.constraints(q, t);
    let gamma = acceleration_rhs(sys, q, v, t);
    *a = least_squares_step(&constraints.jac, &gamma, options.reg)?;
    Ok(())
}

/// Minimum-norm multipliers for `J^T λ = Q - M a`.
pub fn recover_multipliers(
    sys: &System,
    q: &DVector<f64>,
    v: &DVector<f64>,
    a: &DVector<f64>,
    t: f64,
) -> Result<DVector<f64>, SolverError> {
    let mass = sys.mass_matrix(q);
    let force = sys.generalized_force(q, v, t);
    let constraints = sys.constraints(q, t);
    let rhs = &force - &mass * a;
    let svd = constraints.jac.transpose().svd(true, true);
    svd.solve(&rhs, 1e-10)
        .map_err(|err| SolverError::new(format!("multiplier recovery failed: {err}")))
}

pub fn velocity_constraint(
    sys: &System,
    q: &DVector<f64>,
    v: &DVector<f64>,
    t: f64,
) -> DVector<f64> {
    let constraints = sys.constraints(q, t);
    &constraints.jac * v + constraints.phi_t
}

/// Right-hand side `γ` of `Φ_q a = γ`, from a central difference of `dΦ/dt`.
pub fn acceleration_rhs(sys: &System, q: &DVector<f64>, v: &DVector<f64>, t: f64) -> DVector<f64> {
    let eps = 1e-6;
    let q_plus = q + v * eps;
    let q_minus = q - v * eps;
    let r_plus = velocity_constraint(sys, &q_plus, v, t + eps);
    let r_minus = velocity_constraint(sys, &q_minus, v, t - eps);
    (&r_minus - &r_plus) / (2.0 * eps)
}

pub fn project_velocity(
    sys: &System,
    q: &DVector<f64>,
    v: &mut DVector<f64>,
    t: f64,
    epsilon: f64,
) -> Result<(), SolverError> {
    let constraints = sys.constraints(q, t);
    let m = constraints.jac.nrows();
    if m == 0 {
        return Ok(());
    }
    let residual = &constraints.jac * &*v + &constraints.phi_t;
    let mut gram = &constraints.jac * constraints.jac.transpose();
    for i in 0..m {
        gram[(i, i)] += epsilon;
    }
    let mu = gram
        .lu()
        .solve(&residual)
        .ok_or_else(|| SolverError::new("singular velocity projection"))?;
    *v -= &constraints.jac.transpose() * mu;
    Ok(())
}

pub fn orthonormalize_quaternions(
    sys: &System,
    q: &mut DVector<f64>,
    v: &mut DVector<f64>,
    project_rates: bool,
) {
    for (i, body) in sys.bodies.iter().enumerate() {
        if !body.has_unit_quaternion() || body.nq() < 7 {
            continue;
        }
        let base = sys.offset(i) + 3;
        let mut p = Quat::new(q[base], q[base + 1], q[base + 2], q[base + 3]);
        p = quat_normalize(&p);
        for k in 0..4 {
            q[base + k] = p[k];
        }
        if project_rates {
            let mut pdot = Quat::new(v[base], v[base + 1], v[base + 2], v[base + 3]);
            pdot -= p * p.dot(&pdot);
            for k in 0..4 {
                v[base + k] = pdot[k];
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct ModelSize {
    pub n_coords: usize,
    pub n_constraints: usize,
    pub rank: usize,
    pub dof: usize,
    pub singular_min: f64,
    pub singular_max: f64,
}

pub fn model_size(sys: &System, q: &DVector<f64>, t: f64) -> ModelSize {
    let constraints = sys.constraints(q, t);
    let svd = constraints.jac.svd(false, false);
    let singular = &svd.singular_values;
    let (singular_max, singular_min) = if singular.is_empty() {
        (0.0, 0.0)
    } else {
        (singular[0], singular[singular.len() - 1])
    };
    let cutoff = 1e-8 * singular_max.max(1.0);
    let rank = singular.iter().filter(|value| **value > cutoff).count();
    let n_coords = sys.nq();
    ModelSize {
        n_coords,
        n_constraints: constraints.phi.len(),
        rank,
        dof: n_coords - rank,
        singular_min,
        singular_max,
    }
}

pub fn kinetic_energy(sys: &System, q: &DVector<f64>, v: &DVector<f64>) -> f64 {
    let mass = sys.mass_matrix(q);
    0.5 * v.dot(&(&mass * v))
}

pub fn mechanical_energy(sys: &System, q: &DVector<f64>, v: &DVector<f64>) -> f64 {
    kinetic_energy(sys, q, v) + sys.potential_energy(q)
}

/// Explicit RK4 with Baumgarte stabilization. This is a baseline, not the method
/// used for the engine validation.
pub fn rk4_step(sys: &System, state: &mut State, h: f64, epsilon: f64) -> Result<(), SolverError> {
    let accel = |q: &DVector<f64>, v: &DVector<f64>, t: f64| -> Result<DVector<f64>, SolverError> {
        let mass = sys.mass_matrix(q);
        let force = sys.generalized_force(q, v, t);
        let constraints = sys.constraints(q, t);
        let gamma = acceleration_rhs(sys, q, v, t);
        let phi_dot = &constraints.jac * v + &constraints.phi_t;
        let alpha = 20.0;
        let rhs = gamma - phi_dot * (2.0 * alpha) - &constraints.phi * (alpha * alpha);
        let (a, _) = solve_kkt(&mass, &constraints.jac, &force, &rhs, epsilon)?;
        Ok(a)
    };

    let q0 = state.q.clone();
    let v0 = state.v.clone();
    let t0 = state.t;

    let a1 = accel(&q0, &v0, t0)?;
    let k1_q = v0.clone();
    let k1_v = a1;

    let q2 = &q0 + &k1_q * (0.5 * h);
    let v2 = &v0 + &k1_v * (0.5 * h);
    let a2 = accel(&q2, &v2, t0 + 0.5 * h)?;
    let k2_q = v2;
    let k2_v = a2;

    let q3 = &q0 + &k2_q * (0.5 * h);
    let v3 = &v0 + &k2_v * (0.5 * h);
    let a3 = accel(&q3, &v3, t0 + 0.5 * h)?;
    let k3_q = v3;
    let k3_v = a3;

    let q4 = &q0 + &k3_q * h;
    let v4 = &v0 + &k3_v * h;
    let a4 = accel(&q4, &v4, t0 + h)?;
    let k4_q = v4;
    let k4_v = a4;

    state.q = &q0 + (&k1_q + &k2_q * 2.0 + &k3_q * 2.0 + &k4_q) * (h / 6.0);
    state.v = &v0 + (&k1_v + &k2_v * 2.0 + &k3_v * 2.0 + &k4_v) * (h / 6.0);
    state.t = t0 + h;
    orthonormalize_quaternions(sys, &mut state.q, &mut state.v, true);
    Ok(())
}

/// Net force and moment exerted by one joint on each attached body.
#[derive(Clone, Debug)]
pub struct Wrench {
    pub force: Vector3<f64>,
    pub torque_about_com: Vector3<f64>,
    /// Moment about the joint marker, with the force assumed to act at that marker.
    pub torque_about_point: Vector3<f64>,
    pub point: Vector3<f64>,
}

#[derive(Clone, Debug)]
pub struct JointReaction {
    pub name: String,
    pub on_a: Option<Wrench>,
    pub on_b: Option<Wrench>,
}

pub fn joint_reactions(
    sys: &System,
    q: &DVector<f64>,
    lambda: &DVector<f64>,
    t: f64,
) -> Vec<JointReaction> {
    let constraints = sys.constraints(q, t);
    let mut reactions = Vec::new();
    for block in &constraints.blocks {
        let ConstraintKind::Joint { index } = block.kind else {
            continue;
        };
        let joint = &sys.joints[index];
        let (marker_a, marker_b) = match joint {
            crate::system::Joint::Fixed { a, b, .. }
            | crate::system::Joint::Spherical { a, b, .. }
            | crate::system::Joint::Revolute { a, b, .. }
            | crate::system::Joint::Prismatic { a, b, .. }
            | crate::system::Joint::Universal { a, b, .. } => (a, b),
        };
        let row = block.row;
        let nrows = block.nrows;
        let jac = constraints
            .jac
            .view((row, 0), (nrows, sys.nq()))
            .into_owned();
        let lam = lambda.rows(row, nrows).into_owned();
        let generalized = -jac.transpose() * lam;
        let on_a = marker_a.body.map(|body| {
            wrench_on_body(sys, q, &generalized, body, sys.marker_position(q, marker_a))
        });
        let on_b = marker_b.body.map(|body| {
            wrench_on_body(sys, q, &generalized, body, sys.marker_position(q, marker_b))
        });
        reactions.push(JointReaction {
            name: joint.name().to_string(),
            on_a,
            on_b,
        });
    }
    reactions
}

fn wrench_on_body(
    sys: &System,
    q: &DVector<f64>,
    generalized: &DVector<f64>,
    body: usize,
    point: Vector3<f64>,
) -> Wrench {
    let offset = sys.offset(body);
    let nq = sys.bodies[body].nq();
    let block: Vec<f64> = (0..nq).map(|k| generalized[offset + k]).collect();
    let coords = sys.body_coords(q, body);
    let (force, torque_about_com) = sys.bodies[body].wrench_from_generalized(coords, &block);
    let com = sys.bodies[body].com_position(coords);
    let torque_about_point = torque_about_com - (point - com).cross(&force);
    Wrench {
        force,
        torque_about_com,
        torque_about_point,
        point,
    }
}

fn least_squares_step(
    jac: &DMatrix<f64>,
    rhs: &DVector<f64>,
    reg: f64,
) -> Result<DVector<f64>, SolverError> {
    let n = jac.ncols();
    if n == 0 {
        return Ok(DVector::zeros(0));
    }
    let mut normal = jac.transpose() * jac;
    let scale = normal.diagonal().amax().max(1.0);
    for i in 0..n {
        normal[(i, i)] += reg * scale;
    }
    let projected = jac.transpose() * rhs;
    normal
        .lu()
        .solve(&projected)
        .ok_or_else(|| SolverError::new("singular least-squares constraint matrix"))
}

fn solve_kkt(
    mass: &DMatrix<f64>,
    jac: &DMatrix<f64>,
    force: &DVector<f64>,
    gamma: &DVector<f64>,
    epsilon: f64,
) -> Result<(DVector<f64>, DVector<f64>), SolverError> {
    let n = mass.nrows();
    let m = jac.nrows();
    let mut kkt = DMatrix::zeros(n + m, n + m);
    kkt.view_mut((0, 0), (n, n)).copy_from(mass);
    if m > 0 {
        let jt = jac.transpose();
        kkt.view_mut((0, n), (n, m)).copy_from(&jt);
        kkt.view_mut((n, 0), (m, n)).copy_from(jac);
        for i in 0..m {
            kkt[(n + i, n + i)] = -epsilon;
        }
    }
    let mut rhs = DVector::zeros(n + m);
    rhs.rows_mut(0, n).copy_from(force);
    if m > 0 {
        rhs.rows_mut(n, m).copy_from(gamma);
    }
    let solution = kkt
        .lu()
        .solve(&rhs)
        .ok_or_else(|| SolverError::new("singular KKT system"))?;
    let acceleration = solution.rows(0, n).into_owned();
    let lambda = if m == 0 {
        DVector::zeros(0)
    } else {
        solution.rows(n, m).into_owned()
    };
    Ok((acceleration, lambda))
}
