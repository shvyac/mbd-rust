//! Single-cylinder slider-crank engine.
//!
//! Geometry is a square 499 cm³ class single: 86 mm bore, 86 mm stroke, 145 mm
//! connecting rod. The crankshaft carries a flywheel and is balanced so its center
//! of mass lies on the main-bearing axis. The piston center of mass is placed at
//! the wrist pin.
//!
//! The mechanism is planar, but it is modeled with spatial joints. A revolute at
//! the wrist as well as at the crank pin over-constrains that plane. The default
//! model therefore uses a spherical wrist, which removes the two bending
//! redundancies. One geometric dependency remains (the out-of-plane closure is
//! already implied by the parallel revolutes and the cylinder guide). An
//! all-revolute wrist is also available; the regularized multiplier solve accepts
//! either model.

use nalgebra::{DVector, Vector3};

use crate::body::{Body, RigidBody};
use crate::math::{angular_velocity_global, quat_from_slice, rotation_matrix};
use crate::solver::{solve_position, solve_velocity, SolveOptions, SolverError, State};
use crate::system::{AngleDrive, ConstantGlobalTorque, Joint, Load, Marker, System, WorldView};

const PI: f64 = std::f64::consts::PI;

/// Wrist joint used to close the slider-crank loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WristModel {
    /// Three constraints. Removes the bending redundancies of a third revolute.
    Spherical,
    /// Five constraints. The resulting model has three redundant constraints.
    Revolute,
}

/// Idealized single-cylinder parameters. Distances are metres, masses kilograms,
/// inertias kg·m², pressures pascals.
#[derive(Clone, Debug)]
pub struct EngineParams {
    pub bore: f64,
    pub stroke: f64,
    pub rod_length: f64,
    pub crank_mass: f64,
    pub rod_mass: f64,
    pub piston_mass: f64,
    /// Distance from the crank-pin center to the rod center of mass, toward the wrist.
    pub rod_com_from_crankpin: f64,
    pub crank_ixx: f64,
    pub crank_iyy: f64,
    pub crank_izz: f64,
    pub rod_ixx: f64,
    pub rod_iyy: f64,
    pub rod_izz: f64,
    pub piston_ixx: f64,
    pub piston_iyy: f64,
    pub piston_izz: f64,
    pub compression_ratio: f64,
    pub polytropic_index: f64,
    /// Absolute pressure used as the polytropic reference at BDC.
    pub p_bdc: f64,
    /// Crankcase pressure subtracted to form the gauge force on the crown.
    pub p_crankcase: f64,
    /// Extra Gaussian pressure peak, pascals, added once per revolution.
    pub combustion_peak: f64,
    pub combustion_center_deg: f64,
    pub combustion_sigma_deg: f64,
    /// Positive gravitational acceleration. Gravity acts in `-Y`.
    pub gravity: f64,
}

impl Default for EngineParams {
    fn default() -> Self {
        // 86 mm × 86 mm square single, displacement ≈ 499 cm³.
        // Crankshaft + flywheel: 5.2 kg disk of radius 0.125 m gives
        // 0.5 * 5.2 * 0.125² ≈ 0.0406 kg·m², plus crank webs, totalling I_zz = 0.045.
        // The rod inertia is a little above the uniform-rod value m ℓ²/12 = 7.9e-4,
        // which reflects mass concentrated at the big end.
        Self {
            bore: 0.086,
            stroke: 0.086,
            rod_length: 0.145,
            crank_mass: 6.0,
            rod_mass: 0.45,
            piston_mass: 0.35,
            rod_com_from_crankpin: 0.058,
            crank_ixx: 0.020,
            crank_iyy: 0.020,
            crank_izz: 0.045,
            rod_ixx: 9.0e-4,
            rod_iyy: 1.2e-4,
            rod_izz: 9.0e-4,
            piston_ixx: 2.5e-4,
            piston_iyy: 3.2e-4,
            piston_izz: 2.5e-4,
            compression_ratio: 10.0,
            polytropic_index: 1.30,
            p_bdc: 1.0e5,
            p_crankcase: 1.0e5,
            combustion_peak: 3.5e6,
            combustion_center_deg: 12.0,
            combustion_sigma_deg: 18.0,
            gravity: 9.81,
        }
    }
}

impl EngineParams {
    pub fn crank_radius(&self) -> f64 {
        0.5 * self.stroke
    }

    pub fn piston_area(&self) -> f64 {
        0.25 * PI * self.bore * self.bore
    }

    pub fn displacement(&self) -> f64 {
        self.piston_area() * self.stroke
    }

    pub fn clearance_volume(&self) -> f64 {
        self.displacement() / (self.compression_ratio - 1.0)
    }

    pub fn bdc_volume(&self) -> f64 {
        self.clearance_volume() + self.displacement()
    }

    pub fn rod_ratio(&self) -> f64 {
        self.crank_radius() / self.rod_length
    }
}

#[derive(Clone, Debug)]
pub struct EngineHandles {
    pub crank: usize,
    pub rod: usize,
    pub piston: usize,
}

pub struct BuiltEngine {
    pub system: System,
    pub state: State,
    pub handles: EngineHandles,
    pub params: EngineParams,
    /// Brake torque about `+Z` applied to the crank in the dynamic model. Zero when driven.
    pub brake_torque: f64,
    pub wrist: WristModel,
    pub driven: bool,
    /// Body-frame point where the connecting rod meets the piston.
    pub wrist_local: Vector3<f64>,
    /// Body-frame point where the gas force is applied.
    pub crown_local: Vector3<f64>,
}

/// Constant-speed crank, no gas force. Used for the kinematic validation.
pub fn build_kinematic(
    params: &EngineParams,
    omega: f64,
    wrist: WristModel,
) -> Result<BuiltEngine, SolverError> {
    assemble(params, omega, wrist, true, false, 0.0, None)
}

struct PistonPart {
    body: Box<dyn Body>,
    wrist: Vector3<f64>,
    crown: Vector3<f64>,
}

/// Free crank at `omega0`, with the gas-pressure load and a brake torque.
///
/// `brake_torque = None` installs the negative of the cycle-mean indicated torque
/// so the mean crank acceleration stays near zero.
pub fn build_dynamic(
    params: &EngineParams,
    omega0: f64,
    wrist: WristModel,
    brake_torque: Option<f64>,
) -> Result<BuiltEngine, SolverError> {
    let brake = brake_torque.unwrap_or_else(|| -mean_indicated_torque(params));
    assemble(params, omega0, wrist, false, true, brake, None)
}

/// Dynamic engine whose piston is a caller-supplied body (a modal piston, or a
/// rigid body with the same joint offsets). `wrist_local` is the pin and
/// `crown_local` is where the gas force is applied. Both are body-frame points;
/// a modal body treats a stored node at that point as an interface.
pub fn build_dynamic_piston(
    params: &EngineParams,
    omega0: f64,
    wrist: WristModel,
    brake_torque: Option<f64>,
    piston: Box<dyn Body>,
    wrist_local: Vector3<f64>,
    crown_local: Vector3<f64>,
) -> Result<BuiltEngine, SolverError> {
    let brake = brake_torque.unwrap_or_else(|| -mean_indicated_torque(params));
    assemble(
        params,
        omega0,
        wrist,
        false,
        true,
        brake,
        Some(PistonPart {
            body: piston,
            wrist: wrist_local,
            crown: crown_local,
        }),
    )
}

fn assemble(
    params: &EngineParams,
    omega: f64,
    wrist: WristModel,
    driven: bool,
    gas: bool,
    brake_torque: f64,
    piston_part: Option<PistonPart>,
) -> Result<BuiltEngine, SolverError> {
    let mut system = System::new();
    system.gravity = Vector3::new(0.0, -params.gravity, 0.0);

    let crank = system.add_body(RigidBody::from_principal(
        "crankshaft",
        params.crank_mass,
        params.crank_ixx,
        params.crank_iyy,
        params.crank_izz,
    ));
    let rod = system.add_body(RigidBody::from_principal(
        "connecting_rod",
        params.rod_mass,
        params.rod_ixx,
        params.rod_iyy,
        params.rod_izz,
    ));
    let piston_part = piston_part.unwrap_or_else(|| PistonPart {
        body: Box::new(RigidBody::from_principal(
            "piston",
            params.piston_mass,
            params.piston_ixx,
            params.piston_iyy,
            params.piston_izz,
        )),
        wrist: Vector3::zeros(),
        crown: Vector3::zeros(),
    });
    let wrist_local = piston_part.wrist;
    let crown_local = piston_part.crown;
    let piston = system.add_boxed(piston_part.body);

    let radius = params.crank_radius();
    let s_big = params.rod_com_from_crankpin;
    let s_small = params.rod_length - s_big;
    let z = Vector3::z();
    let y = Vector3::y();

    system.add_joint(Joint::revolute(
        "main_bearing",
        Marker::on_body(crank, Vector3::zeros(), z),
        Marker::on_ground(Vector3::zeros(), z),
    ));
    system.add_joint(Joint::revolute(
        "crank_pin",
        Marker::on_body(rod, Vector3::new(0.0, -s_big, 0.0), z),
        Marker::on_body(crank, Vector3::new(0.0, radius, 0.0), z),
    ));
    let wrist_on_rod = Vector3::new(0.0, s_small, 0.0);
    match wrist {
        WristModel::Spherical => {
            system.add_joint(Joint::spherical(
                "wrist_pin",
                Marker::at_body(piston, wrist_local),
                Marker::at_body(rod, wrist_on_rod),
            ));
        }
        WristModel::Revolute => {
            system.add_joint(Joint::revolute(
                "wrist_pin",
                Marker::on_body(piston, wrist_local, z),
                Marker::on_body(rod, wrist_on_rod, z),
            ));
        }
    }
    system.add_joint(Joint::prismatic(
        "cylinder",
        Marker::on_body(piston, Vector3::zeros(), y),
        Marker::on_ground(Vector3::zeros(), y),
    ));

    let mut state = system.neutral_state();
    // Top dead center, every frame aligned with the inertial frame.
    let rod_offset = system.offset(rod);
    state.q[rod_offset + 1] = radius + s_big;
    let piston_offset = system.offset(piston);
    state.q[piston_offset] = -wrist_local.x;
    state.q[piston_offset + 1] = radius + params.rod_length - wrist_local.y;
    state.q[piston_offset + 2] = -wrist_local.z;

    system.add_drive(AngleDrive {
        name: "crank_angle".into(),
        body: crank,
        arm_local: Vector3::y(),
        theta0: 0.0,
        omega,
        alpha: 0.0,
    });
    let options = SolveOptions::default();
    solve_position(&system, &mut state.q, 0.0, &options)?;
    solve_velocity(&system, &state.q, &mut state.v, 0.0, &options)?;

    if !driven {
        system.clear_drives();
    }
    if gas {
        system.add_load(CylinderGas {
            piston,
            crank,
            params: params.clone(),
            crown: crown_local,
        });
    }
    if brake_torque != 0.0 {
        system.add_load(ConstantGlobalTorque {
            name: "brake".into(),
            body: crank,
            torque: Vector3::new(0.0, 0.0, brake_torque),
        });
    }

    Ok(BuiltEngine {
        system,
        state,
        handles: EngineHandles { crank, rod, piston },
        params: params.clone(),
        brake_torque: if driven { 0.0 } else { brake_torque },
        wrist,
        driven,
        wrist_local,
        crown_local,
    })
}

/// Gas pressure on the piston crown. The force is `(P - P_crankcase) * area`
/// directed from the head toward the crank (`-Y`).
struct CylinderGas {
    piston: usize,
    crank: usize,
    params: EngineParams,
    crown: Vector3<f64>,
}

impl Load for CylinderGas {
    fn name(&self) -> &str {
        "cylinder_gas"
    }

    fn apply(
        &self,
        world: &WorldView,
        q: &DVector<f64>,
        _v: &DVector<f64>,
        _t: f64,
        gen: &mut DVector<f64>,
    ) {
        let theta = crank_angle(world.body_coords(q, self.crank));
        let pressure = cylinder_pressure(&self.params, theta);
        let magnitude = (pressure - self.params.p_crankcase) * self.params.piston_area();
        world.apply_force_at_point(
            q,
            self.piston,
            &self.crown,
            &Vector3::new(0.0, -magnitude, 0.0),
            gen,
        );
    }
}

/// Crank angle from TDC, radians. Zero when the throw points along `+Y`,
/// positive for right-handed rotation about `+Z` (the throw moves from `+Y` toward `-X`).
pub fn crank_angle(q_body: &[f64]) -> f64 {
    let p = quat_from_slice(&q_body[3..7]);
    let arm = rotation_matrix(&p) * Vector3::y();
    (-arm.x).atan2(arm.y)
}

pub fn crank_omega(q_body: &[f64], v_body: &[f64]) -> f64 {
    angular_velocity_global(q_body, v_body).z
}

pub fn rpm_to_omega(rpm: f64) -> f64 {
    rpm * PI / 30.0
}

pub fn rpm_from_omega(omega: f64) -> f64 {
    omega * 30.0 / PI
}

/// Wrist-pin position, velocity, and acceleration along the cylinder axis.
/// `theta = 0` at TDC, `omega = dθ/dt`, `alpha = dω/dt`.
pub fn piston_analytical(
    r: f64,
    length: f64,
    theta: f64,
    omega: f64,
    alpha: f64,
) -> (f64, f64, f64) {
    let s = theta.sin();
    let c = theta.cos();
    let lambda = r / length;
    let cphi = (1.0 - lambda * lambda * s * s).sqrt();
    let position = r * c + length * cphi;
    let d_pos = -r * s * (1.0 + lambda * c / cphi);
    let cos2 = c * c - s * s;
    let cphi3 = cphi * cphi * cphi;
    let d2_pos =
        -r * c - (r * r / length) * (cos2 / cphi + lambda * lambda * s * s * c * c / cphi3);
    let velocity = omega * d_pos;
    let acceleration = omega * omega * d2_pos + alpha * d_pos;
    (position, velocity, acceleration)
}

pub fn cylinder_volume(params: &EngineParams, theta: f64) -> f64 {
    let y = piston_analytical(params.crank_radius(), params.rod_length, theta, 0.0, 0.0).0;
    let y_tdc = params.crank_radius() + params.rod_length;
    params.clearance_volume() + (y_tdc - y) * params.piston_area()
}

/// Absolute cylinder pressure. Polytropic motored shape referenced to BDC, plus
/// one Gaussian combustion peak per revolution centered a few degrees after TDC.
/// This is a dimensionally realistic load, not a calibrated combustion model.
pub fn cylinder_pressure(params: &EngineParams, theta: f64) -> f64 {
    let volume = cylinder_volume(params, theta).max(0.5 * params.clearance_volume());
    let motored = params.p_bdc * (params.bdc_volume() / volume).powf(params.polytropic_index);
    let mut wrapped = theta.rem_euclid(2.0 * PI);
    if wrapped > PI {
        wrapped -= 2.0 * PI;
    }
    let center = params.combustion_center_deg.to_radians();
    let sigma = params.combustion_sigma_deg.to_radians().max(1e-4);
    let x = (wrapped - center) / sigma;
    let combustion = params.combustion_peak * (-0.5 * x * x).exp();
    motored + combustion
}

/// Cycle-mean indicated torque about `+Z`, from the gas work over one revolution.
pub fn mean_indicated_torque(params: &EngineParams) -> f64 {
    let samples = 1440;
    let dtheta = 2.0 * PI / samples as f64;
    let mut work = 0.0;
    for i in 0..samples {
        let theta = (i as f64 + 0.5) * dtheta;
        let y0 = piston_analytical(
            params.crank_radius(),
            params.rod_length,
            theta - 0.5 * dtheta,
            0.0,
            0.0,
        )
        .0;
        let y1 = piston_analytical(
            params.crank_radius(),
            params.rod_length,
            theta + 0.5 * dtheta,
            0.0,
            0.0,
        )
        .0;
        let pressure = cylinder_pressure(params, theta);
        let force_y = -(pressure - params.p_crankcase) * params.piston_area();
        work += force_y * (y1 - y0);
    }
    work / (2.0 * PI)
}

/// Independent planar Newton-Euler inverse dynamics for the same geometry.
#[derive(Clone, Debug)]
pub struct PlanarReactions {
    pub piston_y: f64,
    pub piston_v: f64,
    pub piston_a: f64,
    pub force_main_on_crank: Vector3<f64>,
    pub force_crankpin_on_rod: Vector3<f64>,
    pub force_wrist_on_piston: Vector3<f64>,
    pub force_cylinder_on_piston: Vector3<f64>,
    /// External torque about `+Z` that must be applied to the crank.
    pub drive_torque: f64,
}

pub fn planar_reactions(
    params: &EngineParams,
    theta: f64,
    omega: f64,
    alpha: f64,
    gas: bool,
) -> PlanarReactions {
    let r = params.crank_radius();
    let length = params.rod_length;
    let (piston_y, piston_v, piston_a) = piston_analytical(r, length, theta, omega, alpha);
    let lambda = r / length;
    let (phi, _phi_d, phi_dd) =
        time_derivatives(theta, omega, alpha, |th| (lambda * th.sin()).asin());
    let s_big = params.rod_com_from_crankpin;
    let (_com_x, _com_vx, com_ax) =
        time_derivatives(theta, omega, alpha, |th| rod_com(r, s_big, lambda, th).0);
    let (_com_y, _com_vy, com_ay) =
        time_derivatives(theta, omega, alpha, |th| rod_com(r, s_big, lambda, th).1);

    let g_y = -params.gravity;
    let force_gas_y = if gas {
        -(cylinder_pressure(params, theta) - params.p_crankcase) * params.piston_area()
    } else {
        0.0
    };
    let force_wy = params.piston_mass * piston_a - force_gas_y - params.piston_mass * g_y;
    let force_cy = params.rod_mass * com_ay - params.rod_mass * g_y + force_wy;
    // φ is the geometric tilt of the rod from +Y toward +X. A positive body
    // rotation about +Z swings +Y toward -X, so the rod angle is ψ = -φ and
    // I_zz ψ̈ = -I_zz φ̈ equals the moment about +Z.
    let s_small = length - s_big;
    let denom = length * phi.cos();
    let force_wx = (-params.rod_izz * phi_dd + s_big * phi.sin() * force_cy
        - s_big * phi.cos() * params.rod_mass * com_ax
        + s_small * phi.sin() * force_wy)
        / denom;
    let force_cx = params.rod_mass * com_ax + force_wx;
    let side = -force_wx;
    let main_x = force_cx;
    let main_y = force_cy - params.crank_mass * g_y;
    let pin_x = -r * theta.sin();
    let pin_y = r * theta.cos();
    let drive_torque = params.crank_izz * alpha - pin_y * force_cx + pin_x * force_cy;

    PlanarReactions {
        piston_y,
        piston_v,
        piston_a,
        force_main_on_crank: Vector3::new(main_x, main_y, 0.0),
        force_crankpin_on_rod: Vector3::new(force_cx, force_cy, 0.0),
        force_wrist_on_piston: Vector3::new(force_wx, force_wy, 0.0),
        force_cylinder_on_piston: Vector3::new(side, 0.0, 0.0),
        drive_torque,
    }
}

fn rod_com(r: f64, s_big: f64, lambda: f64, theta: f64) -> (f64, f64) {
    let phi = (lambda * theta.sin()).asin();
    let pin_x = -r * theta.sin();
    let pin_y = r * theta.cos();
    (pin_x + s_big * phi.sin(), pin_y + s_big * phi.cos())
}

fn time_derivatives(
    theta: f64,
    omega: f64,
    alpha: f64,
    mut f: impl FnMut(f64) -> f64,
) -> (f64, f64, f64) {
    // Richardson extrapolation on central differences. A single tiny step is
    // limited by roundoff once the result is multiplied by ω² at engine speed.
    let value = f(theta);
    let h = 1.0e-3;
    let sample = |step: f64, f: &mut dyn FnMut(f64) -> f64| (f(theta + step), f(theta - step));
    let (p_half, m_half) = sample(0.5 * h, &mut f);
    let (p_full, m_full) = sample(h, &mut f);
    let d_half = (p_half - m_half) / h;
    let d_full = (p_full - m_full) / (2.0 * h);
    let d2_half = (p_half - 2.0 * value + m_half) / ((0.5 * h) * (0.5 * h));
    let d2_full = (p_full - 2.0 * value + m_full) / (h * h);
    let d_theta = (4.0 * d_half - d_full) / 3.0;
    let d2_theta = (4.0 * d2_half - d2_full) / 3.0;
    (
        value,
        d_theta * omega,
        d2_theta * omega * omega + d_theta * alpha,
    )
}
