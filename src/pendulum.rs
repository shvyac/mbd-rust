//! Planar pendulum models used as sanity checks.
//!
//! The simple pendulum is a uniform rod of length `L`, pivoted at one end. Its
//! small-angle period is `2π sqrt(2L / 3g)`.

use nalgebra::{DVector, Vector3};

use crate::body::RigidBody;
use crate::math::{quat_from_axis_angle, quat_from_slice, rotation_matrix};
use crate::solver::{solve_position, SolveOptions, State};
use crate::system::{Joint, Marker, System};

#[derive(Clone, Debug)]
pub struct PendulumSpec {
    pub length: f64,
    pub mass: f64,
    pub gravity: f64,
    /// Angle from the downward vertical, radians, positive about `+Z`.
    pub angle: f64,
}

impl Default for PendulumSpec {
    fn default() -> Self {
        Self {
            length: 1.0,
            mass: 1.0,
            gravity: 9.81,
            angle: 2.0_f64.to_radians(),
        }
    }
}

impl PendulumSpec {
    pub fn analytical_period(&self) -> f64 {
        analytical_period(self.length, self.gravity)
    }
}

pub fn analytical_period(length: f64, gravity: f64) -> f64 {
    std::f64::consts::TAU * (2.0 * length / (3.0 * gravity)).sqrt()
}

pub fn simple_pendulum(spec: &PendulumSpec) -> (System, State) {
    let half = 0.5 * spec.length;
    let izz = spec.mass * spec.length * spec.length / 12.0;
    let mut system = System::new();
    system.gravity = Vector3::new(0.0, -spec.gravity, 0.0);
    let rod = system.add_body(RigidBody::from_principal(
        "rod", spec.mass, izz, 1.0e-4, izz,
    ));
    system.add_joint(Joint::revolute(
        "pivot",
        Marker::on_body(rod, Vector3::new(0.0, half, 0.0), Vector3::z()),
        Marker::on_ground(Vector3::zeros(), Vector3::z()),
    ));
    let mut state = system.neutral_state();
    place_rod(&mut state.q, 0, spec.angle, half);
    (system, state)
}

#[derive(Clone, Debug)]
pub struct DoublePendulumSpec {
    pub length1: f64,
    pub length2: f64,
    pub mass1: f64,
    pub mass2: f64,
    pub gravity: f64,
    pub angle1: f64,
    pub angle2: f64,
}

impl Default for DoublePendulumSpec {
    fn default() -> Self {
        Self {
            length1: 1.0,
            length2: 1.0,
            mass1: 1.0,
            mass2: 1.0,
            gravity: 9.81,
            angle1: 30.0_f64.to_radians(),
            angle2: -20.0_f64.to_radians(),
        }
    }
}

pub fn double_pendulum(
    spec: &DoublePendulumSpec,
) -> Result<(System, State), crate::solver::SolverError> {
    let mut system = System::new();
    system.gravity = Vector3::new(0.0, -spec.gravity, 0.0);
    let i1 = spec.mass1 * spec.length1 * spec.length1 / 12.0;
    let i2 = spec.mass2 * spec.length2 * spec.length2 / 12.0;
    let b1 = system.add_body(RigidBody::from_principal(
        "upper", spec.mass1, i1, 1.0e-4, i1,
    ));
    let b2 = system.add_body(RigidBody::from_principal(
        "lower", spec.mass2, i2, 1.0e-4, i2,
    ));
    system.add_joint(Joint::revolute(
        "pivot",
        Marker::on_body(b1, Vector3::new(0.0, 0.5 * spec.length1, 0.0), Vector3::z()),
        Marker::on_ground(Vector3::zeros(), Vector3::z()),
    ));
    system.add_joint(Joint::revolute(
        "elbow",
        Marker::on_body(
            b1,
            Vector3::new(0.0, -0.5 * spec.length1, 0.0),
            Vector3::z(),
        ),
        Marker::on_body(b2, Vector3::new(0.0, 0.5 * spec.length2, 0.0), Vector3::z()),
    ));
    let mut state = system.neutral_state();
    place_rod(
        &mut state.q,
        system.offset(b1),
        spec.angle1,
        0.5 * spec.length1,
    );
    let p1 = quat_from_axis_angle(Vector3::z(), spec.angle1);
    let rot1 = rotation_matrix(&p1);
    let r1 = Vector3::new(state.q[0], state.q[1], state.q[2]);
    let hinge = r1 + rot1 * Vector3::new(0.0, -0.5 * spec.length1, 0.0);
    let p2 = quat_from_axis_angle(Vector3::z(), spec.angle2);
    let rot2 = rotation_matrix(&p2);
    let r2 = hinge - rot2 * Vector3::new(0.0, 0.5 * spec.length2, 0.0);
    let o2 = system.offset(b2);
    state.q[o2] = r2.x;
    state.q[o2 + 1] = r2.y;
    state.q[o2 + 2] = r2.z;
    state.q[o2 + 3] = p2[0];
    state.q[o2 + 4] = p2[1];
    state.q[o2 + 5] = p2[2];
    state.q[o2 + 6] = p2[3];
    solve_position(&system, &mut state.q, 0.0, &SolveOptions::default())?;
    Ok((system, state))
}

/// Angle of a floating frame that was rotated about `+Z` from the identity.
pub fn frame_angle_z(q_body: &[f64]) -> f64 {
    let p = quat_from_slice(&q_body[3..7]);
    2.0 * p[3].atan2(p[0])
}

fn place_rod(q: &mut DVector<f64>, offset: usize, angle: f64, half_length: f64) {
    let p = quat_from_axis_angle(Vector3::z(), angle);
    let r = -rotation_matrix(&p) * Vector3::new(0.0, half_length, 0.0);
    q[offset] = r.x;
    q[offset + 1] = r.y;
    q[offset + 2] = r.z;
    q[offset + 3] = p[0];
    q[offset + 4] = p[1];
    q[offset + 5] = p[2];
    q[offset + 6] = p[3];
}
