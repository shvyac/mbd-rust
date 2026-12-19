//! Body interface.
//!
//! Every floating-frame body — rigid today, flexible FFRF later — owns a contiguous
//! block of generalized coordinates whose first seven entries are
//! `[r_x, r_y, r_z, e0, e1, e2, e3]`. Modal coordinates, when they exist, are appended.
//! Joints never assume a block length: they ask the body for point and vector
//! Jacobians, so a flexible body can add columns without a change to the joint code.
//!
//! The body-frame origin is the center of mass for a rigid body. An FFRF body should
//! keep the floating-frame origin at the undeformed center of mass and override
//! [`Body::com_position`] if deformation moves the mass center.

use nalgebra::{DMatrix, DVector, Matrix3, Vector3, Vector4};

use crate::math::{
    g_matrix, quat_from_slice, rotated_vector_jacobian, rotation_matrix, Mat34, Quat,
};

/// A single body in the multibody system.
pub trait Body: Send + Sync {
    fn name(&self) -> &str;

    /// Number of generalized coordinates owned by this body.
    fn nq(&self) -> usize;

    fn mass(&self) -> f64;

    /// Rigid bodies and FFRF bodies carry a unit-quaternion floating frame in `q[3..7]`.
    fn has_unit_quaternion(&self) -> bool;

    fn com_position(&self, q: &[f64]) -> Vector3<f64>;

    fn rotation(&self, q: &[f64]) -> Matrix3<f64>;

    /// Write the `nq × nq` mass matrix into `out` at `(col, col)`.
    fn mass_matrix(&self, q: &[f64], out: &mut DMatrix<f64>, col: usize);

    /// Velocity-dependent inertial force so that `M a = Q_gyro + Q_applied - J^T λ`.
    fn gyroscopic_force(&self, q: &[f64], v: &[f64], out: &mut DVector<f64>, offset: usize);

    fn num_internal_constraints(&self) -> usize;

    /// Append internal constraints (the quaternion norm; later, modal constraints).
    fn internal_constraints(
        &self,
        q: &[f64],
        phi: &mut DVector<f64>,
        jac: &mut DMatrix<f64>,
        row: usize,
        col: usize,
    ) -> usize;

    fn point_position(&self, q: &[f64], point_local: &Vector3<f64>) -> Vector3<f64>;

    fn point_velocity(&self, q: &[f64], v: &[f64], point_local: &Vector3<f64>) -> Vector3<f64>;

    fn vector_direction(&self, q: &[f64], vector_local: &Vector3<f64>) -> Vector3<f64>;

    /// Add `sign * ∂p_world/∂q` into three Jacobian rows starting at `row`.
    fn accum_point_rows(
        &self,
        q: &[f64],
        point_local: &Vector3<f64>,
        jac: &mut DMatrix<f64>,
        row: usize,
        col: usize,
        sign: f64,
    );

    /// Add `sign * coeff · ∂p_world/∂q` into one Jacobian row.
    #[allow(clippy::too_many_arguments)]
    fn accum_point_dot(
        &self,
        q: &[f64],
        point_local: &Vector3<f64>,
        coeff_world: &Vector3<f64>,
        jac: &mut DMatrix<f64>,
        row: usize,
        col: usize,
        sign: f64,
    );

    /// Add `coeff · ∂u_world/∂q` into one Jacobian row and return `u_world`.
    fn accum_vector_dot(
        &self,
        q: &[f64],
        vector_local: &Vector3<f64>,
        coeff_world: &Vector3<f64>,
        jac: &mut DMatrix<f64>,
        row: usize,
        col: usize,
    );

    fn apply_force_at_point(
        &self,
        q: &[f64],
        point_local: &Vector3<f64>,
        force_world: &Vector3<f64>,
        gen: &mut DVector<f64>,
        offset: usize,
    );

    fn apply_local_torque(
        &self,
        q: &[f64],
        torque_local: &Vector3<f64>,
        gen: &mut DVector<f64>,
        offset: usize,
    );

    /// Convert a generalized force block into a world-frame wrench about the COM.
    fn wrench_from_generalized(
        &self,
        q: &[f64],
        generalized: &[f64],
    ) -> (Vector3<f64>, Vector3<f64>);

    /// Body-frame offset from the floating-frame origin to the current center of mass.
    fn com_offset_local(&self, _q: &[f64]) -> Vector3<f64> {
        Vector3::zeros()
    }

    /// Elastic strain energy. Gravity is accounted for by the system.
    fn elastic_potential(&self, _q: &[f64]) -> f64 {
        0.0
    }

    /// Gravity applied at the current center of mass, including modal virtual work.
    fn apply_gravity(
        &self,
        q: &[f64],
        gravity: &Vector3<f64>,
        gen: &mut DVector<f64>,
        offset: usize,
    ) {
        let weight = gravity * self.mass();
        self.apply_force_at_point(q, &self.com_offset_local(q), &weight, gen, offset);
    }
}

/// Rigid body with a diagonal or full inertia tensor about the center of mass.
#[derive(Clone, Debug)]
pub struct RigidBody {
    pub name: String,
    pub mass: f64,
    /// Inertia about the COM, expressed in the body frame.
    pub inertia: Matrix3<f64>,
}

impl RigidBody {
    pub fn new(name: impl Into<String>, mass: f64, inertia: Matrix3<f64>) -> Self {
        Self {
            name: name.into(),
            mass,
            inertia,
        }
    }

    pub fn from_principal(
        name: impl Into<String>,
        mass: f64,
        ixx: f64,
        iyy: f64,
        izz: f64,
    ) -> Self {
        Self::new(
            name,
            mass,
            Matrix3::from_diagonal(&Vector3::new(ixx, iyy, izz)),
        )
    }

    fn frame(q: &[f64]) -> (Quat, Matrix3<f64>, Mat34) {
        let p = quat_from_slice(&q[3..7]);
        let rot = rotation_matrix(&p);
        let g = g_matrix(&p);
        (p, rot, g)
    }
}

impl Body for RigidBody {
    fn name(&self) -> &str {
        &self.name
    }

    fn nq(&self) -> usize {
        7
    }

    fn mass(&self) -> f64 {
        self.mass
    }

    fn has_unit_quaternion(&self) -> bool {
        true
    }

    fn com_position(&self, q: &[f64]) -> Vector3<f64> {
        Vector3::new(q[0], q[1], q[2])
    }

    fn rotation(&self, q: &[f64]) -> Matrix3<f64> {
        rotation_matrix(&quat_from_slice(&q[3..7]))
    }

    fn mass_matrix(&self, q: &[f64], out: &mut DMatrix<f64>, col: usize) {
        let (_p, _rot, g) = Self::frame(q);
        for i in 0..3 {
            out[(col + i, col + i)] = self.mass;
        }
        let jg: Mat34 = self.inertia * g;
        let mpp: SMatrix4 = g.transpose() * jg * 4.0;
        for i in 0..4 {
            for j in 0..4 {
                out[(col + 3 + i, col + 3 + j)] = mpp[(i, j)];
            }
        }
    }

    fn gyroscopic_force(&self, q: &[f64], v: &[f64], out: &mut DVector<f64>, offset: usize) {
        let (_p, _rot, g) = Self::frame(q);
        let pdot = quat_from_slice(&v[3..7]);
        let gdot = g_matrix(&pdot);
        let omega: Vector3<f64> = g * pdot * 2.0;
        let jw = self.inertia * omega;
        let euler = omega.cross(&jw);
        let vel_term: Vector4<f64> = g.transpose() * (self.inertia * (gdot * pdot)) * 4.0;
        let euler_term: Vector4<f64> = g.transpose() * euler * 2.0;
        let q_p = -vel_term - euler_term;
        for i in 0..4 {
            out[offset + 3 + i] += q_p[i];
        }
    }

    fn num_internal_constraints(&self) -> usize {
        1
    }

    fn internal_constraints(
        &self,
        q: &[f64],
        phi: &mut DVector<f64>,
        jac: &mut DMatrix<f64>,
        row: usize,
        col: usize,
    ) -> usize {
        let p = quat_from_slice(&q[3..7]);
        phi[row] = p.dot(&p) - 1.0;
        for i in 0..4 {
            jac[(row, col + 3 + i)] = 2.0 * p[i];
        }
        1
    }

    fn point_position(&self, q: &[f64], point_local: &Vector3<f64>) -> Vector3<f64> {
        let (_p, rot, _g) = Self::frame(q);
        self.com_position(q) + rot * point_local
    }

    fn point_velocity(&self, q: &[f64], v: &[f64], point_local: &Vector3<f64>) -> Vector3<f64> {
        let (_p, rot, g) = Self::frame(q);
        let pdot = quat_from_slice(&v[3..7]);
        let omega_global = rot * (g * pdot * 2.0);
        let rel = rot * point_local;
        Vector3::new(v[0], v[1], v[2]) + omega_global.cross(&rel)
    }

    fn vector_direction(&self, q: &[f64], vector_local: &Vector3<f64>) -> Vector3<f64> {
        let (_p, rot, _g) = Self::frame(q);
        rot * vector_local
    }

    fn accum_point_rows(
        &self,
        q: &[f64],
        point_local: &Vector3<f64>,
        jac: &mut DMatrix<f64>,
        row: usize,
        col: usize,
        sign: f64,
    ) {
        let (p, _rot, _g) = Self::frame(q);
        for i in 0..3 {
            jac[(row + i, col + i)] += sign;
        }
        let du = rotated_vector_jacobian(&p, point_local);
        for i in 0..3 {
            for j in 0..4 {
                jac[(row + i, col + 3 + j)] += sign * du[(i, j)];
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn accum_point_dot(
        &self,
        q: &[f64],
        point_local: &Vector3<f64>,
        coeff_world: &Vector3<f64>,
        jac: &mut DMatrix<f64>,
        row: usize,
        col: usize,
        sign: f64,
    ) {
        let (p, _rot, _g) = Self::frame(q);
        jac[(row, col)] += sign * coeff_world.x;
        jac[(row, col + 1)] += sign * coeff_world.y;
        jac[(row, col + 2)] += sign * coeff_world.z;
        let du = rotated_vector_jacobian(&p, point_local);
        for j in 0..4 {
            let mut sum = 0.0;
            for i in 0..3 {
                sum += coeff_world[i] * du[(i, j)];
            }
            jac[(row, col + 3 + j)] += sign * sum;
        }
    }

    fn accum_vector_dot(
        &self,
        q: &[f64],
        vector_local: &Vector3<f64>,
        coeff_world: &Vector3<f64>,
        jac: &mut DMatrix<f64>,
        row: usize,
        col: usize,
    ) {
        let (p, _rot, _g) = Self::frame(q);
        let du = rotated_vector_jacobian(&p, vector_local);
        for j in 0..4 {
            let mut sum = 0.0;
            for i in 0..3 {
                sum += coeff_world[i] * du[(i, j)];
            }
            jac[(row, col + 3 + j)] += sum;
        }
    }

    fn apply_force_at_point(
        &self,
        q: &[f64],
        point_local: &Vector3<f64>,
        force_world: &Vector3<f64>,
        gen: &mut DVector<f64>,
        offset: usize,
    ) {
        let (p, _rot, _g) = Self::frame(q);
        gen[offset] += force_world.x;
        gen[offset + 1] += force_world.y;
        gen[offset + 2] += force_world.z;
        let du = rotated_vector_jacobian(&p, point_local);
        let gp: Vector4<f64> = du.transpose() * force_world;
        for i in 0..4 {
            gen[offset + 3 + i] += gp[i];
        }
    }

    fn apply_local_torque(
        &self,
        q: &[f64],
        torque_local: &Vector3<f64>,
        gen: &mut DVector<f64>,
        offset: usize,
    ) {
        let (_p, _rot, g) = Self::frame(q);
        let gp: Vector4<f64> = g.transpose() * torque_local * 2.0;
        for i in 0..4 {
            gen[offset + 3 + i] += gp[i];
        }
    }

    fn wrench_from_generalized(
        &self,
        q: &[f64],
        generalized: &[f64],
    ) -> (Vector3<f64>, Vector3<f64>) {
        let force = Vector3::new(generalized[0], generalized[1], generalized[2]);
        let (_p, rot, g) = Self::frame(q);
        let gp = Vector4::new(
            generalized[3],
            generalized[4],
            generalized[5],
            generalized[6],
        );
        let n_local: Vector3<f64> = g * gp * 0.5;
        (force, rot * n_local)
    }
}

type SMatrix4 = nalgebra::SMatrix<f64, 4, 4>;
