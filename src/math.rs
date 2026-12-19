//! Quaternion kinematics used by the rigid-body (and later floating-frame) coordinates.
//!
//! Euler parameters are stored scalar-first: `p = [e0, e1, e2, e3]`, with `e0` the scalar
//! part. The rotation matrix is an active, right-handed map `u_global = A(p) u_local`.

use nalgebra::{Matrix3, SMatrix, Vector3, Vector4};

/// Scalar-first unit quaternion.
pub type Quat = Vector4<f64>;

/// 3×4 matrix `G(p)` with `ω_local = 2 G(p) ṗ`.
pub type Mat34 = SMatrix<f64, 3, 4>;

pub fn quat_identity() -> Quat {
    Quat::new(1.0, 0.0, 0.0, 0.0)
}

pub fn quat_from_slice(q: &[f64]) -> Quat {
    Quat::new(q[0], q[1], q[2], q[3])
}

pub fn quat_normalize(p: &Quat) -> Quat {
    let n = p.norm();
    if n == 0.0 {
        quat_identity()
    } else {
        p / n
    }
}

/// Unit quaternion for a right-handed rotation about `axis` by `angle` radians.
pub fn quat_from_axis_angle(axis: Vector3<f64>, angle: f64) -> Quat {
    let half = 0.5 * angle;
    let s = half.sin();
    let a = if axis.norm() < 1e-15 {
        Vector3::z()
    } else {
        axis.normalize()
    };
    Quat::new(half.cos(), a.x * s, a.y * s, a.z * s)
}

pub fn skew(v: &Vector3<f64>) -> Matrix3<f64> {
    Matrix3::new(0.0, -v.z, v.y, v.z, 0.0, -v.x, -v.y, v.x, 0.0)
}

/// Active rotation matrix. Rows are listed in mathematical order.
pub fn rotation_matrix(p: &Quat) -> Matrix3<f64> {
    let e0 = p[0];
    let e1 = p[1];
    let e2 = p[2];
    let e3 = p[3];
    Matrix3::new(
        2.0 * (e0 * e0 + e1 * e1) - 1.0,
        2.0 * (e1 * e2 - e0 * e3),
        2.0 * (e1 * e3 + e0 * e2),
        2.0 * (e1 * e2 + e0 * e3),
        2.0 * (e0 * e0 + e2 * e2) - 1.0,
        2.0 * (e2 * e3 - e0 * e1),
        2.0 * (e1 * e3 - e0 * e2),
        2.0 * (e2 * e3 + e0 * e1),
        2.0 * (e0 * e0 + e3 * e3) - 1.0,
    )
}

/// `ω_local = 2 G(p) ṗ`, and `ṗ = (1/2) G(p)^T ω_local` on the unit sphere.
///
/// This is Nikravesh's `G`, consistent with the Hamilton product
/// `ṗ = (1/2) p ⊗ [0, ω_local]` and with [`rotation_matrix`]. `G` is linear in
/// the Euler parameters, so `Ġ(ṗ) = G(ṗ)`.
pub fn g_matrix(p: &Quat) -> Mat34 {
    let e0 = p[0];
    let e1 = p[1];
    let e2 = p[2];
    let e3 = p[3];
    Mat34::new(
        -e1, e0, e3, -e2, // row 0
        -e2, -e3, e0, e1, // row 1
        -e3, e2, -e1, e0, // row 2
    )
}

/// Algebraic Jacobian `∂(A(p) u)/∂p` of the quadratic rotation map.
///
/// The columns are partial derivatives with respect to `e0, e1, e2, e3`. On the
/// unit sphere this agrees with `-2 A skew(u) G` for every rate tangent to the
/// sphere; the radial column differs, and the constraint residual uses this
/// algebraic derivative.
pub fn rotated_vector_jacobian(p: &Quat, vector_local: &Vector3<f64>) -> Mat34 {
    let e0 = p[0];
    let e1 = p[1];
    let e2 = p[2];
    let e3 = p[3];
    let column = |matrix: Matrix3<f64>| matrix * vector_local;
    let c0 = column(Matrix3::new(
        4.0 * e0,
        -2.0 * e3,
        2.0 * e2,
        2.0 * e3,
        4.0 * e0,
        -2.0 * e1,
        -2.0 * e2,
        2.0 * e1,
        4.0 * e0,
    ));
    let c1 = column(Matrix3::new(
        4.0 * e1,
        2.0 * e2,
        2.0 * e3,
        2.0 * e2,
        0.0,
        -2.0 * e0,
        2.0 * e3,
        2.0 * e0,
        0.0,
    ));
    let c2 = column(Matrix3::new(
        0.0,
        2.0 * e1,
        2.0 * e0,
        2.0 * e1,
        4.0 * e2,
        2.0 * e3,
        -2.0 * e0,
        2.0 * e3,
        0.0,
    ));
    let c3 = column(Matrix3::new(
        0.0,
        -2.0 * e0,
        2.0 * e1,
        2.0 * e0,
        0.0,
        2.0 * e2,
        2.0 * e1,
        2.0 * e2,
        4.0 * e3,
    ));
    Mat34::from_columns(&[c0, c1, c2, c3])
}

/// Body-frame angular velocity from a floating-frame coordinate block `[r, p]`.
pub fn angular_velocity_local(q: &[f64], v: &[f64]) -> Vector3<f64> {
    let p = quat_from_slice(&q[3..7]);
    let pdot = quat_from_slice(&v[3..7]);
    g_matrix(&p) * pdot * 2.0
}

/// Global angular velocity of a floating frame.
pub fn angular_velocity_global(q: &[f64], v: &[f64]) -> Vector3<f64> {
    let p = quat_from_slice(&q[3..7]);
    rotation_matrix(&p) * angular_velocity_local(q, v)
}

/// Global angular acceleration of a floating frame.
///
/// `ω_local = 2 G(p) ṗ` and `G` is linear, so `α_local = 2 G(ṗ) ṗ + 2 G(p) p̈`.
/// Transport to the inertial frame does not add a term: `ω × ω = 0`.
pub fn angular_acceleration_global(q: &[f64], v: &[f64], a: &[f64]) -> Vector3<f64> {
    let p = quat_from_slice(&q[3..7]);
    let pdot = quat_from_slice(&v[3..7]);
    let pddot = quat_from_slice(&a[3..7]);
    let alpha_local = (g_matrix(&pdot) * pdot + g_matrix(&p) * pddot) * 2.0;
    rotation_matrix(&p) * alpha_local
}

/// Complete a right-handed triad `(ref_x, ref_y, axis)` from a single axis.
/// `ref_x × ref_y = axis`.
pub fn complete_triad(axis: Vector3<f64>) -> (Vector3<f64>, Vector3<f64>, Vector3<f64>) {
    let h = if axis.norm() < 1e-15 {
        Vector3::z()
    } else {
        axis.normalize()
    };
    let helper = if h.z.abs() < 0.9 {
        Vector3::z()
    } else {
        Vector3::x()
    };
    let ref_x = h.cross(&helper).normalize();
    let ref_y = h.cross(&ref_x);
    (ref_x, ref_y, h)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotation_about_z_is_active_and_orthonormal() {
        let p = quat_from_axis_angle(Vector3::z(), std::f64::consts::FRAC_PI_2);
        let rot = rotation_matrix(&p);
        let image = rot * Vector3::x();
        assert!((image - Vector3::y()).norm() < 1e-12);
        assert!((rot.transpose() * rot - Matrix3::identity()).norm() < 1e-12);
        assert!((rot.determinant() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn skew_matches_cross_product() {
        let v = Vector3::new(0.2, -0.4, 0.7);
        let w = Vector3::new(-0.3, 0.5, 0.1);
        assert!((skew(&v) * w - v.cross(&w)).norm() < 1e-14);
    }

    #[test]
    fn g_matrix_reproduces_angular_velocity_and_rotation_rate() {
        let axis = Vector3::new(0.2, -0.5, 0.8).normalize();
        let p = quat_from_axis_angle(axis, 0.4);
        let omega_local = Vector3::new(0.3, -0.2, 0.5);
        let g = g_matrix(&p);
        assert!((g * p).norm() < 1e-12, "G p = 0 on every quaternion");
        let ggt = g * g.transpose();
        assert!(
            (ggt - Matrix3::identity()).norm() < 1e-12,
            "G G^T = I for a unit quaternion"
        );
        let pdot: Vector4<f64> = g.transpose() * omega_local * 0.5;
        let omega_back: Vector3<f64> = g * pdot * 2.0;
        assert!((omega_back - omega_local).norm() < 1e-12);

        let dt = 1e-7;
        let rot1 = rotation_matrix(&p);
        let rot2 = rotation_matrix(&quat_normalize(&(p + pdot * dt)));
        let u_local = Vector3::new(0.2, -0.4, 0.5);
        let du_fd = (rot2 * u_local - rot1 * u_local) / dt;
        let du = (rot1 * omega_local).cross(&(rot1 * u_local));
        assert!(
            (du_fd - du).norm() < 1e-6,
            "finite-difference rotation rate {du_fd:?} vs {du:?}"
        );

        let du_dp: Mat34 = rot1 * skew(&u_local) * g * (-2.0);
        let du_map: Vector3<f64> = du_dp * pdot;
        assert!((du_map - du).norm() < 1e-12);

        let algebraic = rotated_vector_jacobian(&p, &u_local);
        let algebraic_rate: Vector3<f64> = algebraic * pdot;
        assert!(
            (algebraic_rate - du).norm() < 1e-12,
            "algebraic Jacobian must reproduce the tangent rotation rate"
        );
    }

    #[test]
    fn rotated_vector_jacobian_matches_finite_differences() {
        let p = quat_from_axis_angle(Vector3::new(0.3, -0.2, 0.8).normalize(), 0.6);
        let u = Vector3::new(0.1, -0.2, 0.05);
        let eps = 1e-7;
        let mut fd = Mat34::zeros();
        for j in 0..4 {
            let mut plus = p;
            let mut minus = p;
            plus[j] += eps;
            minus[j] -= eps;
            let rate = (rotation_matrix(&plus) * u - rotation_matrix(&minus) * u) / (2.0 * eps);
            for i in 0..3 {
                fd[(i, j)] = rate[i];
            }
        }
        let analytic = rotated_vector_jacobian(&p, &u);
        assert!(
            (fd - analytic).norm() < 1e-7,
            "algebraic Jacobian error {}",
            (fd - analytic).norm()
        );
    }

    #[test]
    fn g_matrix_argument_order_at_identity() {
        let g = g_matrix(&quat_identity());
        let mut expected = Mat34::zeros();
        expected[(0, 1)] = 1.0;
        expected[(1, 2)] = 1.0;
        expected[(2, 3)] = 1.0;
        assert!((g - expected).norm() < 1e-15);
    }

    #[test]
    fn angular_acceleration_matches_the_body_frame_map() {
        let axis = Vector3::new(0.2, -0.5, 0.8).normalize();
        let p = quat_from_axis_angle(axis, 0.4);
        let omega = Vector3::new(0.3, -0.2, 0.5);
        let alpha = Vector3::new(-0.4, 0.15, 0.25);
        let g = g_matrix(&p);
        let pdot = g.transpose() * omega * 0.5;
        let rate_term = g_matrix(&pdot) * pdot * 2.0;
        let pddot = g.transpose() * (alpha - rate_term) * 0.5;
        let mut q = [0.0; 7];
        let mut v = [0.0; 7];
        let mut a = [0.0; 7];
        for i in 0..4 {
            q[3 + i] = p[i];
            v[3 + i] = pdot[i];
            a[3 + i] = pddot[i];
        }
        let got = angular_acceleration_global(&q, &v, &a);
        let expected = rotation_matrix(&p) * alpha;
        assert!(
            (got - expected).norm() < 1e-12,
            "angular acceleration {got:?} vs {expected:?}"
        );
    }
}
