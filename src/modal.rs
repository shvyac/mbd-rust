//! Floating frame of reference (FFRF) body with a modal elastic field.
//!
//! Coordinates of one body are `[R(3), p(4), η]`: the origin and Euler parameters
//! of the floating frame, then one amplitude per mode. A material point is
//!
//! ```text
//! r = R + A(p) (ū + Φ η)
//! ```
//!
//! `Φ` has one column per mode. The inertia coupling is stored as shape integrals
//! (the invariants of the reference configuration) so the mass matrix and the
//! quadratic-velocity force are assembled without revisiting the finite-element mesh.
//! Modal stiffness and damping are diagonal in the mass-normalized basis produced
//! by the reducer, but the body accepts any symmetric `K` and `C` and any mode count.
//!
//! Constraints are attached by matching a joint's local point to a stored node.
//! Those nodes are the Craig-Bampton interface (and any extra output stations).
//! A point that is not a node moves with the floating frame only.

use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

use nalgebra::{DMatrix, DVector, Matrix3, Vector3, Vector4};

use crate::body::Body;
use crate::math::{g_matrix, quat_from_slice, rotation_matrix, skew};

/// One attachment station: an interface node a joint can land on, or an output
/// node used to report deformation.
#[derive(Clone, Debug)]
pub struct AttachmentNode {
    pub id: i64,
    pub position: Vector3<f64>,
    /// Translational mode-shape columns, `3 × n_modes`, in the body frame.
    pub shape: DMatrix<f64>,
    pub interface: bool,
}

/// Inertia shape integrals of a modal body about the floating-frame origin.
///
/// Built from mass points `(m, ū, Φ)` by [`ShapeIntegrals::from_particles`]. A
/// finite-element reducer can fill the same fields from `tᵀ M t` and `φᵀ M φ`
/// inner products; the two constructions are checked against each other.
#[derive(Clone, Debug)]
pub struct ShapeIntegrals {
    pub mass: f64,
    /// `∫ ρ ū dV`. Zero when the frame origin is the undeformed center of mass.
    pub c0: Vector3<f64>,
    /// Columns `∫ ρ φ_k dV`, shape `3 × n`.
    pub s: DMatrix<f64>,
    /// Modal mass `∫ ρ Φᵀ Φ dV`.
    pub modal_mass: DMatrix<f64>,
    pub j0: Matrix3<f64>,
    /// `J1_k = ∫ ρ [2 (ū·φ_k) I − ū φ_kᵀ − φ_k ūᵀ] dV`.
    pub j1: Vec<Matrix3<f64>>,
    /// `J2_kl = ∫ ρ [(φ_k·φ_l) I − φ_k φ_lᵀ] dV`, index `k * n + l`.
    pub j2: Vec<Matrix3<f64>>,
    /// Columns `∫ ρ ū × φ_k dV`, shape `3 × n`.
    pub gamma0: DMatrix<f64>,
    /// `Γ1_l` has columns `∫ ρ φ_l × φ_k dV`.
    pub gamma1: Vec<DMatrix<f64>>,
    /// `(∫ ρ ū·φ_k dV)`.
    pub u_phi: DVector<f64>,
    /// `B_k = ∫ ρ φ_k ūᵀ dV`.
    pub b: Vec<Matrix3<f64>>,
    /// `Q_kl = ∫ ρ φ_k φ_lᵀ dV`, index `k * n + l`.
    pub q_outer: Vec<Matrix3<f64>>,
}

impl ShapeIntegrals {
    pub fn n_modes(&self) -> usize {
        self.modal_mass.nrows()
    }

    pub fn from_particles(particles: &[(f64, Vector3<f64>, DMatrix<f64>)]) -> Self {
        let n = particles
            .first()
            .map(|(_, _, phi)| phi.ncols())
            .unwrap_or(0);
        let mut mass = 0.0;
        let mut c0 = Vector3::zeros();
        let mut s = DMatrix::zeros(3, n);
        let mut modal_mass = DMatrix::zeros(n, n);
        let mut j0 = Matrix3::zeros();
        let mut j1 = vec![Matrix3::zeros(); n];
        let mut j2 = vec![Matrix3::zeros(); n * n];
        let mut gamma0 = DMatrix::zeros(3, n);
        let mut gamma1 = vec![DMatrix::zeros(3, n); n];
        let mut u_phi = DVector::zeros(n);
        let mut b = vec![Matrix3::zeros(); n];
        let mut q_outer = vec![Matrix3::zeros(); n * n];

        for (m, u, phi) in particles {
            mass += m;
            c0 += u * *m;
            j0 += inertia_of(*m, u);
            for k in 0..n {
                let pk = column3(phi, k);
                add_column(&mut s, k, pk * *m);
                u_phi[k] += m * u.dot(&pk);
                b[k] += (pk * *m) * u.transpose();
                add_column(&mut gamma0, k, u.cross(&pk) * *m);
                j1[k] += coupling_j1(*m, u, &pk);
                for l in 0..n {
                    let pl = column3(phi, l);
                    modal_mass[(k, l)] += m * pk.dot(&pl);
                    j2[k * n + l] += inertia_cross(*m, &pk, &pl);
                    q_outer[k * n + l] += pk * pl.transpose() * *m;
                    add_column(&mut gamma1[l], k, pl.cross(&pk) * *m);
                }
            }
        }

        Self {
            mass,
            c0,
            s,
            modal_mass,
            j0,
            j1,
            j2,
            gamma0,
            gamma1,
            u_phi,
            b,
            q_outer,
        }
    }

    pub fn center(&self, eta: &DVector<f64>) -> Vector3<f64> {
        self.c0 + vec3(&(&self.s * eta))
    }

    pub fn inertia(&self, eta: &DVector<f64>) -> Matrix3<f64> {
        let n = self.n_modes();
        let mut j = self.j0;
        for k in 0..n {
            j += self.j1[k] * eta[k];
            for l in 0..n {
                j += self.j2[k * n + l] * (eta[k] * eta[l]);
            }
        }
        j
    }

    pub fn gamma(&self, eta: &DVector<f64>) -> DMatrix<f64> {
        let mut gamma = self.gamma0.clone();
        for (l, block) in self.gamma1.iter().enumerate() {
            gamma += block * eta[l];
        }
        gamma
    }

    /// Mass matrix in `[R, p, η]` coordinates.
    pub fn mass_matrix(&self, q: &[f64]) -> DMatrix<f64> {
        let n = self.n_modes();
        let eta = DVector::from_column_slice(&q[7..7 + n]);
        let p = quat_from_slice(&q[3..7]);
        let g = g_matrix(&p);
        let rot = rotation_matrix(&p);
        let c = self.center(&eta);
        let inertia = self.inertia(&eta);
        let gamma = self.gamma(&eta);

        let mut mass = DMatrix::zeros(7 + n, 7 + n);
        for i in 0..3 {
            mass[(i, i)] = self.mass;
        }
        let m_rp = -rot * skew(&c) * g * 2.0;
        mass.view_mut((0, 3), (3, 4)).copy_from(&m_rp);
        mass.view_mut((3, 0), (4, 3)).copy_from(&m_rp.transpose());
        let m_pp = g.transpose() * inertia * g * 4.0;
        mass.view_mut((3, 3), (4, 4)).copy_from(&m_pp);
        if n > 0 {
            let m_re = rot * &self.s;
            mass.view_mut((0, 7), (3, n)).copy_from(&m_re);
            mass.view_mut((7, 0), (n, 3)).copy_from(&m_re.transpose());
            let m_pe = g.transpose() * &gamma * 2.0;
            mass.view_mut((3, 7), (4, n)).copy_from(&m_pe);
            mass.view_mut((7, 3), (n, 4)).copy_from(&m_pe.transpose());
            mass.view_mut((7, 7), (n, n)).copy_from(&self.modal_mass);
        }
        mass
    }

    /// Negative of the quadratic-velocity inertial force, in `[R, p, η]` coordinates.
    pub fn quadratic_force(&self, q: &[f64], v: &[f64]) -> DVector<f64> {
        let n = self.n_modes();
        let eta = DVector::from_column_slice(&q[7..7 + n]);
        let eta_dot = DVector::from_column_slice(&v[7..7 + n]);
        let p = quat_from_slice(&q[3..7]);
        let pdot = quat_from_slice(&v[3..7]);
        let g = g_matrix(&p);
        let rot = rotation_matrix(&p);
        let omega = g * pdot * 2.0;
        let alpha = g_matrix(&pdot) * pdot * 2.0;
        let c = self.center(&eta);
        let inertia = self.inertia(&eta);
        let gamma = self.gamma(&eta);
        let sigma = &self.u_phi + &self.modal_mass * &eta;
        let sigma_dot = sigma.dot(&eta_dot);
        let s_eta_dot = vec3(&(&self.s * &eta_dot));

        let f_body =
            alpha.cross(&c) + omega.cross(&omega.cross(&c)) + omega.cross(&s_eta_dot) * 2.0;
        let mut n_body = inertia * alpha + omega.cross(&(inertia * omega));
        n_body += omega * (2.0 * sigma_dot);
        n_body -= self.centrifugal_map(&eta, &omega, &eta_dot) * 2.0;

        let mut gen = DVector::zeros(7 + n);
        let f_global = rot * f_body;
        for i in 0..3 {
            gen[i] = -f_global[i];
        }
        let n_p = g.transpose() * n_body * 2.0;
        for i in 0..4 {
            gen[3 + i] = -n_p[i];
        }
        if n > 0 {
            let mut g_eta = gamma.transpose() * alpha;
            for k in 0..n {
                let mut centripetal = omega.dot(&(self.b[k] * omega));
                for l in 0..n {
                    centripetal += eta[l] * omega.dot(&(self.q_outer[k * n + l] * omega));
                }
                centripetal -= omega.dot(&omega) * sigma[k];
                g_eta[k] += centripetal;
                let mut coriolis = 0.0;
                for (j, block) in self.gamma1.iter().enumerate() {
                    let column = Vector3::new(block[(0, k)], block[(1, k)], block[(2, k)]);
                    coriolis += eta_dot[j] * omega.dot(&column);
                }
                g_eta[k] += 2.0 * coriolis;
            }
            for k in 0..n {
                gen[7 + k] = -g_eta[k];
            }
        }
        gen
    }

    fn centrifugal_map(
        &self,
        eta: &DVector<f64>,
        omega: &Vector3<f64>,
        eta_dot: &DVector<f64>,
    ) -> Vector3<f64> {
        let n = self.n_modes();
        let mut mapped = Vector3::zeros();
        for k in 0..n {
            let mut column = self.b[k] * omega;
            for l in 0..n {
                column += self.q_outer[k * n + l] * omega * eta[l];
            }
            mapped += column * eta_dot[k];
        }
        mapped
    }
}

fn inertia_of(mass: f64, u: &Vector3<f64>) -> Matrix3<f64> {
    (Matrix3::identity() * u.dot(u) - u * u.transpose()) * mass
}

fn inertia_cross(mass: f64, a: &Vector3<f64>, b: &Vector3<f64>) -> Matrix3<f64> {
    (Matrix3::identity() * a.dot(b) - a * b.transpose()) * mass
}

fn coupling_j1(mass: f64, u: &Vector3<f64>, phi: &Vector3<f64>) -> Matrix3<f64> {
    (Matrix3::identity() * (2.0 * u.dot(phi)) - u * phi.transpose() - phi * u.transpose()) * mass
}

fn column3(matrix: &DMatrix<f64>, column: usize) -> Vector3<f64> {
    Vector3::new(
        matrix[(0, column)],
        matrix[(1, column)],
        matrix[(2, column)],
    )
}

fn add_column(matrix: &mut DMatrix<f64>, column: usize, value: Vector3<f64>) {
    for i in 0..3 {
        matrix[(i, column)] += value[i];
    }
}

fn vec3(v: &DVector<f64>) -> Vector3<f64> {
    if v.len() < 3 {
        Vector3::zeros()
    } else {
        Vector3::new(v[0], v[1], v[2])
    }
}

/// Modal flexible body. The floating-frame origin should be the undeformed
/// center of mass (`c0 = 0`); joints then refer to node coordinates in that frame.
#[derive(Clone, Debug)]
pub struct ModalBody {
    pub name: String,
    pub integrals: ShapeIntegrals,
    pub stiffness: DMatrix<f64>,
    pub damping: DMatrix<f64>,
    pub nodes: Vec<AttachmentNode>,
}

impl ModalBody {
    pub fn new(
        name: impl Into<String>,
        integrals: ShapeIntegrals,
        stiffness: DMatrix<f64>,
        damping: DMatrix<f64>,
        nodes: Vec<AttachmentNode>,
    ) -> Self {
        let n = integrals.n_modes();
        assert_eq!(stiffness.nrows(), n, "stiffness must be n_modes × n_modes");
        assert_eq!(damping.nrows(), n, "damping must be n_modes × n_modes");
        Self {
            name: name.into(),
            integrals,
            stiffness,
            damping,
            nodes,
        }
    }

    pub fn n_modes(&self) -> usize {
        self.integrals.n_modes()
    }

    fn eta(&self, q: &[f64]) -> DVector<f64> {
        DVector::from_column_slice(&q[7..7 + self.n_modes()])
    }

    fn node_for(&self, point_local: &Vector3<f64>) -> Option<&AttachmentNode> {
        self.nodes
            .iter()
            .find(|node| (node.position - point_local).norm() <= 1.0e-9)
    }

    fn material_point(
        &self,
        q: &[f64],
        point_local: &Vector3<f64>,
    ) -> (Vector3<f64>, DMatrix<f64>) {
        let found = self
            .node_for(point_local)
            .map(|node| (node.position, node.shape.clone()));
        match found {
            Some((position, shape)) => {
                let d = if self.n_modes() == 0 {
                    position
                } else {
                    position + vec3(&(&shape * self.eta(q)))
                };
                (d, shape)
            }
            None => (*point_local, DMatrix::zeros(3, self.n_modes())),
        }
    }

    /// Write the component. See the crate README for the `MBC 1` layout and for
    /// how a Nastran or CalculiX export would fill the same fields.
    pub fn write_mbc(&self, path: &Path) -> std::io::Result<()> {
        let mut file = File::create(path)?;
        writeln!(file, "MBC 1")?;
        writeln!(file, "name {}", self.name.replace(' ', "_"))?;
        writeln!(file, "n_modes {}", self.n_modes())?;
        write_matrix(&mut file, "stiffness", &self.stiffness)?;
        write_matrix(&mut file, "damping", &self.damping)?;
        write_matrix(&mut file, "modal_mass", &self.integrals.modal_mass)?;
        writeln!(file, "mass {:.16e}", self.integrals.mass)?;
        writeln!(
            file,
            "c0 {:.16e} {:.16e} {:.16e}",
            self.integrals.c0.x, self.integrals.c0.y, self.integrals.c0.z
        )?;
        write_matrix(&mut file, "s", &self.integrals.s)?;
        write_matrix(
            &mut file,
            "j0",
            &DMatrix::from_fn(3, 3, |i, j| self.integrals.j0[(i, j)]),
        )?;
        write_blocks(&mut file, "j1", &self.integrals.j1)?;
        write_blocks(&mut file, "j2", &self.integrals.j2)?;
        write_matrix(&mut file, "gamma0", &self.integrals.gamma0)?;
        write_dyn_blocks(&mut file, "gamma1", &self.integrals.gamma1)?;
        write_vector(&mut file, "u_phi", &self.integrals.u_phi)?;
        write_blocks(&mut file, "b", &self.integrals.b)?;
        write_blocks(&mut file, "q_outer", &self.integrals.q_outer)?;
        writeln!(file, "n_nodes {}", self.nodes.len())?;
        writeln!(file, "nodes")?;
        for node in &self.nodes {
            write!(
                file,
                "{} {:.16e} {:.16e} {:.16e} {} ",
                node.id,
                node.position.x,
                node.position.y,
                node.position.z,
                if node.interface { 1 } else { 0 }
            )?;
            write_matrix_values(&mut file, &node.shape)?;
        }
        Ok(())
    }

    pub fn read_mbc(path: &Path) -> std::io::Result<Self> {
        let file = File::open(path)?;
        let mut tokens = Vec::new();
        for line in BufReader::new(file).lines() {
            let line = line?;
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            tokens.extend(trimmed.split_whitespace().map(|s| s.to_string()));
        }
        parse_mbc(&tokens)
            .map_err(|message| std::io::Error::new(std::io::ErrorKind::InvalidData, message))
    }
}

impl Body for ModalBody {
    fn name(&self) -> &str {
        &self.name
    }

    fn nq(&self) -> usize {
        7 + self.n_modes()
    }

    fn num_internal_constraints(&self) -> usize {
        1
    }

    fn mass(&self) -> f64 {
        self.integrals.mass
    }

    fn has_unit_quaternion(&self) -> bool {
        true
    }

    fn com_position(&self, q: &[f64]) -> Vector3<f64> {
        let rot = rotation_matrix(&quat_from_slice(&q[3..7]));
        Vector3::new(q[0], q[1], q[2]) + rot * self.com_offset_local(q)
    }

    fn com_offset_local(&self, q: &[f64]) -> Vector3<f64> {
        if self.mass() == 0.0 {
            return Vector3::zeros();
        }
        self.integrals.center(&self.eta(q)) / self.mass()
    }

    fn rotation(&self, q: &[f64]) -> Matrix3<f64> {
        rotation_matrix(&quat_from_slice(&q[3..7]))
    }

    fn elastic_potential(&self, q: &[f64]) -> f64 {
        let eta = self.eta(q);
        0.5 * eta.dot(&(&self.stiffness * &eta))
    }

    fn mass_matrix(&self, q: &[f64], mass: &mut DMatrix<f64>, offset: usize) {
        let local = self.integrals.mass_matrix(q);
        let n = local.nrows();
        mass.view_mut((offset, offset), (n, n)).copy_from(&local);
    }

    fn gyroscopic_force(&self, q: &[f64], v: &[f64], gen: &mut DVector<f64>, offset: usize) {
        let quadratic = self.integrals.quadratic_force(q, v);
        let n = self.n_modes();
        let eta = self.eta(q);
        let eta_dot = DVector::from_column_slice(&v[7..7 + n]);
        let elastic = &self.stiffness * &eta + &self.damping * &eta_dot;
        for i in 0..7 {
            gen[offset + i] += quadratic[i];
        }
        for k in 0..n {
            gen[offset + 7 + k] += quadratic[7 + k] - elastic[k];
        }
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
        let (d, _) = self.material_point(q, point_local);
        Vector3::new(q[0], q[1], q[2]) + self.rotation(q) * d
    }

    fn point_velocity(&self, q: &[f64], v: &[f64], point_local: &Vector3<f64>) -> Vector3<f64> {
        let (d, shape) = self.material_point(q, point_local);
        let rot = self.rotation(q);
        let p = quat_from_slice(&q[3..7]);
        let pdot = quat_from_slice(&v[3..7]);
        let omega = rot * (g_matrix(&p) * pdot * 2.0);
        let eta_dot = DVector::from_column_slice(&v[7..7 + self.n_modes()]);
        let elastic = if self.n_modes() == 0 {
            Vector3::zeros()
        } else {
            vec3(&(&shape * eta_dot))
        };
        Vector3::new(v[0], v[1], v[2]) + omega.cross(&(rot * d)) + rot * elastic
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
        let (d, shape) = self.material_point(q, point_local);
        let p = quat_from_slice(&q[3..7]);
        let rot = rotation_matrix(&p);
        for i in 0..3 {
            jac[(row + i, col + i)] += sign;
        }
        let dr_dp = crate::math::rotated_vector_jacobian(&p, &d);
        for i in 0..3 {
            for j in 0..4 {
                jac[(row + i, col + 3 + j)] += sign * dr_dp[(i, j)];
            }
        }
        if self.n_modes() > 0 {
            let modal = rot * shape;
            for i in 0..3 {
                for k in 0..self.n_modes() {
                    jac[(row + i, col + 7 + k)] += sign * modal[(i, k)];
                }
            }
        }
    }

    fn vector_direction(&self, q: &[f64], vector_local: &Vector3<f64>) -> Vector3<f64> {
        self.rotation(q) * vector_local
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
        let (d, shape) = self.material_point(q, point_local);
        let p = quat_from_slice(&q[3..7]);
        let rot = rotation_matrix(&p);
        for i in 0..3 {
            jac[(row, col + i)] += sign * coeff_world[i];
        }
        let dr_dp = crate::math::rotated_vector_jacobian(&p, &d);
        for j in 0..4 {
            let mut sum = 0.0;
            for i in 0..3 {
                sum += coeff_world[i] * dr_dp[(i, j)];
            }
            jac[(row, col + 3 + j)] += sign * sum;
        }
        if self.n_modes() > 0 {
            let modal = rot * shape;
            for k in 0..self.n_modes() {
                let mut sum = 0.0;
                for i in 0..3 {
                    sum += coeff_world[i] * modal[(i, k)];
                }
                jac[(row, col + 7 + k)] += sign * sum;
            }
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
        let p = quat_from_slice(&q[3..7]);
        let dr_dp = crate::math::rotated_vector_jacobian(&p, vector_local);
        for j in 0..4 {
            let mut sum = 0.0;
            for i in 0..3 {
                sum += coeff_world[i] * dr_dp[(i, j)];
            }
            jac[(row, col + 3 + j)] += sum;
        }
    }

    fn apply_force_at_point(
        &self,
        q: &[f64],
        point_local: &Vector3<f64>,
        force_global: &Vector3<f64>,
        gen: &mut DVector<f64>,
        offset: usize,
    ) {
        let (d, shape) = self.material_point(q, point_local);
        let p = quat_from_slice(&q[3..7]);
        let rot = rotation_matrix(&p);
        for i in 0..3 {
            gen[offset + i] += force_global[i];
        }
        let gp = crate::math::rotated_vector_jacobian(&p, &d).transpose() * force_global;
        for i in 0..4 {
            gen[offset + 3 + i] += gp[i];
        }
        if self.n_modes() > 0 {
            let modal = shape.transpose() * (rot.transpose() * force_global);
            for k in 0..self.n_modes() {
                gen[offset + 7 + k] += modal[k];
            }
        }
    }

    fn apply_gravity(
        &self,
        q: &[f64],
        gravity: &Vector3<f64>,
        gen: &mut DVector<f64>,
        offset: usize,
    ) {
        let weight = gravity * self.mass();
        let offset_local = self.com_offset_local(q);
        // The center of mass moves as (S η) / m, so its modal shape is S / m.
        let shape = if self.n_modes() == 0 || self.mass() == 0.0 {
            DMatrix::zeros(3, self.n_modes())
        } else {
            &self.integrals.s / self.mass()
        };
        let p = quat_from_slice(&q[3..7]);
        let rot = rotation_matrix(&p);
        for i in 0..3 {
            gen[offset + i] += weight[i];
        }
        let gp = crate::math::rotated_vector_jacobian(&p, &offset_local).transpose() * weight;
        for i in 0..4 {
            gen[offset + 3 + i] += gp[i];
        }
        if self.n_modes() > 0 {
            let modal = shape.transpose() * (rot.transpose() * weight);
            for k in 0..self.n_modes() {
                gen[offset + 7 + k] += modal[k];
            }
        }
    }

    fn apply_local_torque(
        &self,
        q: &[f64],
        torque_local: &Vector3<f64>,
        gen: &mut DVector<f64>,
        offset: usize,
    ) {
        let p = quat_from_slice(&q[3..7]);
        let gp = g_matrix(&p).transpose() * torque_local * 2.0;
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
        let p = quat_from_slice(&q[3..7]);
        let rot = rotation_matrix(&p);
        let gp = Vector4::new(
            generalized[3],
            generalized[4],
            generalized[5],
            generalized[6],
        );
        let n_origin = g_matrix(&p) * gp * 0.5;
        let f_body = rot.transpose() * force;
        let n_com = n_origin - self.com_offset_local(q).cross(&f_body);
        (force, rot * n_com)
    }
}

fn write_matrix(file: &mut File, name: &str, matrix: &DMatrix<f64>) -> std::io::Result<()> {
    writeln!(file, "{name} {} {}", matrix.nrows(), matrix.ncols())?;
    write_matrix_values(file, matrix)
}

fn write_vector(file: &mut File, name: &str, vector: &DVector<f64>) -> std::io::Result<()> {
    writeln!(file, "{name} {}", vector.len())?;
    write_row(file, vector.as_slice())
}

fn write_blocks(file: &mut File, name: &str, blocks: &[Matrix3<f64>]) -> std::io::Result<()> {
    writeln!(file, "{name} {}", blocks.len())?;
    for block in blocks {
        let packed = DMatrix::from_fn(3, 3, |i, j| block[(i, j)]);
        write_matrix_values(file, &packed)?;
    }
    Ok(())
}

fn write_dyn_blocks(file: &mut File, name: &str, blocks: &[DMatrix<f64>]) -> std::io::Result<()> {
    writeln!(file, "{name} {}", blocks.len())?;
    for block in blocks {
        write_matrix_values(file, block)?;
    }
    Ok(())
}

fn write_matrix_values(file: &mut File, matrix: &DMatrix<f64>) -> std::io::Result<()> {
    let mut first = true;
    for row in 0..matrix.nrows() {
        for col in 0..matrix.ncols() {
            if !first {
                write!(file, " ")?;
            }
            first = false;
            write!(file, "{:.16e}", matrix[(row, col)])?;
        }
    }
    writeln!(file)
}

fn write_row(file: &mut File, values: &[f64]) -> std::io::Result<()> {
    for (i, value) in values.iter().enumerate() {
        if i > 0 {
            write!(file, " ")?;
        }
        write!(file, "{value:.16e}")?;
    }
    writeln!(file)
}

struct Cursor<'a> {
    tokens: &'a [String],
    index: usize,
}

impl Cursor<'_> {
    fn next(&mut self) -> Result<&str, String> {
        let token = self
            .tokens
            .get(self.index)
            .ok_or_else(|| "unexpected end of MBC file".to_string())?;
        self.index += 1;
        Ok(token.as_str())
    }

    fn expect(&mut self, expected: &str) -> Result<(), String> {
        let got = self.next()?;
        if got != expected {
            return Err(format!("expected '{expected}', found '{got}'"));
        }
        Ok(())
    }

    fn number(&mut self) -> Result<f64, String> {
        let token = self.next()?;
        token
            .parse()
            .map_err(|_| format!("expected a number, found '{token}'"))
    }

    fn integer(&mut self) -> Result<usize, String> {
        let token = self.next()?;
        token
            .parse()
            .map_err(|_| format!("expected an integer, found '{token}'"))
    }

    fn matrix(&mut self) -> Result<DMatrix<f64>, String> {
        let rows = self.integer()?;
        let cols = self.integer()?;
        let mut values = Vec::with_capacity(rows * cols);
        for _ in 0..rows * cols {
            values.push(self.number()?);
        }
        Ok(DMatrix::from_row_slice(rows, cols, &values))
    }

    fn vector(&mut self) -> Result<DVector<f64>, String> {
        let len = self.integer()?;
        let mut values = Vec::with_capacity(len);
        for _ in 0..len {
            values.push(self.number()?);
        }
        Ok(DVector::from_column_slice(&values))
    }

    fn blocks(&mut self) -> Result<Vec<Matrix3<f64>>, String> {
        let count = self.integer()?;
        let mut blocks = Vec::with_capacity(count);
        for _ in 0..count {
            let mut values = [0.0; 9];
            for value in &mut values {
                *value = self.number()?;
            }
            blocks.push(Matrix3::from_row_slice(&values));
        }
        Ok(blocks)
    }

    fn dyn_blocks(&mut self, rows: usize, cols: usize) -> Result<Vec<DMatrix<f64>>, String> {
        let count = self.integer()?;
        let mut blocks = Vec::with_capacity(count);
        for _ in 0..count {
            let mut values = vec![0.0; rows * cols];
            for value in &mut values {
                *value = self.number()?;
            }
            blocks.push(DMatrix::from_row_slice(rows, cols, &values));
        }
        Ok(blocks)
    }
}

fn parse_mbc(tokens: &[String]) -> Result<ModalBody, String> {
    let mut cursor = Cursor { tokens, index: 0 };
    cursor.expect("MBC")?;
    cursor.expect("1")?;
    cursor.expect("name")?;
    let name = cursor.next()?.to_string();
    cursor.expect("n_modes")?;
    let n_modes = cursor.integer()?;
    cursor.expect("stiffness")?;
    let stiffness = cursor.matrix()?;
    cursor.expect("damping")?;
    let damping = cursor.matrix()?;
    cursor.expect("modal_mass")?;
    let modal_mass = cursor.matrix()?;
    cursor.expect("mass")?;
    let mass = cursor.number()?;
    cursor.expect("c0")?;
    let c0 = Vector3::new(cursor.number()?, cursor.number()?, cursor.number()?);
    cursor.expect("s")?;
    let s = cursor.matrix()?;
    cursor.expect("j0")?;
    let j0 = cursor.matrix()?;
    cursor.expect("j1")?;
    let j1 = cursor.blocks()?;
    cursor.expect("j2")?;
    let j2 = cursor.blocks()?;
    cursor.expect("gamma0")?;
    let gamma0 = cursor.matrix()?;
    cursor.expect("gamma1")?;
    let gamma1 = cursor.dyn_blocks(3, n_modes)?;
    cursor.expect("u_phi")?;
    let u_phi = cursor.vector()?;
    cursor.expect("b")?;
    let b = cursor.blocks()?;
    cursor.expect("q_outer")?;
    let q_outer = cursor.blocks()?;
    cursor.expect("n_nodes")?;
    let n_nodes = cursor.integer()?;
    cursor.expect("nodes")?;
    let mut nodes = Vec::with_capacity(n_nodes);
    for _ in 0..n_nodes {
        let id: i64 = cursor
            .next()?
            .parse()
            .map_err(|_| "node id is not an integer".to_string())?;
        let position = Vector3::new(cursor.number()?, cursor.number()?, cursor.number()?);
        let interface = cursor.integer()? == 1;
        let mut shape = DMatrix::zeros(3, n_modes);
        for row in 0..3 {
            for col in 0..n_modes {
                shape[(row, col)] = cursor.number()?;
            }
        }
        nodes.push(AttachmentNode {
            id,
            position,
            shape,
            interface,
        });
    }
    let integrals = ShapeIntegrals {
        mass,
        c0,
        s,
        modal_mass,
        j0: Matrix3::from_row_slice(j0.as_slice()),
        j1,
        j2,
        gamma0,
        gamma1,
        u_phi,
        b,
        q_outer,
    };
    Ok(ModalBody::new(name, integrals, stiffness, damping, nodes))
}

/// Reference mass matrix and quadratic force by summing particles. Used to
/// check the invariant formulas; not part of the time-stepping path.
pub fn particle_reference(
    particles: &[(f64, Vector3<f64>, DMatrix<f64>)],
    q: &[f64],
    v: &[f64],
) -> (DMatrix<f64>, DVector<f64>) {
    let n = particles
        .first()
        .map(|(_, _, phi)| phi.ncols())
        .unwrap_or(0);
    let nq = 7 + n;
    let eta = DVector::from_column_slice(&q[7..7 + n]);
    let eta_dot = DVector::from_column_slice(&v[7..7 + n]);
    let p = quat_from_slice(&q[3..7]);
    let pdot = quat_from_slice(&v[3..7]);
    let g = g_matrix(&p);
    let rot = rotation_matrix(&p);
    let omega = g * pdot * 2.0;
    let alpha = g_matrix(&pdot) * pdot * 2.0;
    let mut mass = DMatrix::zeros(nq, nq);
    let mut force = DVector::zeros(nq);
    for (m, u, phi) in particles {
        let d = u + vec3(&(phi * &eta));
        let phi_dot = vec3(&(phi * &eta_dot));
        let a_quad = alpha.cross(&d) + omega.cross(&omega.cross(&d)) + omega.cross(&phi_dot) * 2.0;
        let f_body = a_quad * *m;
        let f_global = rot * f_body;
        let moment = d.cross(&f_body);
        for i in 0..3 {
            force[i] -= f_global[i];
        }
        let gp = g.transpose() * moment * 2.0;
        for i in 0..4 {
            force[3 + i] -= gp[i];
        }
        if n > 0 {
            let modal = phi.transpose() * f_body;
            for k in 0..n {
                force[7 + k] -= modal[k];
            }
        }

        let b_p = -rot * skew(&d) * g * 2.0;
        let b_eta = rot * phi;
        for i in 0..3 {
            mass[(i, i)] += m;
        }
        for i in 0..3 {
            for j in 0..4 {
                mass[(i, 3 + j)] += m * b_p[(i, j)];
                mass[(3 + j, i)] += m * b_p[(i, j)];
            }
            for k in 0..n {
                mass[(i, 7 + k)] += m * b_eta[(i, k)];
                mass[(7 + k, i)] += m * b_eta[(i, k)];
            }
        }
        let pp = b_p.transpose() * b_p * *m;
        for i in 0..4 {
            for j in 0..4 {
                mass[(3 + i, 3 + j)] += pp[(i, j)];
            }
        }
        if n > 0 {
            let pe = b_p.transpose() * &b_eta * *m;
            let ee = b_eta.transpose() * &b_eta * *m;
            for i in 0..4 {
                for k in 0..n {
                    mass[(3 + i, 7 + k)] += pe[(i, k)];
                    mass[(7 + k, 3 + i)] += pe[(i, k)];
                }
            }
            for k in 0..n {
                for l in 0..n {
                    mass[(7 + k, 7 + l)] += ee[(k, l)];
                }
            }
        }
    }
    (mass, force)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body::RigidBody;
    use crate::math::quat_from_axis_angle;

    fn sample_particles() -> Vec<(f64, Vector3<f64>, DMatrix<f64>)> {
        let mut particles = Vec::new();
        let stations = [-0.4, -0.1, 0.2, 0.5];
        for (i, y) in stations.iter().enumerate() {
            let mut shape = DMatrix::zeros(3, 2);
            shape[(1, 0)] = y * y;
            shape[(0, 1)] = 0.1 * y;
            shape[(2, 1)] = 0.05 * (*y) * (i as f64);
            particles.push((
                0.2 + 0.05 * i as f64,
                Vector3::new(0.01 * i as f64, *y, -0.02),
                shape,
            ));
        }
        particles
    }

    fn sample_state(n: usize) -> (DVector<f64>, DVector<f64>) {
        let mut q = DVector::zeros(7 + n);
        q[0] = 0.3;
        q[1] = -0.2;
        q[2] = 0.1;
        let p = quat_from_axis_angle(Vector3::new(0.2, 0.5, -0.3).normalize(), 0.4);
        for i in 0..4 {
            q[3 + i] = p[i];
        }
        let mut v = DVector::zeros(7 + n);
        v[0] = 0.5;
        v[1] = -0.3;
        v[2] = 0.2;
        let pdot = g_matrix(&p).transpose() * Vector3::new(1.1, -0.4, 0.7) * 0.5;
        for i in 0..4 {
            v[3 + i] = pdot[i];
        }
        for k in 0..n {
            q[7 + k] = 0.02 * (k as f64 + 1.0);
            v[7 + k] = -0.05 * (k as f64 + 1.0);
        }
        (q, v)
    }

    #[test]
    fn invariants_match_a_direct_particle_sum() {
        let particles = sample_particles();
        let integrals = ShapeIntegrals::from_particles(&particles);
        let (q, v) = sample_state(2);
        let (mass_ref, force_ref) = particle_reference(&particles, q.as_slice(), v.as_slice());
        let mass = integrals.mass_matrix(q.as_slice());
        let force = integrals.quadratic_force(q.as_slice(), v.as_slice());
        let mass_err = (mass - mass_ref).abs().max();
        let force_err = (force - force_ref).abs().max();
        assert!(mass_err < 1e-9, "mass error {mass_err:.3e}");
        assert!(force_err < 1e-9, "quadratic-force error {force_err:.3e}");
    }

    #[test]
    fn zero_modes_match_a_rigid_body_at_the_center_of_mass() {
        let particles = [
            (1.0, Vector3::new(0.0, 0.2, 0.0), DMatrix::zeros(3, 0)),
            (1.0, Vector3::new(0.0, -0.2, 0.0), DMatrix::zeros(3, 0)),
        ];
        let integrals = ShapeIntegrals::from_particles(&particles);
        let rigid = RigidBody::new("rigid", integrals.mass, integrals.j0);
        let body = ModalBody::new(
            "modal",
            integrals,
            DMatrix::zeros(0, 0),
            DMatrix::zeros(0, 0),
            Vec::new(),
        );
        let (q, v) = sample_state(0);
        let mut mass_m = DMatrix::zeros(7, 7);
        let mut mass_r = DMatrix::zeros(7, 7);
        body.mass_matrix(q.as_slice(), &mut mass_m, 0);
        rigid.mass_matrix(q.as_slice(), &mut mass_r, 0);
        let mut force_m = DVector::zeros(7);
        let mut force_r = DVector::zeros(7);
        body.gyroscopic_force(q.as_slice(), v.as_slice(), &mut force_m, 0);
        rigid.gyroscopic_force(q.as_slice(), v.as_slice(), &mut force_r, 0);
        assert!((mass_m - mass_r).abs().max() < 1e-12);
        assert!((force_m - force_r).abs().max() < 1e-12);
    }

    #[test]
    fn component_file_round_trips() {
        let particles = sample_particles();
        let integrals = ShapeIntegrals::from_particles(&particles);
        let n = integrals.n_modes();
        let stiffness = DMatrix::from_diagonal(&DVector::from_vec(vec![10.0, 40.0]));
        let damping = DMatrix::from_diagonal(&DVector::from_vec(vec![0.2, 0.5]));
        let nodes = vec![AttachmentNode {
            id: 7,
            position: particles[0].1,
            shape: particles[0].2.clone(),
            interface: true,
        }];
        let body = ModalBody::new("sample", integrals, stiffness, damping, nodes);
        let path = std::env::temp_dir().join("mbd-sample-roundtrip.mbc");
        body.write_mbc(&path).unwrap();
        let loaded = ModalBody::read_mbc(&path).unwrap();
        let (q, _v) = sample_state(n);
        let mut mass_a = DMatrix::zeros(7 + n, 7 + n);
        let mut mass_b = DMatrix::zeros(7 + n, 7 + n);
        body.mass_matrix(q.as_slice(), &mut mass_a, 0);
        loaded.mass_matrix(q.as_slice(), &mut mass_b, 0);
        assert!((mass_a - mass_b).abs().max() < 1e-12);
        assert_eq!(loaded.nodes[0].id, 7);
        assert!(loaded.nodes[0].interface);
    }
}
