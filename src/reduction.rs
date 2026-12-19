//! Craig-Bampton reduction of a 3D Euler-Bernoulli beam.
//!
//! The mesh, the consistent mass and stiffness, and the component-mode basis are
//! all built in this crate, so a flexible body can be exercised without Nastran,
//! Code_Aster, or CalculiX. A straight beam is enough for the piston idealization
//! and for the analytical checks (cantilever tip deflection, free-free frequencies).
//! The same [`ModalBody`](crate::modal::ModalBody) loader accepts a component that
//! was reduced elsewhere; the file layout is documented on [`ModalBody::write_mbc`].
//!
//! What a later importer would read from those codes:
//! - Nastran: DMIG mass and stiffness, or OP2 matrices, plus the residual
//!   structure's mode shapes at the interface grids.
//! - Code_Aster: `MODE_ITER_SIMULT` / `DEFI_BASE_MODALE` with `MODE_STAT` and a
//!   reduced `MACR_ELEM_DYNA` mass and stiffness.
//! - CalculiX: `*FREQUENCY` and `*SUBSTRUCTURE GENERATE` (or the `.mtx` / `.frd`
//!   matrices) at the retained nodes.
//!
//! This milestone does not parse those files.

use nalgebra::{DMatrix, DVector, Matrix3, SymmetricEigen, Vector3};

use crate::modal::{AttachmentNode, ModalBody, ShapeIntegrals};

/// Cross-section and material of a prismatic beam.
#[derive(Clone, Copy, Debug)]
pub struct BeamSection {
    pub young: f64,
    pub shear: f64,
    pub density: f64,
    pub area: f64,
    /// Second moment about the element y axis (bending that deflects along local z).
    pub i_y: f64,
    /// Second moment about the element z axis (bending that deflects along local y).
    pub i_z: f64,
    /// Saint-Venant torsion constant.
    pub torsion: f64,
}

/// Straight beam, nodes ordered from end to end.
#[derive(Clone, Debug)]
pub struct BeamMesh {
    pub nodes: Vec<Vector3<f64>>,
    pub section: BeamSection,
}

impl BeamMesh {
    /// Uniform beam on the Y axis. `origin_at_start` puts node 0 at the origin
    /// (a cantilever root); otherwise the beam is centered, for a free-free model
    /// whose center of mass is the floating-frame origin.
    pub fn along_y(
        length: f64,
        n_elements: usize,
        section: BeamSection,
        origin_at_start: bool,
    ) -> Self {
        let mut nodes = Vec::with_capacity(n_elements + 1);
        for i in 0..=n_elements {
            let y = length * (i as f64) / (n_elements as f64);
            let y = if origin_at_start { y } else { y - 0.5 * length };
            nodes.push(Vector3::new(0.0, y, 0.0));
        }
        Self { nodes, section }
    }

    pub fn length(&self) -> f64 {
        self.nodes
            .windows(2)
            .map(|pair| (pair[1] - pair[0]).norm())
            .sum()
    }

    pub fn ndof(&self) -> usize {
        self.nodes.len() * 6
    }
}

/// Consistent-mass finite-element model of a beam mesh.
pub struct BeamModel {
    pub mesh: BeamMesh,
    pub stiffness: DMatrix<f64>,
    pub mass: DMatrix<f64>,
}

impl BeamModel {
    pub fn assemble(mesh: BeamMesh) -> Self {
        let n = mesh.ndof();
        let mut stiffness = DMatrix::zeros(n, n);
        let mut mass = DMatrix::zeros(n, n);
        for pair in mesh.nodes.windows(2) {
            let (k_local, m_local) = element_matrices(&mesh.section, pair[0], pair[1]);
            let frame = element_frame(pair[0], pair[1]);
            let k_global = rotate_element(&k_local, &frame);
            let m_global = rotate_element(&m_local, &frame);
            let i0 = node_index(&mesh.nodes, pair[0]);
            let i1 = node_index(&mesh.nodes, pair[1]);
            scatter(&mut stiffness, &k_global, i0, i1);
            scatter(&mut mass, &m_global, i0, i1);
        }
        Self {
            mesh,
            stiffness,
            mass,
        }
    }

    /// Tip displacement under a tip force, with node 0 clamped. Exact for an
    /// Euler-Bernoulli beam because the static solution is a cubic polynomial.
    pub fn cantilever_tip(&self, force: Vector3<f64>) -> Vector3<f64> {
        let free: Vec<usize> = (6..self.mesh.ndof()).collect();
        let k = submatrix(&self.stiffness, &free, &free);
        let mut rhs = DVector::zeros(free.len());
        let tip = self.mesh.nodes.len() - 1;
        for axis in 0..3 {
            rhs[6 * (tip - 1) + axis] = force[axis];
        }
        let u = k.lu().solve(&rhs).expect("cantilever stiffness");
        Vector3::new(u[rhs.len() - 6], u[rhs.len() - 5], u[rhs.len() - 4])
    }
}

fn node_index(nodes: &[Vector3<f64>], point: Vector3<f64>) -> usize {
    nodes
        .iter()
        .position(|node| (node - point).norm() < 1e-12)
        .expect("element node")
}

fn element_frame(start: Vector3<f64>, end: Vector3<f64>) -> Matrix3<f64> {
    let axis = (end - start).normalize();
    let helper = if axis.z.abs() < 0.9 {
        Vector3::z()
    } else {
        Vector3::x()
    };
    let local_y = axis.cross(&helper).normalize();
    let local_z = axis.cross(&local_y);
    Matrix3::from_columns(&[axis, local_y, local_z])
}

fn element_matrices(
    section: &BeamSection,
    start: Vector3<f64>,
    end: Vector3<f64>,
) -> (DMatrix<f64>, DMatrix<f64>) {
    let length = (end - start).norm();
    let mut k = DMatrix::zeros(12, 12);
    let mut m = DMatrix::zeros(12, 12);
    let ea = section.young * section.area;
    let gj = section.shear * section.torsion;
    add_bar(&mut k, 0, 6, ea / length);
    add_bar(&mut k, 3, 9, gj / length);
    add_block(
        &mut k,
        [1, 5, 7, 11],
        bending_stiffness(section.young * section.i_z, length, false),
    );
    add_block(
        &mut k,
        [2, 4, 8, 10],
        bending_stiffness(section.young * section.i_y, length, true),
    );

    let mass = section.density * section.area * length;
    add_bar_mass(&mut m, 0, 6, mass);
    let rotary = section.density * section.torsion * length;
    add_bar_mass(&mut m, 3, 9, rotary);
    add_block(&mut m, [1, 5, 7, 11], bending_mass(mass, length, false));
    add_block(&mut m, [2, 4, 8, 10], bending_mass(mass, length, true));
    (k, m)
}

/// `flipped` is the bending plane whose rotation DOF is minus the slope.
fn bending_stiffness(ei: f64, length: f64, flipped: bool) -> [[f64; 4]; 4] {
    let l2 = length * length;
    let l3 = l2 * length;
    let (a, b, c, d) = (
        12.0 * ei / l3,
        6.0 * ei / l2,
        4.0 * ei / length,
        2.0 * ei / length,
    );
    if flipped {
        [[a, -b, -a, -b], [-b, c, b, d], [-a, b, a, b], [-b, d, b, c]]
    } else {
        [[a, b, -a, b], [b, c, -b, d], [-a, -b, a, -b], [b, d, -b, c]]
    }
}

fn bending_mass(mass: f64, length: f64, flipped: bool) -> [[f64; 4]; 4] {
    let scale = mass / 420.0;
    let l = length;
    let l2 = l * l;
    let (a, b, c, d, e, f, g) = (
        156.0 * scale,
        22.0 * l * scale,
        4.0 * l2 * scale,
        54.0 * scale,
        13.0 * l * scale,
        -3.0 * l2 * scale,
        -13.0 * l * scale,
    );
    if flipped {
        [[a, -b, d, -g], [-b, c, -e, f], [d, -e, a, b], [-g, f, b, c]]
    } else {
        [[a, b, d, g], [b, c, e, f], [d, e, a, -b], [g, f, -b, c]]
    }
}

fn add_bar(matrix: &mut DMatrix<f64>, i: usize, j: usize, value: f64) {
    matrix[(i, i)] += value;
    matrix[(j, j)] += value;
    matrix[(i, j)] -= value;
    matrix[(j, i)] -= value;
}

fn add_bar_mass(matrix: &mut DMatrix<f64>, i: usize, j: usize, mass: f64) {
    matrix[(i, i)] += mass / 3.0;
    matrix[(j, j)] += mass / 3.0;
    matrix[(i, j)] += mass / 6.0;
    matrix[(j, i)] += mass / 6.0;
}

fn add_block(matrix: &mut DMatrix<f64>, dofs: [usize; 4], block: [[f64; 4]; 4]) {
    for i in 0..4 {
        for j in 0..4 {
            matrix[(dofs[i], dofs[j])] += block[i][j];
        }
    }
}

fn rotate_element(local: &DMatrix<f64>, frame: &Matrix3<f64>) -> DMatrix<f64> {
    let mut global = DMatrix::zeros(12, 12);
    for block_i in 0..4 {
        for block_j in 0..4 {
            let mut block = Matrix3::zeros();
            for i in 0..3 {
                for j in 0..3 {
                    block[(i, j)] = local[(3 * block_i + i, 3 * block_j + j)];
                }
            }
            let rotated = frame * block * frame.transpose();
            for i in 0..3 {
                for j in 0..3 {
                    global[(3 * block_i + i, 3 * block_j + j)] = rotated[(i, j)];
                }
            }
        }
    }
    global
}

fn scatter(global: &mut DMatrix<f64>, element: &DMatrix<f64>, node_i: usize, node_j: usize) {
    for a in 0..12 {
        for b in 0..12 {
            let ia = dof_map(a, node_i, node_j);
            let ib = dof_map(b, node_i, node_j);
            global[(ia, ib)] += element[(a, b)];
        }
    }
}

fn dof_map(local: usize, node_i: usize, node_j: usize) -> usize {
    if local < 6 {
        node_i * 6 + local
    } else {
        node_j * 6 + (local - 6)
    }
}

fn submatrix(matrix: &DMatrix<f64>, rows: &[usize], cols: &[usize]) -> DMatrix<f64> {
    let mut out = DMatrix::zeros(rows.len(), cols.len());
    for (i, row) in rows.iter().enumerate() {
        for (j, col) in cols.iter().enumerate() {
            out[(i, j)] = matrix[(*row, *col)];
        }
    }
    out
}

/// Generalized eigenproblem `K φ = ω² M φ`, eigenvalues ascending.
pub fn generalized_eigen(
    stiffness: &DMatrix<f64>,
    mass: &DMatrix<f64>,
) -> (Vec<f64>, DMatrix<f64>) {
    let n = mass.nrows();
    let mut mass = mass.clone();
    if mass.clone().cholesky().is_none() {
        let shift = 1.0e-12 * mass.trace() / n as f64;
        for i in 0..n {
            mass[(i, i)] += shift;
        }
    }
    let factor = mass
        .cholesky()
        .expect("mass matrix is not positive definite");
    let inverse = factor.l().try_inverse().expect("mass factor");
    let mut transformed = &inverse * stiffness * inverse.transpose();
    transformed = (&transformed + transformed.transpose()) * 0.5;
    let eigen = SymmetricEigen::new(transformed);
    let physical = inverse.transpose() * eigen.eigenvectors;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        eigen.eigenvalues[i]
            .partial_cmp(&eigen.eigenvalues[j])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let values: Vec<f64> = order.iter().map(|&i| eigen.eigenvalues[i]).collect();
    let mut vectors = DMatrix::zeros(n, n);
    for (column, &index) in order.iter().enumerate() {
        vectors.set_column(column, &physical.column(index));
    }
    (values, vectors)
}

/// Craig-Bampton basis: constraint modes of `boundary` plus the lowest
/// `n_fixed` fixed-interface modes. Columns are not yet mass-normalized.
pub fn craig_bampton_basis(
    stiffness: &DMatrix<f64>,
    mass: &DMatrix<f64>,
    boundary: &[usize],
    n_fixed: usize,
) -> DMatrix<f64> {
    let n = stiffness.nrows();
    let mut boundary = boundary.to_vec();
    boundary.sort_unstable();
    boundary.dedup();
    let interior: Vec<usize> = (0..n).filter(|dof| !boundary.contains(dof)).collect();
    let k_ii = submatrix(stiffness, &interior, &interior);
    let k_ib = submatrix(stiffness, &interior, &boundary);
    let m_ii = submatrix(mass, &interior, &interior);
    let psi = k_ii
        .clone()
        .lu()
        .solve(&(-k_ib))
        .expect("fixed-interface stiffness");
    let n_dynamic = n_fixed.min(interior.len());
    let (_omega2, fixed) = if n_dynamic == 0 {
        (Vec::new(), DMatrix::zeros(interior.len(), 0))
    } else {
        let (values, vectors) = generalized_eigen(&k_ii, &m_ii);
        let mut modes = DMatrix::zeros(interior.len(), n_dynamic);
        for column in 0..n_dynamic {
            modes.set_column(column, &vectors.column(column));
        }
        (values, modes)
    };
    let n_cols = boundary.len() + n_dynamic;
    let mut basis = DMatrix::zeros(n, n_cols);
    for (local, &dof) in boundary.iter().enumerate() {
        basis[(dof, local)] = 1.0;
        for (row, &interior_dof) in interior.iter().enumerate() {
            basis[(interior_dof, local)] = psi[(row, local)];
        }
    }
    for column in 0..n_dynamic {
        for (row, &interior_dof) in interior.iter().enumerate() {
            basis[(interior_dof, boundary.len() + column)] = fixed[(row, column)];
        }
    }
    basis
}

/// Free-free flexible modes of a Craig-Bampton model.
///
/// The reduced pencil `Tᵀ K T`, `Tᵀ M T` is solved and the six rigid eigenvalues
/// are discarded. Each retained mode is mass-normalized in the full model.
pub fn free_flexible_modes(
    stiffness: &DMatrix<f64>,
    mass: &DMatrix<f64>,
    basis: &DMatrix<f64>,
    n_modes: usize,
) -> (Vec<f64>, DMatrix<f64>) {
    let reduced_k = basis.transpose() * stiffness * basis;
    let reduced_m = basis.transpose() * mass * basis;
    let (values, vectors) = generalized_eigen(&reduced_k, &reduced_m);
    let omega_scale = values.iter().copied().fold(0.0_f64, f64::max).max(1.0);
    let mut modes = Vec::new();
    let mut frequencies = Vec::new();
    for (column, omega2) in values.iter().enumerate() {
        if *omega2 <= 1.0e-8 * omega_scale {
            continue;
        }
        let mut shape = basis * vectors.column(column);
        let modal_mass = shape.dot(&(mass * &shape));
        if modal_mass <= 0.0 {
            continue;
        }
        shape /= modal_mass.sqrt();
        let omega2 = shape.dot(&(stiffness * &shape));
        frequencies.push(omega2.sqrt());
        modes.push(shape);
        if modes.len() == n_modes {
            break;
        }
    }
    let mut matrix = DMatrix::zeros(stiffness.nrows(), modes.len());
    for (column, mode) in modes.iter().enumerate() {
        matrix.set_column(column, mode);
    }
    (frequencies, matrix)
}

fn translation_mode(n_nodes: usize, axis: usize) -> DVector<f64> {
    let mut mode = DVector::zeros(n_nodes * 6);
    for node in 0..n_nodes {
        mode[6 * node + axis] = 1.0;
    }
    mode
}

fn position_field(nodes: &[Vector3<f64>], axis: usize) -> DVector<f64> {
    let mut field = DVector::zeros(nodes.len() * 6);
    for (node, point) in nodes.iter().enumerate() {
        field[6 * node + axis] = point[axis];
    }
    field
}

fn rotation_mode(nodes: &[Vector3<f64>], axis: usize) -> DVector<f64> {
    let direction = match axis {
        0 => Vector3::x(),
        1 => Vector3::y(),
        _ => Vector3::z(),
    };
    let mut mode = DVector::zeros(nodes.len() * 6);
    for (node, point) in nodes.iter().enumerate() {
        let displacement = direction.cross(point);
        for component in 0..3 {
            mode[6 * node + component] = displacement[component];
            mode[6 * node + 3 + component] = direction[component];
        }
    }
    mode
}

fn dot_m(mode: &DVector<f64>, mass: &DMatrix<f64>, other: &DVector<f64>) -> f64 {
    mode.dot(&(mass * other))
}

/// Invariants from the consistent mass (constant terms) and from translational
/// tributary masses (terms that multiply the modal amplitude).
fn integrals_of(mesh: &BeamMesh, mass: &DMatrix<f64>, modes: &DMatrix<f64>) -> ShapeIntegrals {
    let n_nodes = mesh.nodes.len();
    let n_modes = modes.ncols();
    let translations: Vec<_> = (0..3).map(|axis| translation_mode(n_nodes, axis)).collect();
    let positions: Vec<_> = (0..3)
        .map(|axis| position_field(&mesh.nodes, axis))
        .collect();
    let rotations: Vec<_> = (0..3)
        .map(|axis| rotation_mode(&mesh.nodes, axis))
        .collect();
    let total = dot_m(&translations[0], mass, &translations[0]);
    let mut center = Vector3::zeros();
    for axis in 0..3 {
        center[axis] = dot_m(&translations[axis], mass, &positions[axis]);
    }
    let mut inertia = Matrix3::zeros();
    for i in 0..3 {
        for j in 0..3 {
            inertia[(i, j)] = dot_m(&rotations[i], mass, &rotations[j]);
        }
    }
    let mut s = DMatrix::zeros(3, n_modes);
    let mut gamma0 = DMatrix::zeros(3, n_modes);
    let mut u_phi = DVector::zeros(n_modes);
    let mut modal_mass = DMatrix::zeros(n_modes, n_modes);
    for k in 0..n_modes {
        let mode = modes.column(k).into_owned();
        for axis in 0..3 {
            s[(axis, k)] = dot_m(&translations[axis], mass, &mode);
            gamma0[(axis, k)] = dot_m(&rotations[axis], mass, &mode);
            u_phi[k] += dot_m(&positions[axis], mass, &mode);
        }
        for l in 0..n_modes {
            let other = modes.column(l).into_owned();
            modal_mass[(k, l)] = dot_m(&mode, mass, &other);
        }
    }

    let mut particles = Vec::with_capacity(n_nodes);
    for (index, node) in mesh.nodes.iter().enumerate() {
        let tributary = tributary_length(&mesh.nodes, index);
        let point_mass = mesh.section.density * mesh.section.area * tributary;
        let mut shape = DMatrix::zeros(3, n_modes);
        for mode in 0..n_modes {
            for axis in 0..3 {
                shape[(axis, mode)] = modes[(6 * index + axis, mode)];
            }
        }
        particles.push((point_mass, *node, shape));
    }
    let lumped = ShapeIntegrals::from_particles(&particles);
    ShapeIntegrals {
        mass: total,
        c0: center,
        s,
        modal_mass,
        j0: inertia,
        j1: lumped.j1,
        j2: lumped.j2,
        gamma0,
        gamma1: lumped.gamma1,
        u_phi,
        b: lumped.b,
        q_outer: lumped.q_outer,
    }
}

fn tributary_length(nodes: &[Vector3<f64>], index: usize) -> f64 {
    let prev = if index == 0 {
        0.0
    } else {
        0.5 * (nodes[index] - nodes[index - 1]).norm()
    };
    let next = if index + 1 == nodes.len() {
        0.0
    } else {
        0.5 * (nodes[index + 1] - nodes[index]).norm()
    };
    prev + next
}

fn node_dofs(node: usize) -> Vec<usize> {
    (0..6).map(|dof| node * 6 + dof).collect()
}

fn attachment(
    mesh: &BeamMesh,
    modes: &DMatrix<f64>,
    node: usize,
    interface: bool,
) -> AttachmentNode {
    let n_modes = modes.ncols();
    let mut shape = DMatrix::zeros(3, n_modes);
    for mode in 0..n_modes {
        for axis in 0..3 {
            shape[(axis, mode)] = modes[(6 * node + axis, mode)];
        }
    }
    AttachmentNode {
        id: node as i64,
        position: mesh.nodes[node],
        shape,
        interface,
    }
}

/// Diagonal modal damping `2 ζ ω` on a mass-normalized basis (`M = I`).
pub fn modal_damping(frequencies: &[f64], ratio: f64) -> DMatrix<f64> {
    let mut damping = DMatrix::zeros(frequencies.len(), frequencies.len());
    for (index, omega) in frequencies.iter().enumerate() {
        damping[(index, index)] = 2.0 * ratio * omega;
    }
    damping
}

/// Rayleigh damping `α M + β K` on the modal matrices.
pub fn rayleigh_damping(
    modal_mass: &DMatrix<f64>,
    stiffness: &DMatrix<f64>,
    alpha: f64,
    beta: f64,
) -> DMatrix<f64> {
    modal_mass * alpha + stiffness * beta
}

/// Mass-normalized Craig-Bampton flexible body.
///
/// `boundary_nodes` are the interface nodes (their six DOFs each). The joint
/// that drives the engine is attached to the first of them; the last is kept as
/// an output node. `n_fixed` is the number of fixed-interface modes. `n_keep`
/// is how many free-free flexible modes of that basis are retained.
pub fn reduce_beam(
    mesh: BeamMesh,
    boundary_nodes: &[usize],
    n_fixed: usize,
    n_keep: usize,
    damping_ratio: f64,
    name: &str,
) -> ModalBody {
    let model = BeamModel::assemble(mesh);
    let mut boundary = Vec::new();
    for &node in boundary_nodes {
        boundary.extend(node_dofs(node));
    }
    let basis = craig_bampton_basis(&model.stiffness, &model.mass, &boundary, n_fixed);
    let (frequencies, modes) = free_flexible_modes(&model.stiffness, &model.mass, &basis, n_keep);
    let integrals = integrals_of(&model.mesh, &model.mass, &modes);
    let n = frequencies.len();
    let mut stiffness = DMatrix::zeros(n, n);
    for (index, omega) in frequencies.iter().enumerate() {
        stiffness[(index, index)] = omega * omega;
    }
    let damping = modal_damping(&frequencies, damping_ratio);
    let mut nodes = Vec::new();
    if let Some(&wrist) = boundary_nodes.first() {
        nodes.push(attachment(&model.mesh, &modes, wrist, true));
    }
    if boundary_nodes.len() > 1 {
        let crown = *boundary_nodes.last().unwrap();
        if crown != boundary_nodes[0] {
            nodes.push(attachment(&model.mesh, &modes, crown, false));
        }
    }
    ModalBody::new(name, integrals, stiffness, damping, nodes)
}

/// Aluminum-skirt idealization of the engine piston, centered on its mass.
///
/// The mass is the catalog piston mass. The area follows from that mass and the
/// skirt length at aluminum density, and the bending inertia is the circular
/// tube of outer radius 40 mm with that area. The wrist is node 0 and the crown
/// is the far node; both are Craig-Bampton boundaries so a static crown load is
/// in the constraint-mode space.
pub fn piston_modal_body(n_modes: usize, damping_ratio: f64) -> ModalBody {
    let length = 0.055;
    let mass = 0.35;
    let density = 2700.0;
    let young = 70.0e9;
    let poisson = 0.33;
    let area = mass / (density * length);
    let outer = 0.040;
    let inner_sq = outer * outer - area / std::f64::consts::PI;
    let radial = 0.25 * std::f64::consts::PI * (outer.powi(4) - inner_sq.powi(2));
    let section = BeamSection {
        young,
        shear: young / (2.0 * (1.0 + poisson)),
        density,
        area,
        i_y: radial,
        i_z: radial,
        torsion: 2.0 * radial,
    };
    let mesh = BeamMesh::along_y(length, 8, section, false);
    let last = mesh.nodes.len() - 1;
    reduce_beam(mesh, &[0, last], 4, n_modes, damping_ratio, "piston")
}

/// Euler-Bernoulli cantilever deflection `P L³ / (3 E I)`.
pub fn euler_bernoulli_tip(force: f64, length: f64, young: f64, inertia: f64) -> f64 {
    force * length.powi(3) / (3.0 * young * inertia)
}

/// Free-free bending frequencies `(β L)² sqrt(E I / μ) / L²`.
pub fn analytical_free_free(
    length: f64,
    young: f64,
    inertia: f64,
    mass_per_length: f64,
    count: usize,
) -> Vec<f64> {
    // Blevins / Euler-Bernoulli free-free wave numbers.
    const BETA_L: [f64; 4] = [4.730_040_74, 7.853_204_62, 10.995_607_84, 14.137_165_49];
    let scale = (young * inertia / mass_per_length).sqrt() / (length * length);
    BETA_L
        .iter()
        .take(count)
        .map(|beta| beta * beta * scale)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rectangle() -> BeamSection {
        let width = 0.02;
        let height = 0.04;
        let young = 70.0e9;
        BeamSection {
            young,
            shear: young / (2.0 * 1.3),
            density: 2700.0,
            area: width * height,
            i_y: width * height.powi(3) / 12.0,
            i_z: height * width.powi(3) / 12.0,
            torsion: width * height * (width * width + height * height) / 12.0,
        }
    }

    #[test]
    fn cantilever_tip_matches_euler_bernoulli() {
        let section = rectangle();
        let length = 0.8;
        let mesh = BeamMesh::along_y(length, 4, section, true);
        let model = BeamModel::assemble(mesh);
        let force = 1000.0;
        let tip = model.cantilever_tip(Vector3::new(force, 0.0, 0.0));
        // Local y of a Y-axis element is global X, and that bending uses I_z.
        let expected = euler_bernoulli_tip(force, length, section.young, section.i_z);
        let error = (tip.x - expected).abs() / expected;
        assert!(
            error < 1e-8,
            "ux = {}, expected {expected}, relative {error:.3e}",
            tip.x
        );
        assert!(tip.y.abs() < 1e-12, "axial leak {}", tip.y);
    }

    #[test]
    fn free_free_frequencies_match_the_beam_formula() {
        let section = rectangle();
        let length = 1.0;
        let mesh = BeamMesh::along_y(length, 16, section, false);
        let model = BeamModel::assemble(mesh);
        let boundary = [0, model.mesh.nodes.len() - 1];
        let mut dofs = node_dofs(boundary[0]);
        dofs.extend(node_dofs(boundary[1]));
        let basis = craig_bampton_basis(&model.stiffness, &model.mass, &dofs, 8);
        let (frequencies, _) = free_flexible_modes(&model.stiffness, &model.mass, &basis, 6);
        let mu = section.density * section.area;
        let weak = analytical_free_free(length, section.young, section.i_z.min(section.i_y), mu, 2);
        let strong =
            analytical_free_free(length, section.young, section.i_z.max(section.i_y), mu, 1);
        let mut expected = [weak[0], strong[0], weak[1]];
        expected.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for (got, want) in frequencies.iter().take(3).zip(expected.iter()) {
            let error = (got - want).abs() / want;
            assert!(
                error < 0.02,
                "frequency {got:.6} vs analytical {want:.6}, relative {error:.3e}"
            );
        }
    }

    #[test]
    fn rayleigh_damping_matches_a_modal_ratio_on_one_mode() {
        let mass = DMatrix::identity(1, 1);
        let omega = 20.0;
        let stiffness = DMatrix::from_element(1, 1, omega * omega);
        let alpha = 0.5;
        let beta = 1.0e-4;
        let damping = rayleigh_damping(&mass, &stiffness, alpha, beta);
        let zeta = damping[(0, 0)] / (2.0 * omega);
        let expected = alpha / (2.0 * omega) + beta * omega / 2.0;
        assert!((zeta - expected).abs() < 1e-12);
    }
}
