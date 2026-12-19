//! Craig-Bampton reduction of a 3D hex model to an `MBC 1` modal body.
//!
//! The retained boundary is every translational degree of freedom of the
//! `WRIST_PIN` and `CROWN` node sets. Constraint modes and fixed-interface
//! modes are built on that partition. The free-free flexible modes of the
//! reduced pencil become the floating-frame modal basis. The wrist joint and
//! the gas force attach to averaged master nodes: the mean position and the
//! mean mode shape of each set. Skirt and crown nodes are stored as well, so a
//! post-processor can recover the surface deformation.

use nalgebra::{DMatrix, Vector3};

use crate::fem3d::{gauss_points, interpolate_hex, HexMesh, MassKind, SolidModel};
use crate::modal::{AttachmentNode, ModalBody, ShapeIntegrals};
use crate::reduction::{generalized_eigen, modal_damping};
use crate::sparse::{subspace_eigen, SparseCholesky, SparseMatrix};

/// Reduced solid piston, including the nodal modes a plotter needs.
pub struct SolidReduction {
    pub body: ModalBody,
    pub mesh: HexMesh,
    pub frequencies_rad_s: Vec<f64>,
    /// One entry per retained mode: displacement of every mesh node.
    pub mode_shapes: Vec<Vec<Vector3<f64>>>,
    pub full_dof: usize,
    pub boundary_dof: usize,
    pub wrist: Vector3<f64>,
    pub crown: Vector3<f64>,
}

/// Reduce `mesh` and shift the floating frame to the undeformed center of mass.
pub fn reduce_solid(
    mesh: HexMesh,
    n_fixed: usize,
    n_keep: usize,
    damping_ratio: f64,
    name: &str,
) -> Result<SolidReduction, String> {
    let model = SolidModel::assemble(mesh, MassKind::Consistent)?;
    let (mass, center) = model.mass_properties();
    if mass <= 0.0 {
        return Err("solid mass is not positive".into());
    }
    let boundary_nodes = boundary_nodes(&model.mesh);
    if boundary_nodes.is_empty() {
        return Err("mesh has no WRIST_PIN or CROWN nodes".into());
    }
    let mut boundary = Vec::new();
    for &node in &boundary_nodes {
        boundary.extend([node * 3, node * 3 + 1, node * 3 + 2]);
    }
    boundary.sort_unstable();
    boundary.dedup();
    let n = model.mesh.ndof();
    let mut is_boundary = vec![false; n];
    for &dof in &boundary {
        is_boundary[dof] = true;
    }
    let interior: Vec<usize> = (0..n).filter(|&dof| !is_boundary[dof]).collect();
    let k_ii = model.stiffness.principal(&interior);
    let m_ii = model.mass.principal(&interior);
    let factor = SparseCholesky::factor(&k_ii)?;

    let n_boundary = boundary.len();
    let mut psi = vec![vec![0.0; interior.len()]; n_boundary];
    for (column, &boundary_dof) in boundary.iter().enumerate() {
        let mut rhs = vec![0.0; interior.len()];
        for (row, &interior_dof) in interior.iter().enumerate() {
            rhs[row] = -model.stiffness.get(interior_dof, boundary_dof);
        }
        psi[column] = factor.solve(&rhs);
    }

    let n_fixed = n_fixed.min(interior.len());
    let fixed_modes = if n_fixed == 0 {
        Vec::new()
    } else {
        let (_values, vectors) = subspace_eigen(&k_ii, &m_ii, n_fixed, 0.0)?;
        vectors
    };

    let n_cols = n_boundary + fixed_modes.len();
    let mut basis = vec![vec![0.0; n]; n_cols];
    for (column, &dof) in boundary.iter().enumerate() {
        basis[column][dof] = 1.0;
        for (row, &interior_dof) in interior.iter().enumerate() {
            basis[column][interior_dof] = psi[column][row];
        }
    }
    for (offset, mode) in fixed_modes.iter().enumerate() {
        for (row, &interior_dof) in interior.iter().enumerate() {
            basis[n_boundary + offset][interior_dof] = mode[row];
        }
    }

    let reduced_k = reduced_product(&model.stiffness, &basis);
    let reduced_m = reduced_product(&model.mass, &basis);
    let (values, vectors) = generalized_eigen(&reduced_k, &reduced_m);
    let scale = values.iter().copied().fold(0.0_f64, f64::max).max(1.0);
    let mut frequencies = Vec::new();
    let mut full_modes: Vec<Vec<f64>> = Vec::new();
    for (column, omega2) in values.iter().enumerate() {
        if *omega2 <= 1.0e-8 * scale {
            continue;
        }
        let mut shape = vec![0.0; n];
        for (basis_column, weight) in vectors.column(column).iter().enumerate() {
            for (dof, value) in shape.iter_mut().enumerate() {
                *value += basis[basis_column][dof] * weight;
            }
        }
        let mut mass_shape = vec![0.0; n];
        model.mass.matvec(&shape, &mut mass_shape);
        let modal_mass = dot(&shape, &mass_shape);
        if modal_mass <= 0.0 {
            continue;
        }
        let norm = modal_mass.sqrt();
        for value in &mut shape {
            *value /= norm;
        }
        let mut stiffness_shape = vec![0.0; n];
        model.stiffness.matvec(&shape, &mut stiffness_shape);
        frequencies.push(dot(&shape, &stiffness_shape).max(0.0).sqrt());
        full_modes.push(shape);
        if full_modes.len() == n_keep {
            break;
        }
    }
    if full_modes.is_empty() {
        return Err("reduction retained no flexible modes".into());
    }

    let mut mesh = model.mesh;
    mesh.translate(center);
    let integrals = integrals_from_mesh(&mesh, &full_modes);
    let n_modes = full_modes.len();
    let mut stiffness = DMatrix::zeros(n_modes, n_modes);
    for (index, omega) in frequencies.iter().enumerate() {
        stiffness[(index, index)] = omega * omega;
    }
    let damping = modal_damping(&frequencies, damping_ratio);

    let wrist_nodes = mesh.node_set("WRIST_PIN").to_vec();
    let crown_nodes = mesh.node_set("CROWN").to_vec();
    let wrist = average_position(&mesh, &wrist_nodes);
    let crown = average_position(&mesh, &crown_nodes);
    let mut nodes = vec![
        master_node(1, wrist, &wrist_nodes, &full_modes, true),
        master_node(2, crown, &crown_nodes, &full_modes, false),
    ];
    let mut output = mesh.node_set("SKIRT").to_vec();
    output.extend(crown_nodes.iter().copied());
    output.sort_unstable();
    output.dedup();
    for &node in &output {
        nodes.push(AttachmentNode {
            id: mesh.node_ids[node],
            position: mesh.nodes[node],
            shape: nodal_shape(&full_modes, node),
            interface: false,
        });
    }

    let mode_shapes = full_modes
        .iter()
        .map(|mode| nodal_displacements(mode, mesh.n_nodes()))
        .collect();
    let body = ModalBody::new(name, integrals, stiffness, damping, nodes);
    Ok(SolidReduction {
        body,
        mesh,
        frequencies_rad_s: frequencies,
        mode_shapes,
        full_dof: n,
        boundary_dof: n_boundary,
        wrist,
        crown,
    })
}

/// Built-in HEX20 piston, reduced and ready for the engine.
pub fn solid_piston(n_keep: usize, damping_ratio: f64) -> Result<SolidReduction, String> {
    let mesh = crate::fem3d::piston_mesh(&crate::fem3d::PistonMeshSpec::default())?;
    reduce_solid(mesh, 12, n_keep, damping_ratio, "solid_piston")
}

fn boundary_nodes(mesh: &HexMesh) -> Vec<usize> {
    let mut nodes = mesh.node_set("WRIST_PIN").to_vec();
    nodes.extend(mesh.node_set("CROWN").iter().copied());
    nodes.sort_unstable();
    nodes.dedup();
    nodes
}

fn reduced_product(matrix: &SparseMatrix, basis: &[Vec<f64>]) -> DMatrix<f64> {
    let p = basis.len();
    let mut reduced = DMatrix::zeros(p, p);
    let mut image = vec![0.0; matrix.n];
    for column in 0..p {
        matrix.matvec(&basis[column], &mut image);
        for row in 0..=column {
            let value = dot(&basis[row], &image);
            reduced[(row, column)] = value;
            reduced[(column, row)] = value;
        }
    }
    reduced
}

fn integrals_from_mesh(mesh: &HexMesh, modes: &[Vec<f64>]) -> ShapeIntegrals {
    let n_modes = modes.len();
    let quadrature = gauss_points(mesh.element_type);
    let mut particles = Vec::new();
    for connectivity in &mesh.elements {
        for &(point, weight) in &quadrature {
            let (position, det, shape) =
                interpolate_hex(mesh.element_type, connectivity, &mesh.nodes, point);
            if det <= 0.0 {
                continue;
            }
            let dm = mesh.material.density * det * weight;
            let mut phi = DMatrix::zeros(3, n_modes);
            for (mode_index, mode) in modes.iter().enumerate() {
                let mut displacement = Vector3::zeros();
                for (local, &node) in connectivity.iter().enumerate() {
                    displacement.x += shape[local] * mode[node * 3];
                    displacement.y += shape[local] * mode[node * 3 + 1];
                    displacement.z += shape[local] * mode[node * 3 + 2];
                }
                phi[(0, mode_index)] = displacement.x;
                phi[(1, mode_index)] = displacement.y;
                phi[(2, mode_index)] = displacement.z;
            }
            particles.push((dm, position, phi));
        }
    }
    ShapeIntegrals::from_particles(&particles)
}

fn average_position(mesh: &HexMesh, nodes: &[usize]) -> Vector3<f64> {
    let mut sum = Vector3::zeros();
    for &node in nodes {
        sum += mesh.nodes[node];
    }
    sum / nodes.len() as f64
}

fn master_node(
    id: i64,
    position: Vector3<f64>,
    members: &[usize],
    modes: &[Vec<f64>],
    interface: bool,
) -> AttachmentNode {
    let n_modes = modes.len();
    let mut shape = DMatrix::zeros(3, n_modes);
    for (mode_index, mode) in modes.iter().enumerate() {
        let mut sum = Vector3::zeros();
        for &node in members {
            sum.x += mode[node * 3];
            sum.y += mode[node * 3 + 1];
            sum.z += mode[node * 3 + 2];
        }
        sum /= members.len() as f64;
        shape[(0, mode_index)] = sum.x;
        shape[(1, mode_index)] = sum.y;
        shape[(2, mode_index)] = sum.z;
    }
    AttachmentNode {
        id,
        position,
        shape,
        interface,
    }
}

fn nodal_shape(modes: &[Vec<f64>], node: usize) -> DMatrix<f64> {
    let mut shape = DMatrix::zeros(3, modes.len());
    for (mode_index, mode) in modes.iter().enumerate() {
        shape[(0, mode_index)] = mode[node * 3];
        shape[(1, mode_index)] = mode[node * 3 + 1];
        shape[(2, mode_index)] = mode[node * 3 + 2];
    }
    shape
}

fn nodal_displacements(mode: &[f64], n_nodes: usize) -> Vec<Vector3<f64>> {
    (0..n_nodes)
        .map(|node| Vector3::new(mode[node * 3], mode[node * 3 + 1], mode[node * 3 + 2]))
        .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}
/// Classify a free-free piston mode from its nodal displacement.
pub fn describe_mode(mesh: &HexMesh, shape: &[Vector3<f64>]) -> String {
    let crown = mesh.node_set("CROWN");
    let skirt = mesh.node_set("SKIRT");
    let mut crown_axial = 0.0;
    let mut crown_bend = 0.0;
    if !crown.is_empty() {
        let mean = crown.iter().map(|&node| shape[node].y).sum::<f64>() / crown.len() as f64;
        crown_axial = mean.abs();
        crown_bend = crown
            .iter()
            .map(|&node| (shape[node].y - mean).abs())
            .sum::<f64>()
            / crown.len() as f64;
    }
    let mut oval = 0.0;
    let mut lateral = 0.0;
    if !skirt.is_empty() {
        for &node in skirt {
            let point = mesh.nodes[node];
            let radius = point.x.hypot(point.z).max(1.0e-12);
            let radial = (shape[node].x * point.x + shape[node].z * point.z) / radius;
            let angle = point.z.atan2(point.x);
            oval += radial * (2.0 * angle).cos();
            lateral += shape[node].x.abs() + shape[node].z.abs();
        }
        oval = oval.abs() / skirt.len() as f64;
        lateral /= skirt.len() as f64;
    }
    let wrist = mesh.node_set("WRIST_PIN");
    let mut wrist_motion = 0.0;
    if !wrist.is_empty() {
        wrist_motion = wrist
            .iter()
            .map(|&node| shape[node].norm())
            .sum::<f64>()
            / wrist.len() as f64;
    }
    let crown_peak = crown
        .iter()
        .map(|&node| shape[node].norm())
        .fold(0.0_f64, f64::max);
    if oval > 0.02 && oval > 0.25 * lateral.max(1.0e-30) {
        "skirt ovalization".into()
    } else if crown_axial > 0.10 * crown_peak.max(1.0e-30) && crown_axial > 0.25 * crown_bend {
        "axial crown compression".into()
    } else if crown_bend > lateral && crown_bend > wrist_motion {
        "crown bending".into()
    } else if wrist_motion > lateral && wrist_motion > crown_bend {
        "wrist-pin deformation".into()
    } else if lateral > 0.0 {
        "skirt bending".into()
    } else {
        "elastic".into()
    }
}

/// Lowest free-free eigenpairs of the assembled solid, rigid modes included.
pub fn free_free_modes(
    model: &SolidModel,
    count: usize,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
    // A small shift keeps the free-free stiffness factorable. Eigenvalues are
    // returned as ω², with the shift removed.
    subspace_eigen(&model.stiffness, &model.mass, count, 1.0)
}

/// Tip deflection of a cantilever aligned with `+X`, root at the minimum `X`.
pub fn cantilever_tip_deflection(
    model: &SolidModel,
    force: Vector3<f64>,
) -> Result<Vector3<f64>, String> {
    let x_min = model
        .mesh
        .nodes
        .iter()
        .map(|node| node.x)
        .fold(f64::INFINITY, f64::min);
    let x_max = model
        .mesh
        .nodes
        .iter()
        .map(|node| node.x)
        .fold(f64::NEG_INFINITY, f64::max);
    let mut fixed = Vec::new();
    let mut tip = Vec::new();
    for (index, node) in model.mesh.nodes.iter().enumerate() {
        if (node.x - x_min).abs() < 1.0e-9 {
            fixed.extend([index * 3, index * 3 + 1, index * 3 + 2]);
        }
        if (node.x - x_max).abs() < 1.0e-9 {
            tip.push(index);
        }
    }
    if tip.is_empty() {
        return Err("cantilever has no tip nodes".into());
    }
    let mut loads = Vec::new();
    let share = 1.0 / tip.len() as f64;
    for &node in &tip {
        for axis in 0..3 {
            loads.push((node * 3 + axis, force[axis] * share));
        }
    }
    let displacement = model.solve_static(&fixed, &loads)?;
    let mut mean = Vector3::zeros();
    for &node in &tip {
        mean.x += displacement[node * 3];
        mean.y += displacement[node * 3 + 1];
        mean.z += displacement[node * 3 + 2];
    }
    Ok(mean / tip.len() as f64)
}