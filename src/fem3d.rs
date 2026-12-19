//! Three-dimensional solid hexahedra for a Craig-Bampton piston.
//!
//! `HEX8` (`C3D8`) is the 8-node trilinear brick, integrated with 2×2×2 Gauss
//! quadrature. `HEX20` (`C3D20`) is the 20-node serendipity brick, integrated
//! with 3×3×3 quadrature so a thin skirt can bend without the shear locking of
//! a fully integrated linear element. Both use isotropic linear elasticity.
//!
//! The built-in piston is an all-hex solid: an 86 mm bore, a skirt, a crown, an
//! under-crown cavity, and a wrist-pin bore along `Z`. Node sets `CROWN`,
//! `WRIST_PIN`, and `SKIRT` mark the surfaces the reducer and the engine use.
//! Meshes can also be read from a CalculiX / Abaqus `.inp` deck or from the JSON
//! layout written by [`HexMesh::write_json`].

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;

use nalgebra::Vector3;
use serde::{Deserialize, Serialize};

use crate::sparse::{sparse_solve, SparseMatrix};

/// Isotropic solid. `young` is pascals, `density` is kg/m³.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct SolidMaterial {
    #[serde(rename = "E", alias = "young")]
    pub young: f64,
    #[serde(rename = "nu", alias = "poisson")]
    pub poisson: f64,
    #[serde(rename = "rho", alias = "density")]
    pub density: f64,
}

impl SolidMaterial {
    pub fn aluminum() -> Self {
        Self {
            young: 70.0e9,
            poisson: 0.33,
            density: 2700.0,
        }
    }
}

/// Hex element family. Node order follows CalculiX `C3D8` and `C3D20`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HexType {
    Hex8,
    Hex20,
}

impl HexType {
    pub fn nnode(self) -> usize {
        match self {
            Self::Hex8 => 8,
            Self::Hex20 => 20,
        }
    }

    pub fn calculix_name(self) -> &'static str {
        match self {
            Self::Hex8 => "C3D8",
            Self::Hex20 => "C3D20",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_uppercase().as_str() {
            "HEX8" | "C3D8" | "C3D8R" => Some(Self::Hex8),
            "HEX20" | "C3D20" | "C3D20R" => Some(Self::Hex20),
            _ => None,
        }
    }
}

/// Consistent mass keeps the Galerkin matrix. Lumped mass puts the row sum of
/// each translational block on the diagonal; `HEX20` row sums that come out
/// negative are replaced by a positive diagonal scaling that preserves the
/// element mass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MassKind {
    Consistent,
    Lumped,
}

/// Unstructured hex mesh. Element connectivity stores indices into [`Self::nodes`].
#[derive(Clone, Debug)]
pub struct HexMesh {
    pub nodes: Vec<Vector3<f64>>,
    pub node_ids: Vec<i64>,
    pub elements: Vec<Vec<usize>>,
    pub element_ids: Vec<i64>,
    pub element_type: HexType,
    pub node_sets: BTreeMap<String, Vec<usize>>,
    pub material: SolidMaterial,
}

impl HexMesh {
    pub fn n_nodes(&self) -> usize {
        self.nodes.len()
    }

    pub fn n_elements(&self) -> usize {
        self.elements.len()
    }

    pub fn ndof(&self) -> usize {
        self.nodes.len() * 3
    }

    pub fn node_set(&self, name: &str) -> &[usize] {
        self.node_sets
            .get(&name.to_ascii_uppercase())
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Translate every node so the origin is `origin`.
    pub fn translate(&mut self, origin: Vector3<f64>) {
        for node in &mut self.nodes {
            *node -= origin;
        }
    }
}

/// Assembled sparse stiffness and mass.
pub struct SolidModel {
    pub mesh: HexMesh,
    pub stiffness: SparseMatrix,
    pub mass: SparseMatrix,
    pub mass_kind: MassKind,
}

impl SolidModel {
    pub fn assemble(mesh: HexMesh, mass_kind: MassKind) -> Result<Self, String> {
        let n = mesh.ndof();
        let mut stiffness_triplets = Vec::new();
        let mut mass_triplets = Vec::new();
        for (element_index, connectivity) in mesh.elements.iter().enumerate() {
            let (ke, me) = element_matrices(
                mesh.element_type,
                connectivity,
                &mesh.nodes,
                &mesh.material,
            )
            .map_err(|message| format!("element {}: {message}", mesh.element_ids[element_index]))?;
            let ndof = connectivity.len() * 3;
            let mass_block = match mass_kind {
                MassKind::Consistent => me,
                MassKind::Lumped => lump_element_mass(&me, connectivity.len()),
            };
            for a in 0..ndof {
                let ia = global_dof(connectivity, a);
                for b in a..ndof {
                    let ib = global_dof(connectivity, b);
                    // One triangle is enough: the sparse matrix is symmetric.
                    // The element matrix is symmetric, so the stored value is
                    // the average of the two computed triangles.
                    let kval = 0.5 * (ke[a * ndof + b] + ke[b * ndof + a]);
                    let mval = 0.5 * (mass_block[a * ndof + b] + mass_block[b * ndof + a]);
                    if kval != 0.0 {
                        stiffness_triplets.push((ia, ib, kval));
                    }
                    if mval != 0.0 {
                        mass_triplets.push((ia, ib, mval));
                    }
                }
            }
        }
        Ok(Self {
            stiffness: SparseMatrix::from_triplets(n, &stiffness_triplets),
            mass: SparseMatrix::from_triplets(n, &mass_triplets),
            mesh,
            mass_kind,
        })
    }

    /// Total mass and center of mass from the assembled mass matrix.
    pub fn mass_properties(&self) -> (f64, Vector3<f64>) {
        mass_properties(&self.mass, &self.mesh.nodes)
    }

    /// Static displacement with `fixed` degrees of freedom held at zero.
    pub fn solve_static(&self, fixed: &[usize], loads: &[(usize, f64)]) -> Result<Vec<f64>, String> {
        let n = self.mesh.ndof();
        let mut fixed_flag = vec![false; n];
        for &dof in fixed {
            fixed_flag[dof] = true;
        }
        let free: Vec<usize> = (0..n).filter(|&dof| !fixed_flag[dof]).collect();
        let reduced = self.stiffness.principal(&free);
        let mut rhs = vec![0.0; free.len()];
        let mut inverse = vec![usize::MAX; n];
        for (local, &global) in free.iter().enumerate() {
            inverse[global] = local;
        }
        for &(dof, value) in loads {
            if inverse[dof] != usize::MAX {
                rhs[inverse[dof]] += value;
            }
        }
        let free_solution = sparse_solve(&reduced, &rhs)?;
        let mut full = vec![0.0; n];
        for (local, &global) in free.iter().enumerate() {
            full[global] = free_solution[local];
        }
        Ok(full)
    }
}

fn global_dof(connectivity: &[usize], local: usize) -> usize {
    let node = connectivity[local / 3];
    node * 3 + local % 3
}

/// Total mass `tᵀ M t` and the mass center from the first moments.
pub fn mass_properties(mass: &SparseMatrix, nodes: &[Vector3<f64>]) -> (f64, Vector3<f64>) {
    let n = nodes.len();
    let mut translation = vec![0.0; n * 3];
    for node in 0..n {
        translation[node * 3] = 1.0;
    }
    let mut image = vec![0.0; n * 3];
    mass.matvec(&translation, &mut image);
    let total: f64 = image.iter().step_by(3).sum();
    let mut center = Vector3::zeros();
    for axis in 0..3 {
        translation.fill(0.0);
        for node in 0..n {
            translation[node * 3 + axis] = nodes[node][axis];
        }
        mass.matvec(&translation, &mut image);
        // `t_axis · M · x_axis` is the first moment only when the other
        // translation components of the rigid field are zero, which they are.
        let mut moment = 0.0;
        for node in 0..n {
            moment += image[node * 3 + axis];
        }
        center[axis] = moment / total;
    }
    (total, center)
}

fn lump_element_mass(consistent: &[f64], nnode: usize) -> Vec<f64> {
    let ndof = nnode * 3;
    let mut nodal = vec![0.0; nnode];
    for node in 0..nnode {
        let mut sum = 0.0;
        for column in 0..ndof {
            sum += consistent[(node * 3) * ndof + column];
        }
        nodal[node] = sum;
    }
    let total: f64 = nodal.iter().sum();
    if nodal.iter().any(|mass| *mass <= 0.0) {
        let mut diagonal_sum = 0.0;
        for node in 0..nnode {
            diagonal_sum += consistent[(node * 3) * ndof + node * 3].abs();
        }
        for (node, mass) in nodal.iter_mut().enumerate() {
            let diagonal = consistent[(node * 3) * ndof + node * 3].abs();
            *mass = if diagonal_sum > 0.0 {
                total * diagonal / diagonal_sum
            } else {
                total / nnode as f64
            };
        }
    }
    let mut lumped = vec![0.0; ndof * ndof];
    for (node, mass) in nodal.iter().enumerate() {
        for axis in 0..3 {
            let dof = node * 3 + axis;
            lumped[dof * ndof + dof] = *mass;
        }
    }
    lumped
}

fn element_matrices(
    kind: HexType,
    connectivity: &[usize],
    nodes: &[Vector3<f64>],
    material: &SolidMaterial,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let nnode = kind.nnode();
    if connectivity.len() != nnode {
        return Err(format!("expected {nnode} nodes, got {}", connectivity.len()));
    }
    let ndof = nnode * 3;
    let mut coords = vec![Vector3::zeros(); nnode];
    for (local, &node) in connectivity.iter().enumerate() {
        coords[local] = nodes[node];
    }
    let elasticity = elasticity_matrix(material.young, material.poisson);
    let quadrature = gauss_rule(kind);
    let mut stiffness = vec![0.0; ndof * ndof];
    let mut mass = vec![0.0; ndof * ndof];
    let mut shape = vec![0.0; nnode];
    let mut dshape = vec![[0.0; 3]; nnode];
    for (point, weight) in quadrature {
        shape_functions(kind, point, &mut shape, &mut dshape);
        let (jacobian, det) = jacobian(&coords, &dshape)?;
        if det <= 0.0 {
            return Err(format!("non-positive Jacobian {det:.3e}"));
        }
        let inverse = invert3(&jacobian, det);
        let mut cartesian = vec![[0.0; 3]; nnode];
        for node in 0..nnode {
            cartesian[node] = mul_dshape(&dshape[node], &inverse);
        }
        let scale = det * weight;
        // Stiffness Bᵀ D B.
        let mut b = vec![[0.0; 6]; ndof];
        for node in 0..nnode {
            let [dx, dy, dz] = cartesian[node];
            b[node * 3] = [dx, 0.0, 0.0, dy, 0.0, dz];
            b[node * 3 + 1] = [0.0, dy, 0.0, dx, dz, 0.0];
            b[node * 3 + 2] = [0.0, 0.0, dz, 0.0, dy, dx];
        }
        for a in 0..ndof {
            let mut db = [0.0; 6];
            for (i, value) in db.iter_mut().enumerate() {
                for j in 0..6 {
                    *value += elasticity[i][j] * b[a][j];
                }
            }
            for c in 0..ndof {
                let mut value = 0.0;
                for (i, db_i) in db.iter().enumerate() {
                    value += db_i * b[c][i];
                }
                stiffness[a * ndof + c] += value * scale;
            }
        }
        // Consistent mass, same scalar weight on each translational component.
        let mass_scale = material.density * scale;
        for a in 0..nnode {
            for c in 0..nnode {
                let value = shape[a] * shape[c] * mass_scale;
                for axis in 0..3 {
                    let row = a * 3 + axis;
                    let col = c * 3 + axis;
                    mass[row * ndof + col] += value;
                }
            }
        }
    }
    Ok((stiffness, mass))
}

fn elasticity_matrix(young: f64, poisson: f64) -> [[f64; 6]; 6] {
    let lambda = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson));
    let mu = young / (2.0 * (1.0 + poisson));
    let mut d = [[0.0; 6]; 6];
    for i in 0..3 {
        for j in 0..3 {
            d[i][j] = lambda;
        }
        d[i][i] += 2.0 * mu;
        d[i + 3][i + 3] = mu;
    }
    d
}

fn gauss_rule(kind: HexType) -> Vec<([f64; 3], f64)> {
    let (points, weights): (Vec<f64>, Vec<f64>) = match kind {
        HexType::Hex8 => {
            let a = 1.0 / 3.0_f64.sqrt();
            (vec![-a, a], vec![1.0, 1.0])
        }
        HexType::Hex20 => {
            let a = (3.0_f64 / 5.0).sqrt();
            (vec![-a, 0.0, a], vec![5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0])
        }
    };
    let mut rule = Vec::new();
    for (i, &xi) in points.iter().enumerate() {
        for (j, &eta) in points.iter().enumerate() {
            for (k, &zeta) in points.iter().enumerate() {
                rule.push(([xi, eta, zeta], weights[i] * weights[j] * weights[k]));
            }
        }
    }
    rule
}

fn hex_corners() -> [[f64; 3]; 8] {
    [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ]
}

fn hex20_nodes() -> [[f64; 3]; 20] {
    let c = hex_corners();
    [
        c[0],
        c[1],
        c[2],
        c[3],
        c[4],
        c[5],
        c[6],
        c[7],
        [0.0, -1.0, -1.0],
        [1.0, 0.0, -1.0],
        [0.0, 1.0, -1.0],
        [-1.0, 0.0, -1.0],
        [0.0, -1.0, 1.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
        [-1.0, 0.0, 1.0],
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
    ]
}

fn shape_functions(kind: HexType, point: [f64; 3], shape: &mut [f64], dshape: &mut [[f64; 3]]) {
    let [xi, eta, zeta] = point;
    match kind {
        HexType::Hex8 => {
            let corners = hex_corners();
            for node in 0..8 {
                let [x, y, z] = corners[node];
                shape[node] = 0.125 * (1.0 + x * xi) * (1.0 + y * eta) * (1.0 + z * zeta);
                dshape[node][0] = 0.125 * x * (1.0 + y * eta) * (1.0 + z * zeta);
                dshape[node][1] = 0.125 * y * (1.0 + x * xi) * (1.0 + z * zeta);
                dshape[node][2] = 0.125 * z * (1.0 + x * xi) * (1.0 + y * eta);
            }
        }
        HexType::Hex20 => {
            let nodes = hex20_nodes();
            for node in 0..8 {
                let [x, y, z] = nodes[node];
                let sx = 1.0 + x * xi;
                let sy = 1.0 + y * eta;
                let sz = 1.0 + z * zeta;
                let g = x * xi + y * eta + z * zeta - 2.0;
                shape[node] = 0.125 * sx * sy * sz * g;
                dshape[node][0] = 0.125 * x * sy * sz * (g + sx);
                dshape[node][1] = 0.125 * y * sx * sz * (g + sy);
                dshape[node][2] = 0.125 * z * sx * sy * (g + sz);
            }
            for node in 8..20 {
                let [x, y, z] = nodes[node];
                if x == 0.0 {
                    let sy = 1.0 + y * eta;
                    let sz = 1.0 + z * zeta;
                    shape[node] = 0.25 * (1.0 - xi * xi) * sy * sz;
                    dshape[node][0] = 0.25 * (-2.0 * xi) * sy * sz;
                    dshape[node][1] = 0.25 * (1.0 - xi * xi) * y * sz;
                    dshape[node][2] = 0.25 * (1.0 - xi * xi) * sy * z;
                } else if y == 0.0 {
                    let sx = 1.0 + x * xi;
                    let sz = 1.0 + z * zeta;
                    shape[node] = 0.25 * (1.0 - eta * eta) * sx * sz;
                    dshape[node][0] = 0.25 * (1.0 - eta * eta) * x * sz;
                    dshape[node][1] = 0.25 * (-2.0 * eta) * sx * sz;
                    dshape[node][2] = 0.25 * (1.0 - eta * eta) * sx * z;
                } else {
                    let sx = 1.0 + x * xi;
                    let sy = 1.0 + y * eta;
                    shape[node] = 0.25 * (1.0 - zeta * zeta) * sx * sy;
                    dshape[node][0] = 0.25 * (1.0 - zeta * zeta) * x * sy;
                    dshape[node][1] = 0.25 * (1.0 - zeta * zeta) * sx * y;
                    dshape[node][2] = 0.25 * (-2.0 * zeta) * sx * sy;
                }
            }
        }
    }
}

fn jacobian(coords: &[Vector3<f64>], dshape: &[[f64; 3]]) -> Result<([[f64; 3]; 3], f64), String> {
    let mut jac = [[0.0; 3]; 3];
    for (node, point) in coords.iter().enumerate() {
        for i in 0..3 {
            for j in 0..3 {
                jac[i][j] += point[i] * dshape[node][j];
            }
        }
    }
    let det = jac[0][0] * (jac[1][1] * jac[2][2] - jac[1][2] * jac[2][1])
        - jac[0][1] * (jac[1][0] * jac[2][2] - jac[1][2] * jac[2][0])
        + jac[0][2] * (jac[1][0] * jac[2][1] - jac[1][1] * jac[2][0]);
    if !det.is_finite() {
        return Err("Jacobian is not finite".into());
    }
    Ok((jac, det))
}

fn invert3(jac: &[[f64; 3]; 3], det: f64) -> [[f64; 3]; 3] {
    let mut inverse = [[0.0; 3]; 3];
    inverse[0][0] = (jac[1][1] * jac[2][2] - jac[1][2] * jac[2][1]) / det;
    inverse[0][1] = (jac[0][2] * jac[2][1] - jac[0][1] * jac[2][2]) / det;
    inverse[0][2] = (jac[0][1] * jac[1][2] - jac[0][2] * jac[1][1]) / det;
    inverse[1][0] = (jac[1][2] * jac[2][0] - jac[1][0] * jac[2][2]) / det;
    inverse[1][1] = (jac[0][0] * jac[2][2] - jac[0][2] * jac[2][0]) / det;
    inverse[1][2] = (jac[0][2] * jac[1][0] - jac[0][0] * jac[1][2]) / det;
    inverse[2][0] = (jac[1][0] * jac[2][1] - jac[1][1] * jac[2][0]) / det;
    inverse[2][1] = (jac[0][1] * jac[2][0] - jac[0][0] * jac[2][1]) / det;
    inverse[2][2] = (jac[0][0] * jac[1][1] - jac[0][1] * jac[1][0]) / det;
    inverse
}

fn mul_dshape(dshape: &[f64; 3], inverse: &[[f64; 3]; 3]) -> [f64; 3] {
    let mut cartesian = [0.0; 3];
    for (i, value) in cartesian.iter_mut().enumerate() {
        for j in 0..3 {
            *value += dshape[j] * inverse[j][i];
        }
    }
    cartesian
}

/// Evaluate the interpolated displacement and the physical position at a
/// natural point. Used by the reducer when it integrates shape integrals.
pub fn interpolate_hex(
    kind: HexType,
    connectivity: &[usize],
    nodes: &[Vector3<f64>],
    point: [f64; 3],
) -> (Vector3<f64>, f64, Vec<f64>) {
    let nnode = kind.nnode();
    let mut shape = vec![0.0; nnode];
    let mut dshape = vec![[0.0; 3]; nnode];
    shape_functions(kind, point, &mut shape, &mut dshape);
    let mut coords = vec![Vector3::zeros(); nnode];
    for (local, &node) in connectivity.iter().enumerate() {
        coords[local] = nodes[node];
    }
    let (_, det) = jacobian(&coords, &dshape).unwrap_or(([[0.0; 3]; 3], 0.0));
    let mut position = Vector3::zeros();
    for node in 0..nnode {
        position += coords[node] * shape[node];
    }
    (position, det, shape)
}

pub fn gauss_points(kind: HexType) -> Vec<([f64; 3], f64)> {
    gauss_rule(kind)
}

/// Promote a `HEX8` mesh to `HEX20` by inserting a node at every unique edge.
/// Mid-edge nodes stay at the chord midpoint; the caller may project them.
pub fn promote_to_hex20(mesh: &HexMesh) -> HexMesh {
    assert_eq!(mesh.element_type, HexType::Hex8);
    let mut nodes = mesh.nodes.clone();
    let mut node_ids = mesh.node_ids.clone();
    let mut next_id = node_ids.iter().copied().max().unwrap_or(0) + 1;
    let mut edge_node: HashMap<(usize, usize), usize> = HashMap::new();
    let edges = hex8_edges();
    let mut elements = Vec::with_capacity(mesh.elements.len());
    for connectivity in &mesh.elements {
        let mut hex20 = vec![0; 20];
        hex20[..8].copy_from_slice(&connectivity[..8]);
        for (slot, &(a, b)) in edges.iter().enumerate() {
            let key = edge_key(connectivity[a], connectivity[b]);
            let index = if let Some(&existing) = edge_node.get(&key) {
                existing
            } else {
                let midpoint = (mesh.nodes[key.0] + mesh.nodes[key.1]) * 0.5;
                let created = nodes.len();
                nodes.push(midpoint);
                node_ids.push(next_id);
                next_id += 1;
                edge_node.insert(key, created);
                created
            };
            hex20[8 + slot] = index;
        }
        elements.push(hex20);
    }
    let mut node_sets = BTreeMap::new();
    for (name, members) in &mesh.node_sets {
        let mut grown = members.clone();
        // A mid-edge node belongs to the set when both of its edge ends do.
        let member: std::collections::HashSet<usize> = members.iter().copied().collect();
        for (&(a, b), &mid) in &edge_node {
            if member.contains(&a) && member.contains(&b) {
                grown.push(mid);
            }
        }
        grown.sort_unstable();
        grown.dedup();
        node_sets.insert(name.clone(), grown);
    }
    HexMesh {
        nodes,
        node_ids,
        elements,
        element_ids: mesh.element_ids.clone(),
        element_type: HexType::Hex20,
        node_sets,
        material: mesh.material,
    }
}

fn hex8_edges() -> [(usize, usize); 12] {
    [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ]
}

fn edge_key(a: usize, b: usize) -> (usize, usize) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

/// Rectangular brick mesh aligned with the axes. `origin` is the minimum corner.
pub fn brick_mesh(
    origin: Vector3<f64>,
    size: Vector3<f64>,
    divisions: [usize; 3],
    hex20: bool,
    material: SolidMaterial,
) -> HexMesh {
    let [nx, ny, nz] = divisions;
    let mut nodes = Vec::new();
    let mut index = vec![0; (nx + 1) * (ny + 1) * (nz + 1)];
    let stride_y = nx + 1;
    let stride_z = (nx + 1) * (ny + 1);
    for k in 0..=nz {
        for j in 0..=ny {
            for i in 0..=nx {
                let point = Vector3::new(
                    origin.x + size.x * (i as f64) / (nx as f64),
                    origin.y + size.y * (j as f64) / (ny as f64),
                    origin.z + size.z * (k as f64) / (nz as f64),
                );
                index[i + j * stride_y + k * stride_z] = nodes.len();
                nodes.push(point);
            }
        }
    }
    let mut elements = Vec::new();
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let n = |di, dj, dk| index[(i + di) + (j + dj) * stride_y + (k + dk) * stride_z];
                // C3D8 order, z as the element zeta direction.
                elements.push(vec![
                    n(0, 0, 0),
                    n(1, 0, 0),
                    n(1, 1, 0),
                    n(0, 1, 0),
                    n(0, 0, 1),
                    n(1, 0, 1),
                    n(1, 1, 1),
                    n(0, 1, 1),
                ]);
            }
        }
    }
    let node_ids: Vec<i64> = (1..=nodes.len() as i64).collect();
    let element_ids: Vec<i64> = (1..=elements.len() as i64).collect();
    let mesh = HexMesh {
        nodes,
        node_ids,
        elements,
        element_ids,
        element_type: HexType::Hex8,
        node_sets: BTreeMap::new(),
        material,
    };
    if hex20 {
        promote_to_hex20(&mesh)
    } else {
        mesh
    }
}

/// Resolution of the built-in piston. The demo default stays inside a few
/// thousand degrees of freedom so the reduction finishes quickly.
#[derive(Clone, Debug)]
pub struct PistonMeshSpec {
    pub bore: f64,
    pub radial_clearance: f64,
    pub height: f64,
    pub crown_thickness: f64,
    pub skirt_thickness: f64,
    pub pin_radius: f64,
    pub pin_height: f64,
    pub boss_radius: f64,
    pub square_divisions: usize,
    pub radial_divisions: usize,
    pub axial_divisions: usize,
    pub hex20: bool,
    pub material: SolidMaterial,
}

impl Default for PistonMeshSpec {
    fn default() -> Self {
        Self {
            bore: 0.086,
            radial_clearance: 0.0004,
            height: 0.055,
            crown_thickness: 0.008,
            skirt_thickness: 0.0065,
            pin_radius: 0.009,
            pin_height: 0.020,
            boss_radius: 0.017,
            square_divisions: 2,
            radial_divisions: 2,
            axial_divisions: 6,
            hex20: true,
            material: SolidMaterial::aluminum(),
        }
    }
}

/// All-hex piston in the engine frame: cylinder axis `+Y`, wrist pin along `+Z`,
/// crown at the maximum `Y`. The returned mesh is not yet shifted to the center of mass.
pub fn piston_mesh(spec: &PistonMeshSpec) -> Result<HexMesh, String> {
    let radius = 0.5 * spec.bore - spec.radial_clearance;
    let stations = axial_stations(spec);
    let slice = butterfly_slice(
        spec.square_divisions,
        spec.radial_divisions,
        radius,
    );
    let n_slice = slice.points.len();
    let mut nodes = Vec::new();
    for &y in &stations {
        for &(x, z) in &slice.points {
            nodes.push(Vector3::new(x, y, z));
        }
    }
    let mut elements = Vec::new();
    for layer in 0..stations.len() - 1 {
        for quad in &slice.quads {
            let b = |corner: usize| layer * n_slice + quad[corner];
            let t = |corner: usize| (layer + 1) * n_slice + quad[corner];
            let mut hex = vec![b(0), b(1), b(2), b(3), t(0), t(1), t(2), t(3)];
            orient_hex8(&nodes, &mut hex);
            elements.push(hex);
        }
    }
    // Drop cavity and pin-bore elements, then compact unused nodes.
    let crown_bottom = spec.height - spec.crown_thickness;
    let inner = radius - spec.skirt_thickness;
    let mut kept = Vec::new();
    let mut bore_touch = vec![false; nodes.len()];
    for connectivity in elements {
        let mut centroid = Vector3::zeros();
        for &node in &connectivity {
            centroid += nodes[node];
        }
        centroid /= 8.0;
        let radial = centroid.x.hypot(centroid.z);
        let pin_radial = centroid.x.hypot(centroid.y - spec.pin_height);
        let in_bore = pin_radial < spec.pin_radius && centroid.z.abs() < radius;
        let in_boss = pin_radial < spec.boss_radius;
        let in_cavity = radial < inner && centroid.y < crown_bottom && !in_boss;
        if in_bore {
            for &node in &connectivity {
                bore_touch[node] = true;
            }
        } else if !in_cavity {
            kept.push(connectivity);
        }
    }
    if kept.is_empty() {
        return Err("piston mesh retained no elements".into());
    }
    let (mut nodes, elements, bore_touch) = compact_nodes(nodes, kept, bore_touch);
    project_piston_nodes(&mut nodes, spec, radius, &bore_touch);
    let mut mesh = HexMesh {
        node_ids: (1..=nodes.len() as i64).collect(),
        element_ids: (1..=elements.len() as i64).collect(),
        nodes,
        elements,
        element_type: HexType::Hex8,
        node_sets: BTreeMap::new(),
        material: spec.material,
    };
    tag_piston_sets(&mut mesh, spec, radius);
    if spec.hex20 {
        mesh = promote_to_hex20(&mesh);
        tag_piston_sets(&mut mesh, spec, radius);
    }
    // Reject inverted elements after projection.
    for (index, connectivity) in mesh.elements.iter().enumerate() {
        element_matrices(mesh.element_type, connectivity, &mesh.nodes, &mesh.material)
            .map_err(|message| format!("piston element {}: {message}", index + 1))?;
    }
    Ok(mesh)
}

fn axial_stations(spec: &PistonMeshSpec) -> Vec<f64> {
    let mut stations = Vec::new();
    for i in 0..=spec.axial_divisions {
        stations.push(spec.height * (i as f64) / (spec.axial_divisions as f64));
    }
    for extra in [
        spec.pin_height - spec.pin_radius,
        spec.pin_height,
        spec.pin_height + spec.pin_radius,
        spec.height - spec.crown_thickness,
    ] {
        if extra > 1.0e-6 && extra < spec.height - 1.0e-6 {
            stations.push(extra);
        }
    }
    stations.sort_by(|a, b| a.partial_cmp(b).unwrap());
    stations.dedup_by(|a, b| (*a - *b).abs() < 1.0e-9);
    stations
}

struct Slice {
    points: Vec<(f64, f64)>,
    quads: Vec<[usize; 4]>,
}

fn butterfly_slice(ns: usize, nr: usize, radius: f64) -> Slice {
    let ns = ns.max(1);
    let nr = nr.max(1);
    let half = 0.45 * radius;
    let mut points = Vec::new();
    let mut index = HashMap::new();
    let mut add = |points: &mut Vec<(f64, f64)>, x: f64, z: f64| {
        let key = ((x * 1.0e9).round() as i64, (z * 1.0e9).round() as i64);
        if let Some(&existing) = index.get(&key) {
            existing
        } else {
            let created = points.len();
            points.push((x, z));
            index.insert(key, created);
            created
        }
    };
    // Center square, ns × ns quads.
    let mut center = vec![vec![0; ns + 1]; ns + 1];
    for (j, row) in center.iter_mut().enumerate() {
        for (i, slot) in row.iter_mut().enumerate() {
            let x = -half + 2.0 * half * (i as f64) / (ns as f64);
            let z = -half + 2.0 * half * (j as f64) / (ns as f64);
            *slot = add(&mut points, x, z);
        }
    }
    let mut quads = Vec::new();
    for j in 0..ns {
        for i in 0..ns {
            quads.push([
                center[j][i],
                center[j][i + 1],
                center[j + 1][i + 1],
                center[j + 1][i],
            ]);
        }
    }
    // Four outer blocks. Side s walks the square edge; layer k walks to the circle.
    // Corner angles of the square, counter-clockwise from (+half, -half) wait:
    // square corners in order around the boundary starting at angle -pi/4 side.
    let sides = [
        // +X face, z from -half to +half, angle from -pi/4 to pi/4
        (0usize, -0.25 * std::f64::consts::PI, 0.25 * std::f64::consts::PI),
        // +Z face, angle pi/4 to 3pi/4
        (1, 0.25 * std::f64::consts::PI, 0.75 * std::f64::consts::PI),
        // -X face, angle 3pi/4 to 5pi/4
        (2, 0.75 * std::f64::consts::PI, 1.25 * std::f64::consts::PI),
        // -Z face, angle 5pi/4 to 7pi/4
        (3, 1.25 * std::f64::consts::PI, 1.75 * std::f64::consts::PI),
    ];
    for (side, angle0, angle1) in sides {
        let mut grid = vec![vec![0; ns + 1]; nr + 1];
        for (k, row) in grid.iter_mut().enumerate() {
            let blend = (k as f64) / (nr as f64);
            for (s, slot) in row.iter_mut().enumerate() {
                let t = (s as f64) / (ns as f64);
                let (sx, sz) = square_edge(side, t, half);
                let angle = angle0 + (angle1 - angle0) * t;
                let cx = radius * angle.cos();
                let cz = radius * angle.sin();
                let x = sx + (cx - sx) * blend;
                let z = sz + (cz - sz) * blend;
                *slot = add(&mut points, x, z);
            }
        }
        for k in 0..nr {
            for s in 0..ns {
                quads.push([grid[k][s], grid[k][s + 1], grid[k + 1][s + 1], grid[k + 1][s]]);
            }
        }
    }
    Slice { points, quads }
}

fn orient_hex8(nodes: &[Vector3<f64>], hex: &mut [usize]) {
    let p0 = nodes[hex[0]];
    let e1 = nodes[hex[1]] - p0;
    let e2 = nodes[hex[3]] - p0;
    let e3 = nodes[hex[4]] - p0;
    if e1.dot(&e2.cross(&e3)) < 0.0 {
        hex.swap(1, 3);
        hex.swap(5, 7);
    }
}

fn square_edge(side: usize, t: f64, half: f64) -> (f64, f64) {
    match side {
        0 => (half, -half + 2.0 * half * t),
        1 => (half - 2.0 * half * t, half),
        2 => (-half, half - 2.0 * half * t),
        _ => (-half + 2.0 * half * t, -half),
    }
}

fn compact_nodes(
    nodes: Vec<Vector3<f64>>,
    elements: Vec<Vec<usize>>,
    bore_touch: Vec<bool>,
) -> (Vec<Vector3<f64>>, Vec<Vec<usize>>, Vec<bool>) {
    let mut used = vec![false; nodes.len()];
    for connectivity in &elements {
        for &node in connectivity {
            used[node] = true;
        }
    }
    let mut map = vec![usize::MAX; nodes.len()];
    let mut compacted = Vec::new();
    let mut compacted_bore = Vec::new();
    for (index, node) in nodes.into_iter().enumerate() {
        if used[index] {
            map[index] = compacted.len();
            compacted.push(node);
            compacted_bore.push(bore_touch[index]);
        }
    }
    let remapped = elements
        .into_iter()
        .map(|connectivity| connectivity.into_iter().map(|node| map[node]).collect())
        .collect();
    (compacted, remapped, compacted_bore)
}

fn project_piston_nodes(
    nodes: &mut [Vector3<f64>],
    spec: &PistonMeshSpec,
    radius: f64,
    bore_touch: &[bool],
) {
    for (index, node) in nodes.iter_mut().enumerate() {
        let radial = node.x.hypot(node.z);
        if radial > 0.98 * radius && radial > 1.0e-12 {
            let scale = radius / radial;
            node.x *= scale;
            node.z *= scale;
        }
        if !bore_touch[index] {
            continue;
        }
        let pin_radial = node.x.hypot(node.y - spec.pin_height);
        if pin_radial > 1.0e-12 {
            let scale = spec.pin_radius / pin_radial;
            node.x *= scale;
            node.y = spec.pin_height + (node.y - spec.pin_height) * scale;
        }
    }
}

fn tag_piston_sets(mesh: &mut HexMesh, spec: &PistonMeshSpec, radius: f64) {
    let mut crown = Vec::new();
    let mut wrist = Vec::new();
    let mut skirt = Vec::new();
    let y_top = mesh
        .nodes
        .iter()
        .map(|node| node.y)
        .fold(f64::NEG_INFINITY, f64::max);
    for (index, node) in mesh.nodes.iter().enumerate() {
        if (node.y - y_top).abs() < 1.0e-6 {
            crown.push(index);
        }
        let pin_radial = node.x.hypot(node.y - spec.pin_height);
        if (pin_radial - spec.pin_radius).abs() < 0.15 * spec.pin_radius
            && node.z.abs() < radius - 0.2 * spec.skirt_thickness
        {
            wrist.push(index);
        }
        let radial = node.x.hypot(node.z);
        if (radial - radius).abs() < 1.0e-5 && node.y < spec.height - 0.5 * spec.crown_thickness {
            skirt.push(index);
        }
    }
    mesh.node_sets.insert("CROWN".into(), crown);
    mesh.node_sets.insert("WRIST_PIN".into(), wrist);
    mesh.node_sets.insert("SKIRT".into(), skirt);
}

/// Write a CalculiX deck. Coordinates and material are SI, as in the rest of the crate.
pub fn write_inp(mesh: &HexMesh, path: &Path) -> std::io::Result<()> {
    let mut text = String::new();
    text.push_str("*HEADING\nmbd-core hex mesh\n");
    text.push_str("*NODE\n");
    for (id, node) in mesh.node_ids.iter().zip(mesh.nodes.iter()) {
        text.push_str(&format!(
            "{id}, {:.16e}, {:.16e}, {:.16e}\n",
            node.x, node.y, node.z
        ));
    }
    text.push_str(&format!(
        "*ELEMENT, TYPE={}, ELSET=EALL\n",
        mesh.element_type.calculix_name()
    ));
    for (id, connectivity) in mesh.element_ids.iter().zip(mesh.elements.iter()) {
        let ids: Vec<String> = connectivity
            .iter()
            .map(|&node| mesh.node_ids[node].to_string())
            .collect();
        if ids.len() <= 10 {
            text.push_str(&format!("{id}, {}\n", ids.join(", ")));
        } else {
            text.push_str(&format!("{id}, {},\n", ids[..10].join(", ")));
            text.push_str(&format!("{}\n", ids[10..].join(", ")));
        }
    }
    for (name, members) in &mesh.node_sets {
        text.push_str(&format!("*NSET, NSET={name}\n"));
        let ids: Vec<String> = members
            .iter()
            .map(|&node| mesh.node_ids[node].to_string())
            .collect();
        for chunk in ids.chunks(8) {
            text.push_str(&chunk.join(", "));
            text.push('\n');
        }
    }
    text.push_str("*MATERIAL, NAME=SOLID\n*ELASTIC\n");
    text.push_str(&format!(
        "{:.16e}, {:.16e}\n",
        mesh.material.young, mesh.material.poisson
    ));
    text.push_str("*DENSITY\n");
    text.push_str(&format!("{:.16e}\n", mesh.material.density));
    text.push_str("*SOLID SECTION, ELSET=EALL, MATERIAL=SOLID\n");
    fs::write(path, text)
}

/// Read `*NODE`, `*ELEMENT` (`C3D8` / `C3D20`, continuation lines allowed),
/// `*NSET`, and optional `*ELASTIC` / `*DENSITY`.
pub fn read_inp(path: &Path) -> Result<HexMesh, String> {
    let text = fs::read_to_string(path).map_err(|err| err.to_string())?;
    parse_inp(&text)
}

pub fn parse_inp(text: &str) -> Result<HexMesh, String> {
    let mut nodes_raw: Vec<(i64, Vector3<f64>)> = Vec::new();
    let mut elements_raw: Vec<(i64, HexType, Vec<i64>)> = Vec::new();
    let mut material = SolidMaterial::aluminum();
    let mut mode = InpMode::None;
    let mut pending: Vec<i64> = Vec::new();
    let mut element_type = HexType::Hex8;
    let mut material_line = MaterialLine::None;

    let flush_element = |pending: &mut Vec<i64>,
                         elements_raw: &mut Vec<(i64, HexType, Vec<i64>)>,
                         element_type: HexType|
     -> Result<(), String> {
        if pending.is_empty() {
            return Ok(());
        }
        let need = 1 + element_type.nnode();
        if pending.len() != need {
            return Err(format!(
                "element record has {} integers, expected {need}",
                pending.len()
            ));
        }
        let id = pending[0];
        let nodes = pending[1..].to_vec();
        elements_raw.push((id, element_type, nodes));
        pending.clear();
        Ok(())
    };

    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with("**") {
            continue;
        }
        if line.starts_with('*') {
            flush_element(&mut pending, &mut elements_raw, element_type)?;
            let upper = line.to_ascii_uppercase();
            material_line = MaterialLine::None;
            if upper.starts_with("*NODE") {
                mode = InpMode::Node;
            } else if upper.starts_with("*ELEMENT") {
                mode = InpMode::Element;
                element_type = keyword_value(&upper, "TYPE")
                    .and_then(|name| HexType::parse(&name))
                    .ok_or_else(|| format!("unsupported element keyword {line}"))?;
            } else if upper.starts_with("*ELASTIC") {
                mode = InpMode::Material;
                material_line = MaterialLine::Elastic;
            } else if upper.starts_with("*DENSITY") {
                mode = InpMode::Material;
                material_line = MaterialLine::Density;
            } else {
                mode = InpMode::None;
            }
            continue;
        }
        match mode {
            InpMode::Node => {
                let parts = split_numbers(line);
                if parts.len() < 4 {
                    return Err(format!("node line needs id and three coordinates: {line}"));
                }
                nodes_raw.push((
                    parts[0] as i64,
                    Vector3::new(parts[1], parts[2], parts[3]),
                ));
            }
            InpMode::Element => {
                pending.extend(split_integers(line));
                let need = 1 + element_type.nnode();
                if pending.len() >= need {
                    flush_element(&mut pending, &mut elements_raw, element_type)?;
                }
            }
            InpMode::Material => {
                let parts = split_numbers(line);
                match material_line {
                    MaterialLine::Elastic if parts.len() >= 2 => {
                        material.young = parts[0];
                        material.poisson = parts[1];
                    }
                    MaterialLine::Density if !parts.is_empty() => {
                        material.density = parts[0];
                    }
                    _ => {}
                }
                mode = InpMode::None;
            }
            InpMode::None => {}
        }
    }
    flush_element(&mut pending, &mut elements_raw, element_type)?;
    if nodes_raw.is_empty() || elements_raw.is_empty() {
        return Err("deck has no nodes or no elements".into());
    }
    let kind = elements_raw[0].1;
    if elements_raw.iter().any(|element| element.1 != kind) {
        return Err("mixed hex types are not supported".into());
    }
    let mut id_of = HashMap::new();
    let mut nodes = Vec::new();
    let mut node_ids = Vec::new();
    for (id, point) in nodes_raw {
        id_of.insert(id, nodes.len());
        node_ids.push(id);
        nodes.push(point);
    }
    let mut elements = Vec::new();
    let mut element_ids = Vec::new();
    for (id, _, connectivity) in elements_raw {
        let mut mapped = Vec::with_capacity(connectivity.len());
        for node_id in connectivity {
            let index = *id_of
                .get(&node_id)
                .ok_or_else(|| format!("element {id} references missing node {node_id}"))?;
            mapped.push(index);
        }
        element_ids.push(id);
        elements.push(mapped);
    }
    let node_sets = parse_nsets(text, &id_of)?;
    Ok(HexMesh {
        nodes,
        node_ids,
        elements,
        element_ids,
        element_type: kind,
        node_sets,
        material,
    })
}

fn parse_nsets(text: &str, id_of: &HashMap<i64, usize>) -> Result<BTreeMap<String, Vec<usize>>, String> {
    let mut sets: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut mode = false;
    let mut name = String::new();
    let mut generate = false;
    let mut pending = Vec::new();
    let flush = |pending: &mut Vec<i64>,
                 sets: &mut BTreeMap<String, Vec<usize>>,
                 name: &str,
                 generate: bool,
                 id_of: &HashMap<i64, usize>|
     -> Result<(), String> {
        if !mode_name_ready(name) {
            pending.clear();
            return Ok(());
        }
        let ids = if generate {
            expand_generate(pending)?
        } else {
            pending.clone()
        };
        let entry = sets.entry(name.to_string()).or_default();
        for id in ids {
            let index = *id_of
                .get(&id)
                .ok_or_else(|| format!("node set {name} references missing node {id}"))?;
            entry.push(index);
        }
        pending.clear();
        Ok(())
    };
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with("**") {
            continue;
        }
        if line.starts_with('*') {
            if mode {
                flush(&mut pending, &mut sets, &name, generate, id_of)?;
            }
            let upper = line.to_ascii_uppercase();
            mode = upper.starts_with("*NSET");
            if mode {
                name = keyword_value(&upper, "NSET").unwrap_or_else(|| "NSET".into());
                generate = upper.contains("GENERATE");
            }
            continue;
        }
        if mode {
            pending.extend(split_integers(line));
        }
    }
    if mode {
        flush(&mut pending, &mut sets, &name, generate, id_of)?;
    }
    for members in sets.values_mut() {
        members.sort_unstable();
        members.dedup();
    }
    Ok(sets)
}

fn mode_name_ready(name: &str) -> bool {
    !name.is_empty()
}

fn expand_generate(values: &[i64]) -> Result<Vec<i64>, String> {
    if values.len() % 3 != 0 {
        return Err("GENERATE node set needs triples of start, end, step".into());
    }
    let mut ids = Vec::new();
    for triple in values.chunks(3) {
        let (start, end, step) = (triple[0], triple[1], triple[2]);
        if step == 0 {
            return Err("GENERATE step is zero".into());
        }
        let mut id = start;
        if step > 0 {
            while id <= end {
                ids.push(id);
                id += step;
            }
        } else {
            while id >= end {
                ids.push(id);
                id += step;
            }
        }
    }
    Ok(ids)
}

#[derive(Clone, Copy)]
enum InpMode {
    None,
    Node,
    Element,
    Material,
}

#[derive(Clone, Copy)]
enum MaterialLine {
    None,
    Elastic,
    Density,
}

fn keyword_value(line: &str, key: &str) -> Option<String> {
    for part in line.split(',') {
        let part = part.trim().trim_start_matches('*');
        if let Some(value) = part.strip_prefix(&format!("{key}=")) {
            return Some(value.trim().to_string());
        }
        if let Some(value) = part.strip_prefix(&format!("{key} =")) {
            return Some(value.trim().to_string());
        }
    }
    None
}

fn split_numbers(line: &str) -> Vec<f64> {
    line.split(|c: char| c == ',' || c.is_whitespace())
        .filter(|token| !token.is_empty())
        .filter_map(|token| token.parse().ok())
        .collect()
}

fn split_integers(line: &str) -> Vec<i64> {
    line.split(|c: char| c == ',' || c.is_whitespace())
        .filter(|token| !token.is_empty())
        .filter_map(|token| token.parse().ok())
        .collect()
}

#[derive(Serialize, Deserialize)]
struct JsonNode {
    id: i64,
    x: f64,
    y: f64,
    z: f64,
}

#[derive(Serialize, Deserialize)]
struct JsonElement {
    id: i64,
    nodes: Vec<i64>,
}

#[derive(Serialize, Deserialize)]
struct JsonMesh {
    element_type: String,
    nodes: Vec<JsonNode>,
    elements: Vec<JsonElement>,
    node_sets: BTreeMap<String, Vec<i64>>,
    material: SolidMaterial,
}

/// Write the JSON mesh used by the piston mesher and by [`read_json`].
pub fn write_json(mesh: &HexMesh, path: &Path) -> Result<(), String> {
    let document = JsonMesh {
        element_type: match mesh.element_type {
            HexType::Hex8 => "HEX8".into(),
            HexType::Hex20 => "HEX20".into(),
        },
        nodes: mesh
            .node_ids
            .iter()
            .zip(mesh.nodes.iter())
            .map(|(id, node)| JsonNode {
                id: *id,
                x: node.x,
                y: node.y,
                z: node.z,
            })
            .collect(),
        elements: mesh
            .element_ids
            .iter()
            .zip(mesh.elements.iter())
            .map(|(id, connectivity)| JsonElement {
                id: *id,
                nodes: connectivity.iter().map(|&node| mesh.node_ids[node]).collect(),
            })
            .collect(),
        node_sets: mesh
            .node_sets
            .iter()
            .map(|(name, members)| {
                (
                    name.clone(),
                    members.iter().map(|&node| mesh.node_ids[node]).collect(),
                )
            })
            .collect(),
        material: mesh.material,
    };
    let text = serde_json::to_string_pretty(&document).map_err(|err| err.to_string())?;
    fs::write(path, text).map_err(|err| err.to_string())
}

/// Read a JSON mesh. `element_type` is `HEX8` or `HEX20`.
pub fn read_json(path: &Path) -> Result<HexMesh, String> {
    let text = fs::read_to_string(path).map_err(|err| err.to_string())?;
    parse_json(&text)
}

pub fn parse_json(text: &str) -> Result<HexMesh, String> {
    let document: JsonMesh = serde_json::from_str(text).map_err(|err| err.to_string())?;
    let kind = HexType::parse(&document.element_type)
        .ok_or_else(|| format!("unknown element type {}", document.element_type))?;
    let mut id_of = HashMap::new();
    let mut nodes = Vec::new();
    let mut node_ids = Vec::new();
    for node in document.nodes {
        id_of.insert(node.id, nodes.len());
        node_ids.push(node.id);
        nodes.push(Vector3::new(node.x, node.y, node.z));
    }
    let mut elements = Vec::new();
    let mut element_ids = Vec::new();
    for element in document.elements {
        if element.nodes.len() != kind.nnode() {
            return Err(format!(
                "element {} has {} nodes",
                element.id,
                element.nodes.len()
            ));
        }
        let mut mapped = Vec::new();
        for id in element.nodes {
            mapped.push(
                *id_of
                    .get(&id)
                    .ok_or_else(|| format!("element {} references missing node {id}", element.id))?,
            );
        }
        element_ids.push(element.id);
        elements.push(mapped);
    }
    let mut node_sets = BTreeMap::new();
    for (name, ids) in document.node_sets {
        let mut members = Vec::new();
        for id in ids {
            members.push(
                *id_of
                    .get(&id)
                    .ok_or_else(|| format!("node set {name} references missing node {id}"))?,
            );
        }
        node_sets.insert(name.to_ascii_uppercase(), members);
    }
    Ok(HexMesh {
        nodes,
        node_ids,
        elements,
        element_ids,
        element_type: kind,
        node_sets,
        material: document.material,
    })
}

/// Boundary quads of the corner mesh, for a surface plot. `HEX20` faces keep
/// the four corner nodes.
pub fn surface_quads(mesh: &HexMesh) -> Vec<[usize; 4]> {
    let faces = [
        [0, 1, 2, 3],
        [4, 7, 6, 5],
        [0, 4, 5, 1],
        [1, 5, 6, 2],
        [2, 6, 7, 3],
        [3, 7, 4, 0],
    ];
    let mut counts: HashMap<[usize; 4], ([usize; 4], usize)> = HashMap::new();
    for connectivity in &mesh.elements {
        for face in faces {
            let quad = [
                connectivity[face[0]],
                connectivity[face[1]],
                connectivity[face[2]],
                connectivity[face[3]],
            ];
            let mut key = quad;
            key.sort_unstable();
            counts
                .entry(key)
                .and_modify(|entry| entry.1 += 1)
                .or_insert((quad, 1));
        }
    }
    counts
        .into_values()
        .filter(|(_, count)| *count == 1)
        .map(|(quad, _)| quad)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex8_and_hex20_recover_the_volume_of_a_cube() {
        for hex20 in [false, true] {
            let mesh = brick_mesh(
                Vector3::zeros(),
                Vector3::new(0.2, 0.1, 0.05),
                [2, 1, 1],
                hex20,
                SolidMaterial::aluminum(),
            );
            let model = SolidModel::assemble(mesh, MassKind::Consistent).unwrap();
            let (mass, center) = model.mass_properties();
            let expected = 2700.0 * 0.2 * 0.1 * 0.05;
            assert!((mass - expected).abs() / expected < 1e-9, "mass {mass}");
            assert!((center.x - 0.1).abs() < 1e-9, "cx {}", center.x);
            assert!((center.y - 0.05).abs() < 1e-9, "cy {}", center.y);
            assert!((center.z - 0.025).abs() < 1e-9, "cz {}", center.z);
            let lumped = SolidModel::assemble(model.mesh.clone(), MassKind::Lumped).unwrap();
            let (lumped_mass, lumped_center) = lumped.mass_properties();
            assert!((lumped_mass - expected).abs() / expected < 1e-9);
            assert!((lumped_center - center).norm() < 1e-9);
        }
    }

    #[test]
    fn piston_mesh_builds_for_hex8_and_hex20() {
        for hex20 in [false, true] {
            let spec = PistonMeshSpec {
                hex20,
                ..PistonMeshSpec::default()
            };
            let mesh = piston_mesh(&spec).unwrap_or_else(|err| panic!("hex20={hex20}: {err}"));
            let model = SolidModel::assemble(mesh, MassKind::Consistent).unwrap();
            let (mass, _center) = model.mass_properties();
            assert!(mass > 0.15 && mass < 0.6, "mass {mass}");
            assert!(!model.mesh.node_set("CROWN").is_empty());
            assert!(!model.mesh.node_set("WRIST_PIN").is_empty());
        }
    }
}
