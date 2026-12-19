//! Sparse symmetric matrices and the solves used by the 3D solid reducer.
//!
//! Assembly scatters element blocks into triplets. The compressed matrix stores
//! the upper triangle, which is enough for `y = A x`, a sparse Cholesky factor,
//! and a subspace iteration for the lowest modes of `K φ = ω² M φ`.

/// Upper-triangle compressed sparse row matrix. Diagonal entries are stored.
#[derive(Clone, Debug)]
pub struct SparseMatrix {
    pub n: usize,
    /// Row pointers, length `n + 1`.
    pub row_ptr: Vec<usize>,
    /// Column indices, ascending within each row, columns `>= row`.
    pub cols: Vec<usize>,
    pub values: Vec<f64>,
}

impl SparseMatrix {
    pub fn zeros(n: usize) -> Self {
        Self {
            n,
            row_ptr: vec![0; n + 1],
            cols: Vec::new(),
            values: Vec::new(),
        }
    }

    /// Build from `(row, col, value)` triplets. Both triangles may be supplied;
    /// only `col >= row` is kept, and duplicates are summed.
    pub fn from_triplets(n: usize, triplets: &[(usize, usize, f64)]) -> Self {
        let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        for &(i, j, value) in triplets {
            if value == 0.0 {
                continue;
            }
            let (r, c) = if i <= j { (i, j) } else { (j, i) };
            rows[r].push((c, value));
        }
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut cols = Vec::new();
        let mut values = Vec::new();
        row_ptr.push(0);
        for row in &mut rows {
            row.sort_by_key(|entry| entry.0);
            let mut cursor = 0;
            while cursor < row.len() {
                let col = row[cursor].0;
                let mut sum = 0.0;
                while cursor < row.len() && row[cursor].0 == col {
                    sum += row[cursor].1;
                    cursor += 1;
                }
                if sum != 0.0 {
                    cols.push(col);
                    values.push(sum);
                }
            }
            row_ptr.push(cols.len());
        }
        Self {
            n,
            row_ptr,
            cols,
            values,
        }
    }

    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    pub fn get(&self, row: usize, col: usize) -> f64 {
        let (r, c) = if row <= col { (row, col) } else { (col, row) };
        let start = self.row_ptr[r];
        let end = self.row_ptr[r + 1];
        match self.cols[start..end].binary_search(&c) {
            Ok(offset) => self.values[start + offset],
            Err(_) => 0.0,
        }
    }

    pub fn matvec(&self, x: &[f64], y: &mut [f64]) {
        y.fill(0.0);
        for row in 0..self.n {
            let mut sum = 0.0;
            for cursor in self.row_ptr[row]..self.row_ptr[row + 1] {
                let col = self.cols[cursor];
                let value = self.values[cursor];
                sum += value * x[col];
                if col != row {
                    y[col] += value * x[row];
                }
            }
            y[row] += sum;
        }
    }

    pub fn diagonal(&self) -> Vec<f64> {
        (0..self.n).map(|i| self.get(i, i)).collect()
    }

    /// Principal submatrix on `indices`, returned in the same order.
    pub fn principal(&self, indices: &[usize]) -> Self {
        let mut triplets = Vec::new();
        for (local_a, &global_a) in indices.iter().enumerate() {
            for (local_b, &global_b) in indices.iter().enumerate().skip(local_a) {
                let value = self.get(global_a, global_b);
                if value != 0.0 {
                    triplets.push((local_a, local_b, value));
                }
            }
        }
        Self::from_triplets(indices.len(), &triplets)
    }

    pub fn to_dense(&self) -> nalgebra::DMatrix<f64> {
        let mut dense = nalgebra::DMatrix::zeros(self.n, self.n);
        for row in 0..self.n {
            for cursor in self.row_ptr[row]..self.row_ptr[row + 1] {
                let col = self.cols[cursor];
                let value = self.values[cursor];
                dense[(row, col)] = value;
                dense[(col, row)] = value;
            }
        }
        dense
    }

    /// `self + scale * other`. Both matrices must be the same size.
    pub fn add_scaled(&self, other: &Self, scale: f64) -> Self {
        let mut triplets = Vec::with_capacity(self.nnz() + other.nnz());
        for row in 0..self.n {
            for cursor in self.row_ptr[row]..self.row_ptr[row + 1] {
                triplets.push((row, self.cols[cursor], self.values[cursor]));
            }
            for cursor in other.row_ptr[row]..other.row_ptr[row + 1] {
                triplets.push((row, other.cols[cursor], scale * other.values[cursor]));
            }
        }
        Self::from_triplets(self.n, &triplets)
    }
}

/// Sparse Cholesky factor `A = L Lᵀ` after a reverse Cuthill–McKee permutation.
pub struct SparseCholesky {
    n: usize,
    /// `perm[new] = old`.
    perm: Vec<usize>,
    /// Lower factor in the permuted ordering, CSC.
    col_ptr: Vec<usize>,
    rows: Vec<usize>,
    values: Vec<f64>,
}

impl SparseCholesky {
    pub fn factor(matrix: &SparseMatrix) -> Result<Self, String> {
        let n = matrix.n;
        let perm = reverse_cuthill_mckee(matrix);
        let mut inverse = vec![0; n];
        for (new, &old) in perm.iter().enumerate() {
            inverse[old] = new;
        }
        // Lower triangle of the permuted matrix, as adjacency plus values.
        let mut lower: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        for old_row in 0..n {
            for cursor in matrix.row_ptr[old_row]..matrix.row_ptr[old_row + 1] {
                let old_col = matrix.cols[cursor];
                let value = matrix.values[cursor];
                let a = inverse[old_row];
                let b = inverse[old_col];
                let (row, col) = if a >= b { (a, b) } else { (b, a) };
                lower[col].push((row, value));
            }
        }
        for column in &mut lower {
            column.sort_by_key(|entry| entry.0);
            column.dedup_by(|a, b| {
                if a.0 == b.0 {
                    b.1 += a.1;
                    true
                } else {
                    false
                }
            });
        }

        // Dynamic left-looking factorization. Each factor column is a sorted
        // list of (row, value) with row >= column.
        let mut factor: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        // For each column, the later columns that need it: built as we go by
        // scanning previous columns' off-diagonal pattern.
        let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); n];

        for j in 0..n {
            let mut column: Vec<(usize, f64)> = lower[j].clone();
            // Left-looking updates from columns k < j that have L[j, k] != 0.
            let sources = dependents[j].clone();
            for k in sources {
                let ljk = column_value(&factor[k], j);
                if ljk == 0.0 {
                    continue;
                }
                for &(row, lik) in &factor[k] {
                    if row < j {
                        continue;
                    }
                    add_entry(&mut column, row, -lik * ljk);
                }
            }
            let diag = column_value(&column, j);
            if diag <= 0.0 || !diag.is_finite() {
                return Err(format!(
                    "sparse Cholesky failed at pivot {j}: diagonal {diag:.3e}"
                ));
            }
            let pivot = diag.sqrt();
            for entry in &mut column {
                if entry.0 == j {
                    entry.1 = pivot;
                } else {
                    entry.1 /= pivot;
                }
            }
            column.retain(|entry| entry.1 != 0.0 && entry.0 >= j);
            for &(row, _) in &column {
                if row > j {
                    dependents[row].push(j);
                }
            }
            factor[j] = column;
        }

        let mut col_ptr = Vec::with_capacity(n + 1);
        let mut rows = Vec::new();
        let mut values = Vec::new();
        col_ptr.push(0);
        for column in &factor {
            for &(row, value) in column {
                rows.push(row);
                values.push(value);
            }
            col_ptr.push(rows.len());
        }
        Ok(Self {
            n,
            perm,
            col_ptr,
            rows,
            values,
        })
    }

    pub fn solve(&self, rhs: &[f64]) -> Vec<f64> {
        let n = self.n;
        let mut y = vec![0.0; n];
        for (new, &old) in self.perm.iter().enumerate() {
            y[new] = rhs[old];
        }
        // Forward: L z = y
        for col in 0..n {
            let start = self.col_ptr[col];
            let diag = self.values[start];
            y[col] /= diag;
            let z = y[col];
            for cursor in start + 1..self.col_ptr[col + 1] {
                y[self.rows[cursor]] -= self.values[cursor] * z;
            }
        }
        // Back: Lᵀ x = z
        for col in (0..n).rev() {
            let start = self.col_ptr[col];
            let mut sum = y[col];
            for cursor in start + 1..self.col_ptr[col + 1] {
                sum -= self.values[cursor] * y[self.rows[cursor]];
            }
            y[col] = sum / self.values[start];
        }
        let mut x = vec![0.0; n];
        for (new, &old) in self.perm.iter().enumerate() {
            x[old] = y[new];
        }
        x
    }

    pub fn solve_many(&self, rhs: &[Vec<f64>]) -> Vec<Vec<f64>> {
        rhs.iter().map(|column| self.solve(column)).collect()
    }
}

fn column_value(column: &[(usize, f64)], row: usize) -> f64 {
    match column.binary_search_by_key(&row, |entry| entry.0) {
        Ok(index) => column[index].1,
        Err(_) => 0.0,
    }
}

fn add_entry(column: &mut Vec<(usize, f64)>, row: usize, delta: f64) {
    match column.binary_search_by_key(&row, |entry| entry.0) {
        Ok(index) => column[index].1 += delta,
        Err(index) => column.insert(index, (row, delta)),
    }
}

fn reverse_cuthill_mckee(matrix: &SparseMatrix) -> Vec<usize> {
    let n = matrix.n;
    let mut adjacency: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut degree = vec![0usize; n];
    for row in 0..n {
        for cursor in matrix.row_ptr[row]..matrix.row_ptr[row + 1] {
            let col = matrix.cols[cursor];
            if col != row {
                adjacency[row].push(col);
                adjacency[col].push(row);
            }
        }
    }
    for node in 0..n {
        adjacency[node].sort_unstable();
        adjacency[node].dedup();
        degree[node] = adjacency[node].len();
        adjacency[node].sort_by_key(|&other| degree[other]);
    }
    let mut visited = vec![false; n];
    let mut order = Vec::with_capacity(n);
    while order.len() < n {
        let start = (0..n)
            .filter(|&node| !visited[node])
            .min_by_key(|&node| degree[node])
            .unwrap();
        let mut queue = std::collections::VecDeque::new();
        visited[start] = true;
        queue.push_back(start);
        while let Some(node) = queue.pop_front() {
            order.push(node);
            for &next in &adjacency[node] {
                if !visited[next] {
                    visited[next] = true;
                    queue.push_back(next);
                }
            }
        }
    }
    order.reverse();
    order
}

/// Lowest `n_modes` eigenpairs of `K φ = λ M φ`, `λ` ascending.
///
/// `shift` is added as `K + shift M` so a free-free stiffness can be factored.
/// Returned eigenvalues have the shift removed and are not clamped at zero.
pub fn subspace_eigen(
    stiffness: &SparseMatrix,
    mass: &SparseMatrix,
    n_modes: usize,
    shift: f64,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
    let n = stiffness.n;
    if n == 0 || n_modes == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let want = n_modes.min(n);
    let subspace = (want + 8).min(n).max(want);
    let shifted = if shift == 0.0 {
        stiffness.clone()
    } else {
        stiffness.add_scaled(mass, shift)
    };
    let factor = SparseCholesky::factor(&shifted)?;

    let mut basis = vec![vec![0.0; n]; subspace];
    let mut seed = 0x9e37_79b9_u64;
    for (column, vector) in basis.iter_mut().enumerate() {
        for (row, value) in vector.iter_mut().enumerate() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let noise = ((seed >> 33) as f64) / (u32::MAX as f64) - 0.5;
            *value = noise + if row % subspace == column { 1.0 } else { 0.0 };
        }
    }
    mass_orthonormalize(mass, &mut basis);

    let mut previous = vec![0.0; want];
    let mut values = vec![0.0; want];
    let mut vectors = vec![vec![0.0; n]; want];
    for _ in 0..40 {
        let mut rhs = vec![vec![0.0; n]; subspace];
        for column in 0..subspace {
            mass.matvec(&basis[column], &mut rhs[column]);
        }
        let mut next = factor.solve_many(&rhs);
        mass_orthonormalize(mass, &mut next);
        let reduced_k = rayleigh(stiffness, &next);
        let reduced_m = rayleigh(mass, &next);
        let (ritz_values, ritz_vectors) = dense_generalized(&reduced_k, &reduced_m);
        let mut rotated = vec![vec![0.0; n]; subspace];
        for column in 0..subspace {
            for inner in 0..subspace {
                let weight = ritz_vectors[(inner, column)];
                for row in 0..n {
                    rotated[column][row] += next[inner][row] * weight;
                }
            }
        }
        basis = rotated;
        let mut delta = 0.0_f64;
        for mode in 0..want {
            values[mode] = ritz_values[mode] - shift;
            vectors[mode] = basis[mode].clone();
            let scale = values[mode].abs().max(f64::abs(previous[mode])).max(1.0);
            delta = delta.max((values[mode] - previous[mode]).abs() / scale);
            previous[mode] = values[mode];
        }
        if delta < 1.0e-10 {
            break;
        }
    }
    // Mass-normalize and refresh the Rayleigh quotient.
    for mode in 0..want {
        let mut mass_vector = vec![0.0; n];
        mass.matvec(&vectors[mode], &mut mass_vector);
        let modal_mass = dot(&vectors[mode], &mass_vector);
        if modal_mass > 0.0 {
            let scale = modal_mass.sqrt();
            for value in &mut vectors[mode] {
                *value /= scale;
            }
        }
        let mut stiffness_vector = vec![0.0; n];
        stiffness.matvec(&vectors[mode], &mut stiffness_vector);
        values[mode] = dot(&vectors[mode], &stiffness_vector);
    }
    Ok((values, vectors))
}

fn mass_orthonormalize(mass: &SparseMatrix, basis: &mut [Vec<f64>]) {
    let n = mass.n;
    for column in 0..basis.len() {
        for previous in 0..column {
            let mut mass_previous = vec![0.0; n];
            mass.matvec(&basis[previous], &mut mass_previous);
            let projection = dot(&basis[column], &mass_previous);
            for row in 0..n {
                basis[column][row] -= projection * basis[previous][row];
            }
        }
        let mut mass_column = vec![0.0; n];
        mass.matvec(&basis[column], &mut mass_column);
        let norm = dot(&basis[column], &mass_column).max(0.0).sqrt();
        if norm > 0.0 {
            for value in &mut basis[column] {
                *value /= norm;
            }
        }
    }
}

fn rayleigh(matrix: &SparseMatrix, basis: &[Vec<f64>]) -> nalgebra::DMatrix<f64> {
    let p = basis.len();
    let mut reduced = nalgebra::DMatrix::zeros(p, p);
    let mut image = vec![0.0; matrix.n];
    for column in 0..p {
        matrix.matvec(&basis[column], &mut image);
        for row in 0..p {
            reduced[(row, column)] = dot(&basis[row], &image);
        }
    }
    (&reduced + reduced.transpose()) * 0.5
}

fn dense_generalized(
    stiffness: &nalgebra::DMatrix<f64>,
    mass: &nalgebra::DMatrix<f64>,
) -> (Vec<f64>, nalgebra::DMatrix<f64>) {
    crate::reduction::generalized_eigen(stiffness, mass)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Solve `A x = b` by sparse Cholesky.
pub fn sparse_solve(matrix: &SparseMatrix, rhs: &[f64]) -> Result<Vec<f64>, String> {
    let factor = SparseCholesky::factor(matrix)?;
    Ok(factor.solve(rhs))
}

/// Solve `A X = B` for several right-hand sides. `rhs` is column-major blocks.
pub fn sparse_solve_many(matrix: &SparseMatrix, rhs: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, String> {
    let factor = SparseCholesky::factor(matrix)?;
    Ok(factor.solve_many(rhs))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spd(n: usize) -> SparseMatrix {
        let mut triplets = Vec::new();
        for i in 0..n {
            triplets.push((i, i, 4.0));
            if i + 1 < n {
                triplets.push((i, i + 1, -1.0));
            }
        }
        SparseMatrix::from_triplets(n, &triplets)
    }

    #[test]
    fn sparse_cholesky_matches_a_known_solve() {
        let matrix = spd(12);
        let rhs: Vec<f64> = (0..12).map(|i| (i as f64) - 3.0).collect();
        let solution = sparse_solve(&matrix, &rhs).unwrap();
        let mut image = vec![0.0; 12];
        matrix.matvec(&solution, &mut image);
        for (got, want) in image.iter().zip(rhs.iter()) {
            assert!((got - want).abs() < 1e-10, "{got} vs {want}");
        }
    }

    #[test]
    fn subspace_finds_the_lowest_laplacian_modes() {
        let stiffness = spd(16);
        let mut mass_triplets = Vec::new();
        for i in 0..16 {
            mass_triplets.push((i, i, 1.0));
        }
        let mass = SparseMatrix::from_triplets(16, &mass_triplets);
        let (values, _) = subspace_eigen(&stiffness, &mass, 3, 0.0).unwrap();
        let dense_k = stiffness.to_dense();
        let dense_m = mass.to_dense();
        let (exact, _) = dense_generalized(&dense_k, &dense_m);
        for mode in 0..3 {
            let error = (values[mode] - exact[mode]).abs() / exact[mode];
            assert!(error < 1e-6, "mode {mode}: {} vs {}", values[mode], exact[mode]);
        }
    }
}
