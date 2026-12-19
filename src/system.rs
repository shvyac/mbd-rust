//! Multibody system: markers, joints, loads, and assembly of `M`, `Q`, and `Φ`.
//!
//! Ground is not a body. A [`Marker`] with `body: None` is a point and frame fixed
//! in the inertial frame.

use nalgebra::{DMatrix, DVector, Vector3};

use crate::body::Body;
use crate::math::complete_triad;

/// Point and orthonormal frame attached to a body, or to ground.
#[derive(Clone, Debug)]
pub struct Marker {
    pub body: Option<usize>,
    pub position: Vector3<f64>,
    pub axis: Vector3<f64>,
    pub ref_x: Vector3<f64>,
    pub ref_y: Vector3<f64>,
}

impl Marker {
    pub fn on_body(body: usize, position: Vector3<f64>, axis: Vector3<f64>) -> Self {
        let (ref_x, ref_y, axis) = complete_triad(axis);
        Self {
            body: Some(body),
            position,
            axis,
            ref_x,
            ref_y,
        }
    }

    pub fn on_ground(position: Vector3<f64>, axis: Vector3<f64>) -> Self {
        let (ref_x, ref_y, axis) = complete_triad(axis);
        Self {
            body: None,
            position,
            axis,
            ref_x,
            ref_y,
        }
    }

    pub fn at_body(body: usize, position: Vector3<f64>) -> Self {
        Self::on_body(body, position, Vector3::z())
    }

    pub fn at_ground(position: Vector3<f64>) -> Self {
        Self::on_ground(position, Vector3::z())
    }
}

/// Holonomic joint. Constraint counts are the classical spatial counts.
#[derive(Clone, Debug)]
pub enum Joint {
    /// 6 constraints. Welds two frames together.
    Fixed { name: String, a: Marker, b: Marker },
    /// 3 constraints. Shared point, free rotation.
    Spherical { name: String, a: Marker, b: Marker },
    /// 5 constraints. Shared point, rotation about `axis` only.
    Revolute { name: String, a: Marker, b: Marker },
    /// 5 constraints. Translation along `axis` only.
    Prismatic { name: String, a: Marker, b: Marker },
    /// 4 constraints. Shared point, the two axes stay perpendicular.
    Universal { name: String, a: Marker, b: Marker },
}

impl Joint {
    pub fn fixed(name: impl Into<String>, a: Marker, b: Marker) -> Self {
        Self::Fixed {
            name: name.into(),
            a,
            b,
        }
    }

    pub fn spherical(name: impl Into<String>, a: Marker, b: Marker) -> Self {
        Self::Spherical {
            name: name.into(),
            a,
            b,
        }
    }

    pub fn revolute(name: impl Into<String>, a: Marker, b: Marker) -> Self {
        Self::Revolute {
            name: name.into(),
            a,
            b,
        }
    }

    pub fn prismatic(name: impl Into<String>, a: Marker, b: Marker) -> Self {
        Self::Prismatic {
            name: name.into(),
            a,
            b,
        }
    }

    pub fn universal(name: impl Into<String>, a: Marker, b: Marker) -> Self {
        Self::Universal {
            name: name.into(),
            a,
            b,
        }
    }

    pub fn name(&self) -> &str {
        match self {
            Self::Fixed { name, .. }
            | Self::Spherical { name, .. }
            | Self::Revolute { name, .. }
            | Self::Prismatic { name, .. }
            | Self::Universal { name, .. } => name,
        }
    }

    pub fn nrows(&self) -> usize {
        match self {
            Self::Spherical { .. } => 3,
            Self::Universal { .. } => 4,
            Self::Revolute { .. } | Self::Prismatic { .. } => 5,
            Self::Fixed { .. } => 6,
        }
    }

    fn markers(&self) -> (&Marker, &Marker) {
        match self {
            Self::Fixed { a, b, .. }
            | Self::Spherical { a, b, .. }
            | Self::Revolute { a, b, .. }
            | Self::Prismatic { a, b, .. }
            | Self::Universal { a, b, .. } => (a, b),
        }
    }
}

/// Rheonomic driver on the heading of a body-fixed arm.
///
/// The arm is a unit vector in the plane normal to the intended rotation axis.
/// With the crank convention used by the engine model (`arm = +Y` at angle 0,
/// positive rotation about `+Z`), the constraint
/// `Φ = u_x cos θ + u_y sin θ` is zero when the arm sits at angle `θ` and its
/// gradient with respect to that angle is one. The same residual is also zero at
/// `θ + π`; kinematic sweeps therefore march in small angle steps from a consistent
/// assembly so Newton stays on the intended branch.
#[derive(Clone, Debug)]
pub struct AngleDrive {
    pub name: String,
    pub body: usize,
    pub arm_local: Vector3<f64>,
    pub theta0: f64,
    pub omega: f64,
    pub alpha: f64,
}

impl AngleDrive {
    pub fn theta(&self, t: f64) -> f64 {
        self.theta0 + self.omega * t + 0.5 * self.alpha * t * t
    }

    pub fn theta_dot(&self, t: f64) -> f64 {
        self.omega + self.alpha * t
    }

    pub fn theta_ddot(&self, _t: f64) -> f64 {
        self.alpha
    }
}

/// Borrowed view of the bodies, used by loads so a load can be called while it is
/// stored inside [`System`].
pub struct WorldView<'a> {
    pub bodies: &'a [Box<dyn Body>],
    pub offsets: &'a [usize],
}

impl WorldView<'_> {
    pub fn body_coords<'b>(&self, data: &'b DVector<f64>, body: usize) -> &'b [f64] {
        let offset = self.offsets[body];
        let n = self.bodies[body].nq();
        &data.as_slice()[offset..offset + n]
    }

    pub fn apply_force_at_point(
        &self,
        q: &DVector<f64>,
        body: usize,
        point_local: &Vector3<f64>,
        force_world: &Vector3<f64>,
        gen: &mut DVector<f64>,
    ) {
        let offset = self.offsets[body];
        self.bodies[body].apply_force_at_point(
            self.body_coords(q, body),
            point_local,
            force_world,
            gen,
            offset,
        );
    }

    pub fn apply_force_on_marker(
        &self,
        q: &DVector<f64>,
        marker: &Marker,
        force_world: &Vector3<f64>,
        gen: &mut DVector<f64>,
    ) {
        if let Some(body) = marker.body {
            self.apply_force_at_point(q, body, &marker.position, force_world, gen);
        }
    }

    pub fn apply_global_torque(
        &self,
        q: &DVector<f64>,
        body: usize,
        torque_world: &Vector3<f64>,
        gen: &mut DVector<f64>,
    ) {
        let coords = self.body_coords(q, body);
        let torque_local = self.bodies[body].rotation(coords).transpose() * torque_world;
        self.bodies[body].apply_local_torque(coords, &torque_local, gen, self.offsets[body]);
    }

    pub fn marker_position(&self, q: &DVector<f64>, marker: &Marker) -> Vector3<f64> {
        match marker.body {
            None => marker.position,
            Some(body) => {
                self.bodies[body].point_position(self.body_coords(q, body), &marker.position)
            }
        }
    }

    pub fn marker_velocity(
        &self,
        q: &DVector<f64>,
        v: &DVector<f64>,
        marker: &Marker,
    ) -> Vector3<f64> {
        match marker.body {
            None => Vector3::zeros(),
            Some(body) => self.bodies[body].point_velocity(
                self.body_coords(q, body),
                self.body_coords(v, body),
                &marker.position,
            ),
        }
    }
}

/// External load. Constraint forces are not loads; they are carried by multipliers.
pub trait Load: Send + Sync {
    fn name(&self) -> &str;

    fn apply(
        &self,
        world: &WorldView,
        q: &DVector<f64>,
        v: &DVector<f64>,
        t: f64,
        gen: &mut DVector<f64>,
    );

    fn potential(&self, _world: &WorldView, _q: &DVector<f64>) -> f64 {
        0.0
    }
}

/// Linear spring-damper between two marker points.
#[derive(Clone, Debug)]
pub struct SpringDamper {
    pub name: String,
    pub a: Marker,
    pub b: Marker,
    pub stiffness: f64,
    pub damping: f64,
    pub rest_length: f64,
}

impl Load for SpringDamper {
    fn name(&self) -> &str {
        &self.name
    }

    fn apply(
        &self,
        world: &WorldView,
        q: &DVector<f64>,
        v: &DVector<f64>,
        _t: f64,
        gen: &mut DVector<f64>,
    ) {
        let pa = world.marker_position(q, &self.a);
        let pb = world.marker_position(q, &self.b);
        let d = pb - pa;
        let len = d.norm();
        if len < 1e-12 {
            return;
        }
        let axis = d / len;
        let va = world.marker_velocity(q, v, &self.a);
        let vb = world.marker_velocity(q, v, &self.b);
        let rate = axis.dot(&(vb - va));
        let magnitude = self.stiffness * (len - self.rest_length) + self.damping * rate;
        let force_on_a = axis * magnitude;
        world.apply_force_on_marker(q, &self.a, &force_on_a, gen);
        world.apply_force_on_marker(q, &self.b, &(-force_on_a), gen);
    }

    fn potential(&self, world: &WorldView, q: &DVector<f64>) -> f64 {
        let len = (world.marker_position(q, &self.b) - world.marker_position(q, &self.a)).norm();
        let stretch = len - self.rest_length;
        0.5 * self.stiffness * stretch * stretch
    }
}

/// Constant torque in the inertial frame, applied about the body center of mass.
#[derive(Clone, Debug)]
pub struct ConstantGlobalTorque {
    pub name: String,
    pub body: usize,
    pub torque: Vector3<f64>,
}

impl Load for ConstantGlobalTorque {
    fn name(&self) -> &str {
        &self.name
    }

    fn apply(
        &self,
        world: &WorldView,
        q: &DVector<f64>,
        _v: &DVector<f64>,
        _t: f64,
        gen: &mut DVector<f64>,
    ) {
        world.apply_global_torque(q, self.body, &self.torque, gen);
    }
}

/// Where a block of constraint rows came from.
#[derive(Clone, Debug)]
pub enum ConstraintKind {
    Internal { body: usize },
    Joint { index: usize },
    Drive { index: usize },
}

#[derive(Clone, Debug)]
pub struct ConstraintBlock {
    pub kind: ConstraintKind,
    pub row: usize,
    pub nrows: usize,
}

/// Assembled holonomic constraints at a configuration.
pub struct Constraints {
    pub phi: DVector<f64>,
    pub jac: DMatrix<f64>,
    pub phi_t: DVector<f64>,
    pub blocks: Vec<ConstraintBlock>,
}

/// The multibody model. Coordinates of body `i` start at [`System::offset`].
pub struct System {
    pub bodies: Vec<Box<dyn Body>>,
    pub joints: Vec<Joint>,
    pub loads: Vec<Box<dyn Load>>,
    pub drives: Vec<AngleDrive>,
    /// Inertial acceleration applied at each center of mass. Default is `(0, -9.81, 0)`.
    pub gravity: Vector3<f64>,
    offsets: Vec<usize>,
    nq: usize,
}

impl Default for System {
    fn default() -> Self {
        Self::new()
    }
}

impl System {
    pub fn new() -> Self {
        Self {
            bodies: Vec::new(),
            joints: Vec::new(),
            loads: Vec::new(),
            drives: Vec::new(),
            gravity: Vector3::new(0.0, -9.81, 0.0),
            offsets: Vec::new(),
            nq: 0,
        }
    }

    pub fn add_body(&mut self, body: impl Body + 'static) -> usize {
        self.add_boxed(Box::new(body))
    }

    pub fn add_boxed(&mut self, body: Box<dyn Body>) -> usize {
        let id = self.bodies.len();
        self.offsets.push(self.nq);
        self.nq += body.nq();
        self.bodies.push(body);
        id
    }

    pub fn add_joint(&mut self, joint: Joint) -> usize {
        let id = self.joints.len();
        self.joints.push(joint);
        id
    }

    pub fn add_load(&mut self, load: impl Load + 'static) -> usize {
        let id = self.loads.len();
        self.loads.push(Box::new(load));
        id
    }

    pub fn add_drive(&mut self, drive: AngleDrive) -> usize {
        let id = self.drives.len();
        self.drives.push(drive);
        id
    }

    pub fn clear_drives(&mut self) {
        self.drives.clear();
    }

    pub fn nq(&self) -> usize {
        self.nq
    }

    pub fn offset(&self, body: usize) -> usize {
        self.offsets[body]
    }

    pub fn joint_index(&self, name: &str) -> Option<usize> {
        self.joints.iter().position(|joint| joint.name() == name)
    }

    pub fn num_constraints(&self) -> usize {
        let internal: usize = self
            .bodies
            .iter()
            .map(|body| body.num_internal_constraints())
            .sum();
        let joints: usize = self.joints.iter().map(Joint::nrows).sum();
        internal + joints + self.drives.len()
    }

    pub fn body_coords<'a>(&self, data: &'a DVector<f64>, body: usize) -> &'a [f64] {
        let offset = self.offsets[body];
        let n = self.bodies[body].nq();
        &data.as_slice()[offset..offset + n]
    }

    /// State with every floating frame at the identity and every velocity at rest.
    /// Body positions stay at the origin until the caller places them.
    pub fn neutral_state(&self) -> crate::solver::State {
        let mut q = DVector::zeros(self.nq);
        for (i, body) in self.bodies.iter().enumerate() {
            if body.has_unit_quaternion() && body.nq() >= 7 {
                q[self.offsets[i] + 3] = 1.0;
            }
        }
        crate::solver::State {
            t: 0.0,
            q,
            v: DVector::zeros(self.nq),
            a: DVector::zeros(self.nq),
            lambda: DVector::zeros(self.num_constraints()),
        }
    }

    pub fn mass_matrix(&self, q: &DVector<f64>) -> DMatrix<f64> {
        let mut mass = DMatrix::zeros(self.nq, self.nq);
        for (i, body) in self.bodies.iter().enumerate() {
            body.mass_matrix(self.body_coords(q, i), &mut mass, self.offsets[i]);
        }
        mass
    }

    /// Generalized force `Q` in `M a + J^T λ = Q`, including gyroscopic terms,
    /// gravity, and loads. Constraint forces are not included.
    pub fn generalized_force(&self, q: &DVector<f64>, v: &DVector<f64>, t: f64) -> DVector<f64> {
        let mut gen = DVector::zeros(self.nq);
        for (i, body) in self.bodies.iter().enumerate() {
            let coords_q = self.body_coords(q, i);
            let coords_v = self.body_coords(v, i);
            let offset = self.offsets[i];
            body.gyroscopic_force(coords_q, coords_v, &mut gen, offset);
            body.apply_gravity(coords_q, &self.gravity, &mut gen, offset);
        }
        let world = WorldView {
            bodies: &self.bodies,
            offsets: &self.offsets,
        };
        for load in &self.loads {
            load.apply(&world, q, v, t, &mut gen);
        }
        gen
    }

    pub fn potential_energy(&self, q: &DVector<f64>) -> f64 {
        let mut potential = 0.0;
        for (i, body) in self.bodies.iter().enumerate() {
            let coords = self.body_coords(q, i);
            let com = body.com_position(coords);
            potential -= body.mass() * self.gravity.dot(&com);
            potential += body.elastic_potential(coords);
        }
        let world = WorldView {
            bodies: &self.bodies,
            offsets: &self.offsets,
        };
        for load in &self.loads {
            potential += load.potential(&world, q);
        }
        potential
    }

    pub fn constraints(&self, q: &DVector<f64>, t: f64) -> Constraints {
        let m = self.num_constraints();
        let mut phi = DVector::zeros(m);
        let mut jac = DMatrix::zeros(m, self.nq);
        let mut phi_t = DVector::zeros(m);
        let mut blocks = Vec::new();
        let mut row = 0;

        for (i, body) in self.bodies.iter().enumerate() {
            let n = body.internal_constraints(
                self.body_coords(q, i),
                &mut phi,
                &mut jac,
                row,
                self.offsets[i],
            );
            if n > 0 {
                blocks.push(ConstraintBlock {
                    kind: ConstraintKind::Internal { body: i },
                    row,
                    nrows: n,
                });
                row += n;
            }
        }

        for (index, joint) in self.joints.iter().enumerate() {
            let n = self.eval_joint(joint, q, &mut phi, &mut jac, row);
            blocks.push(ConstraintBlock {
                kind: ConstraintKind::Joint { index },
                row,
                nrows: n,
            });
            row += n;
        }

        for (index, drive) in self.drives.iter().enumerate() {
            self.eval_drive(drive, q, t, &mut phi, &mut jac, &mut phi_t, row);
            blocks.push(ConstraintBlock {
                kind: ConstraintKind::Drive { index },
                row,
                nrows: 1,
            });
            row += 1;
        }

        debug_assert_eq!(row, m);
        Constraints {
            phi,
            jac,
            phi_t,
            blocks,
        }
    }

    pub fn marker_position(&self, q: &DVector<f64>, marker: &Marker) -> Vector3<f64> {
        match marker.body {
            None => marker.position,
            Some(body) => {
                self.bodies[body].point_position(self.body_coords(q, body), &marker.position)
            }
        }
    }

    fn marker_direction(
        &self,
        q: &DVector<f64>,
        marker: &Marker,
        local: &Vector3<f64>,
    ) -> Vector3<f64> {
        match marker.body {
            None => *local,
            Some(body) => self.bodies[body].vector_direction(self.body_coords(q, body), local),
        }
    }

    fn accum_marker_point_rows(
        &self,
        q: &DVector<f64>,
        marker: &Marker,
        jac: &mut DMatrix<f64>,
        row: usize,
        sign: f64,
    ) {
        if let Some(body) = marker.body {
            self.bodies[body].accum_point_rows(
                self.body_coords(q, body),
                &marker.position,
                jac,
                row,
                self.offsets[body],
                sign,
            );
        }
    }

    fn accum_marker_point_dot(
        &self,
        q: &DVector<f64>,
        marker: &Marker,
        coeff: &Vector3<f64>,
        jac: &mut DMatrix<f64>,
        row: usize,
        sign: f64,
    ) {
        if let Some(body) = marker.body {
            self.bodies[body].accum_point_dot(
                self.body_coords(q, body),
                &marker.position,
                coeff,
                jac,
                row,
                self.offsets[body],
                sign,
            );
        }
    }

    fn accum_marker_vector_dot(
        &self,
        q: &DVector<f64>,
        marker: &Marker,
        local: &Vector3<f64>,
        coeff: &Vector3<f64>,
        jac: &mut DMatrix<f64>,
        row: usize,
    ) {
        if let Some(body) = marker.body {
            self.bodies[body].accum_vector_dot(
                self.body_coords(q, body),
                local,
                coeff,
                jac,
                row,
                self.offsets[body],
            );
        }
    }

    fn push_points(
        &self,
        q: &DVector<f64>,
        a: &Marker,
        b: &Marker,
        phi: &mut DVector<f64>,
        jac: &mut DMatrix<f64>,
        row: usize,
    ) {
        let d = self.marker_position(q, b) - self.marker_position(q, a);
        phi[row] = d.x;
        phi[row + 1] = d.y;
        phi[row + 2] = d.z;
        self.accum_marker_point_rows(q, b, jac, row, 1.0);
        self.accum_marker_point_rows(q, a, jac, row, -1.0);
    }

    #[allow(clippy::too_many_arguments)]
    fn push_dot(
        &self,
        q: &DVector<f64>,
        a: &Marker,
        a_local: &Vector3<f64>,
        b: &Marker,
        b_local: &Vector3<f64>,
        phi: &mut DVector<f64>,
        jac: &mut DMatrix<f64>,
        row: usize,
    ) {
        let ua = self.marker_direction(q, a, a_local);
        let ub = self.marker_direction(q, b, b_local);
        phi[row] = ua.dot(&ub);
        self.accum_marker_vector_dot(q, a, a_local, &ub, jac, row);
        self.accum_marker_vector_dot(q, b, b_local, &ua, jac, row);
    }

    #[allow(clippy::too_many_arguments)]
    fn push_direction_dot_separation(
        &self,
        q: &DVector<f64>,
        owner: &Marker,
        direction_local: &Vector3<f64>,
        a: &Marker,
        b: &Marker,
        phi: &mut DVector<f64>,
        jac: &mut DMatrix<f64>,
        row: usize,
    ) {
        let direction = self.marker_direction(q, owner, direction_local);
        let separation = self.marker_position(q, b) - self.marker_position(q, a);
        phi[row] = direction.dot(&separation);
        self.accum_marker_vector_dot(q, owner, direction_local, &separation, jac, row);
        self.accum_marker_point_dot(q, b, &direction, jac, row, 1.0);
        self.accum_marker_point_dot(q, a, &direction, jac, row, -1.0);
    }

    fn eval_joint(
        &self,
        joint: &Joint,
        q: &DVector<f64>,
        phi: &mut DVector<f64>,
        jac: &mut DMatrix<f64>,
        row: usize,
    ) -> usize {
        let (a, b) = joint.markers();
        match joint {
            Joint::Spherical { .. } => {
                self.push_points(q, a, b, phi, jac, row);
                3
            }
            Joint::Revolute { .. } => {
                self.push_points(q, a, b, phi, jac, row);
                self.push_dot(q, a, &a.axis, b, &b.ref_x, phi, jac, row + 3);
                self.push_dot(q, a, &a.axis, b, &b.ref_y, phi, jac, row + 4);
                5
            }
            Joint::Universal { .. } => {
                self.push_points(q, a, b, phi, jac, row);
                self.push_dot(q, a, &a.axis, b, &b.axis, phi, jac, row + 3);
                4
            }
            Joint::Fixed { .. } => {
                self.push_points(q, a, b, phi, jac, row);
                self.push_dot(q, a, &a.axis, b, &b.ref_x, phi, jac, row + 3);
                self.push_dot(q, a, &a.axis, b, &b.ref_y, phi, jac, row + 4);
                self.push_dot(q, a, &a.ref_x, b, &b.ref_y, phi, jac, row + 5);
                6
            }
            Joint::Prismatic { .. } => {
                self.push_dot(q, a, &a.axis, b, &b.ref_x, phi, jac, row);
                self.push_dot(q, a, &a.axis, b, &b.ref_y, phi, jac, row + 1);
                self.push_dot(q, a, &a.ref_x, b, &b.ref_y, phi, jac, row + 2);
                self.push_direction_dot_separation(q, a, &a.ref_x, a, b, phi, jac, row + 3);
                self.push_direction_dot_separation(q, a, &a.ref_y, a, b, phi, jac, row + 4);
                5
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_drive(
        &self,
        drive: &AngleDrive,
        q: &DVector<f64>,
        t: f64,
        phi: &mut DVector<f64>,
        jac: &mut DMatrix<f64>,
        phi_t: &mut DVector<f64>,
        row: usize,
    ) {
        let theta = drive.theta(t);
        let body = drive.body;
        let coords = self.body_coords(q, body);
        let arm = self.bodies[body].vector_direction(coords, &drive.arm_local);
        let coeff = Vector3::new(theta.cos(), theta.sin(), 0.0);
        phi[row] = arm.dot(&coeff);
        self.bodies[body].accum_vector_dot(
            coords,
            &drive.arm_local,
            &coeff,
            jac,
            row,
            self.offsets[body],
        );
        let theta_dot = drive.theta_dot(t);
        phi_t[row] = theta_dot * (-arm.x * theta.sin() + arm.y * theta.cos());
    }
}
