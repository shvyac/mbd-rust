//! Rigid-body core of a multibody dynamics solver.
//!
//! Bodies expose a variable-length generalized coordinate block whose first seven
//! entries are a floating frame: Cartesian center-of-mass position and a unit
//! quaternion. Joints are written against point and vector Jacobians supplied by
//! the body, so a later floating-frame flexible body (modal coordinates appended
//! to the same block) does not require a new joint implementation.
//!
//! The constrained equations are an index-3 differential-algebraic system solved
//! by the generalized-α method with Tikhonov-regularized multipliers. See the
//! crate README for the formulation, the single-cylinder validation model, and
//! the roadmap toward flexible bodies.

pub mod body;
pub mod cb3d;
pub mod engine;
pub mod fem3d;
pub mod math;
pub mod modal;
pub mod pendulum;
pub mod reduction;
pub mod solver;
pub mod sparse;
pub mod system;

pub use body::{Body, RigidBody};
pub use engine::{
    build_dynamic, build_dynamic_piston, build_kinematic, crank_angle, crank_omega,
    cylinder_pressure, cylinder_volume, mean_indicated_torque, piston_analytical, planar_reactions,
    rpm_from_omega, rpm_to_omega, BuiltEngine, EngineParams, PlanarReactions, WristModel,
};
pub use math::{angular_acceleration_global, quat_from_axis_angle, rotation_matrix, Quat};
pub use modal::{AttachmentNode, ModalBody, ShapeIntegrals};
pub use pendulum::{
    analytical_period, double_pendulum, frame_angle_z, simple_pendulum, DoublePendulumSpec,
    PendulumSpec,
};
pub use cb3d::{
    cantilever_tip_deflection, describe_mode, free_free_modes, reduce_solid, solid_piston,
    SolidReduction,
};
pub use fem3d::{
    brick_mesh, parse_inp, parse_json, piston_mesh, read_inp, read_json, surface_quads, write_inp,
    write_json, HexMesh, HexType, MassKind, PistonMeshSpec, SolidMaterial, SolidModel,
};
pub use reduction::{
    analytical_free_free, euler_bernoulli_tip, modal_damping, piston_modal_body, rayleigh_damping,
    BeamMesh, BeamModel, BeamSection,
};
pub use solver::{
    dynamics_snapshot, joint_reactions, mechanical_energy, model_size, recover_multipliers,
    rk4_step, solve_acceleration, solve_position, solve_velocity, DynamicsSnapshot,
    GeneralizedAlpha, JointReaction, ModelSize, SolveOptions, SolverError, State, StepInfo, Wrench,
};
pub use system::{
    AngleDrive, ConstantGlobalTorque, Joint, Load, Marker, SpringDamper, System, WorldView,
};
