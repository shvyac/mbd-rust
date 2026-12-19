//! Flexible-piston checks: Craig-Bampton import, the rigid limit, and a short fired step.

use nalgebra::{DVector, Vector3};

use mbd_core::{
    build_dynamic, build_dynamic_piston, crank_angle, crank_omega, dynamics_snapshot,
    joint_reactions, model_size, piston_modal_body, recover_multipliers, rpm_to_omega, Body,
    EngineParams, GeneralizedAlpha, ModalBody, RigidBody, WristModel,
};

fn ends(body: &ModalBody) -> (Vector3<f64>, Vector3<f64>) {
    let wrist = body
        .nodes
        .iter()
        .find(|node| node.interface)
        .expect("wrist")
        .position;
    let crown = body
        .nodes
        .iter()
        .find(|node| !node.interface)
        .expect("crown")
        .position;
    (wrist, crown)
}

#[test]
fn piston_component_round_trips_through_the_mbc_file() {
    let body = piston_modal_body(4, 0.02);
    assert_eq!(body.n_modes(), 4);
    assert!((body.mass() - 0.35).abs() < 1e-8, "mass {}", body.mass());
    assert!(
        body.integrals.c0.norm() < 1e-8,
        "center of mass {}",
        body.integrals.c0
    );
    let path = std::env::temp_dir().join("piston-component.mbc");
    body.write_mbc(&path).unwrap();
    let loaded = ModalBody::read_mbc(&path).unwrap();
    assert_eq!(loaded.n_modes(), 4);
    assert_eq!(loaded.nodes.iter().filter(|node| node.interface).count(), 1);
    let (wrist, crown) = ends(&loaded);
    let params = EngineParams::default();
    let built = build_dynamic_piston(
        &params,
        rpm_to_omega(3000.0),
        WristModel::Spherical,
        Some(0.0),
        Box::new(loaded),
        wrist,
        crown,
    )
    .expect("assembly from the component file");
    let size = model_size(&built.system, &built.state.q, 0.0);
    assert_eq!(size.n_coords, 21 + 4);
    assert!(size.dof >= 1, "dof {}", size.dof);
    let mut state = built.state;
    let integrator = GeneralizedAlpha {
        rho_inf: 1.0,
        ..GeneralizedAlpha::default()
    };
    integrator
        .step(&built.system, &mut state, 1.0e-4)
        .expect("one fired step");
    assert!(state.q.iter().all(|value| value.is_finite()));
}

#[test]
fn stiff_modes_reproduce_the_rigid_piston() {
    let params = EngineParams::default();
    let omega = rpm_to_omega(3000.0);
    let mut modal = piston_modal_body(4, 0.0);
    modal.stiffness *= 1.0e6;
    let (wrist, crown) = ends(&modal);
    let inertia = (modal.integrals.j0 + modal.integrals.j0.transpose()) * 0.5;
    let rigid = RigidBody::new("piston", modal.mass(), inertia);
    let flexible = build_dynamic_piston(
        &params,
        omega,
        WristModel::Spherical,
        Some(0.0),
        Box::new(modal),
        wrist,
        crown,
    )
    .expect("flexible");
    let rigid_engine = build_dynamic_piston(
        &params,
        omega,
        WristModel::Spherical,
        Some(0.0),
        Box::new(rigid),
        wrist,
        crown,
    )
    .expect("rigid");
    let mut flex_state = flexible.state;
    let mut rigid_state = rigid_engine.state;
    let integrator = GeneralizedAlpha {
        rho_inf: 1.0,
        max_newton: 40,
        ..GeneralizedAlpha::default()
    };
    let h = 1.0e-4;
    for _ in 0..40 {
        integrator
            .step(&flexible.system, &mut flex_state, h)
            .expect("flexible step");
        integrator
            .step(&rigid_engine.system, &mut rigid_state, h)
            .expect("rigid step");
    }
    let flex_angle = crank_angle(
        flexible
            .system
            .body_coords(&flex_state.q, flexible.handles.crank),
    );
    let rigid_angle = crank_angle(
        rigid_engine
            .system
            .body_coords(&rigid_state.q, rigid_engine.handles.crank),
    );
    let flex_speed = crank_omega(
        flexible
            .system
            .body_coords(&flex_state.q, flexible.handles.crank),
        flexible
            .system
            .body_coords(&flex_state.v, flexible.handles.crank),
    );
    let rigid_speed = crank_omega(
        rigid_engine
            .system
            .body_coords(&rigid_state.q, rigid_engine.handles.crank),
        rigid_engine
            .system
            .body_coords(&rigid_state.v, rigid_engine.handles.crank),
    );
    assert!(
        (flex_angle - rigid_angle).abs() < 1e-4,
        "angle {flex_angle} vs {rigid_angle}"
    );
    assert!(
        (flex_speed - rigid_speed).abs() < 2.0e-2,
        "speed {flex_speed} vs {rigid_speed}"
    );
    let piston = flexible
        .system
        .body_coords(&flex_state.q, flexible.handles.piston);
    let eta = DVector::from_column_slice(&piston[7..]);
    assert!(eta.amax() < 1e-6, "stiff modal amplitude {}", eta.amax());
}

#[test]
fn flexible_reactions_stay_near_the_rigid_inverse_dynamics() {
    let params = EngineParams::default();
    let omega = rpm_to_omega(3000.0);
    let body = piston_modal_body(4, 0.02);
    let s_norm = body.integrals.s.norm();
    let g_norm = body.integrals.gamma0.norm();
    assert!(s_norm < 1e-6, "translation coupling S = {s_norm:.3e}");
    assert!(g_norm < 1e-6, "rotation coupling Γ = {g_norm:.3e}");
    let (wrist, crown) = ends(&body);
    let stiffness = body.stiffness.clone();
    let mut flexible = build_dynamic_piston(
        &params,
        omega,
        WristModel::Spherical,
        None,
        Box::new(body),
        wrist,
        crown,
    )
    .expect("flexible");
    let rigid = build_dynamic(&params, omega, WristModel::Spherical, None).expect("rigid");
    relax_modes(
        &flexible.system,
        flexible.handles.piston,
        &mut flexible.state,
        &stiffness,
    );
    let mut flex_state = flexible.state;
    let mut rigid_state = rigid.state;
    let integrator = GeneralizedAlpha {
        rho_inf: 0.0,
        configuration_tangent: true,
        ..GeneralizedAlpha::default()
    };
    let h = 1.0e-4;
    let mut worst = 0.0_f64;
    let mut worst_main = 0.0_f64;
    let mut worst_wrist = 0.0_f64;
    for _ in 0..80 {
        integrator
            .step(&flexible.system, &mut flex_state, h)
            .expect("flexible");
        integrator
            .step(&rigid.system, &mut rigid_state, h)
            .expect("rigid");
        let snapshot = dynamics_snapshot(
            &flexible.system,
            &flex_state.q,
            &flex_state.v,
            flex_state.t,
            integrator.epsilon,
        )
        .unwrap();
        let lambda = recover_multipliers(
            &flexible.system,
            &flex_state.q,
            &flex_state.v,
            &snapshot.acceleration,
            flex_state.t,
        )
        .unwrap();
        let reactions = joint_reactions(&flexible.system, &flex_state.q, &lambda, flex_state.t);
        let side = force_of(&reactions, "cylinder").x;
        let main = force_of(&reactions, "main_bearing").norm();
        let wrist_force = force_of(&reactions, "wrist_pin").norm();
        let rigid_snapshot = dynamics_snapshot(
            &rigid.system,
            &rigid_state.q,
            &rigid_state.v,
            rigid_state.t,
            integrator.epsilon,
        )
        .unwrap();
        let rigid_lambda = recover_multipliers(
            &rigid.system,
            &rigid_state.q,
            &rigid_state.v,
            &rigid_snapshot.acceleration,
            rigid_state.t,
        )
        .unwrap();
        let rigid_reactions =
            joint_reactions(&rigid.system, &rigid_state.q, &rigid_lambda, rigid_state.t);
        let rigid_side = force_of(&rigid_reactions, "cylinder").x;
        let rigid_main = force_of(&rigid_reactions, "main_bearing").norm();
        let rigid_wrist = force_of(&rigid_reactions, "wrist_pin").norm();
        worst = worst.max((side - rigid_side).abs());
        worst_main = worst_main.max((main - rigid_main).abs());
        worst_wrist = worst_wrist.max((wrist_force - rigid_wrist).abs());
    }
    assert!(worst < 20.0, "side-force error {worst:.3} N");
    assert!(worst_main < 600.0, "main-bearing error {worst_main:.3} N");
    assert!(worst_wrist < 600.0, "wrist-pin error {worst_wrist:.3} N");
}

fn relax_modes(
    system: &mbd_core::System,
    piston: usize,
    state: &mut mbd_core::State,
    stiffness: &nalgebra::DMatrix<f64>,
) {
    let offset = system.offset(piston);
    let n_modes = stiffness.nrows();
    for _ in 0..12 {
        let snapshot = dynamics_snapshot(system, &state.q, &state.v, state.t, 1e-8).unwrap();
        let mut max_accel = 0.0_f64;
        for mode in 0..n_modes {
            let accel = snapshot.acceleration[offset + 7 + mode];
            max_accel = max_accel.max(accel.abs());
            state.q[offset + 7 + mode] += accel / stiffness[(mode, mode)];
        }
        if max_accel < 1.0 {
            break;
        }
    }
}

fn force_of(reactions: &[mbd_core::JointReaction], name: &str) -> nalgebra::Vector3<f64> {
    reactions
        .iter()
        .find(|reaction| reaction.name == name)
        .unwrap()
        .on_a
        .as_ref()
        .unwrap()
        .force
}
