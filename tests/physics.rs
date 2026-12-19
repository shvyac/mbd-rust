//! Physics checks for the rigid-body core: Jacobians, conservation, pendulum
//! period, and the single-cylinder slider-crank against closed-form kinematics
//! and an independent planar inverse-dynamics model.

use nalgebra::{DVector, Vector3};

use mbd_core::math::{angular_velocity_local, g_matrix, quat_from_axis_angle, rotation_matrix};
use mbd_core::solver::{add_configuration_tangent, TangentScale};
use mbd_core::{
    build_dynamic, build_kinematic, crank_angle, crank_omega, double_pendulum, frame_angle_z,
    joint_reactions, mean_indicated_torque, mechanical_energy, model_size, piston_analytical,
    planar_reactions, recover_multipliers, rk4_step, rpm_to_omega, simple_pendulum,
    solve_acceleration, solve_position, solve_velocity, ConstantGlobalTorque, DoublePendulumSpec,
    DynamicsSnapshot, EngineParams, GeneralizedAlpha, Joint, Marker, PendulumSpec, RigidBody,
    SolveOptions, SpringDamper, State, System, WristModel,
};

fn wrap_to_pi(angle: f64) -> f64 {
    let mut wrapped = angle.rem_euclid(std::f64::consts::TAU);
    if wrapped > std::f64::consts::PI {
        wrapped -= std::f64::consts::TAU;
    }
    wrapped
}

fn assert_close(actual: f64, expected: f64, tol: f64, what: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{what}: actual {actual:.8e}, expected {expected:.8e}, |diff| {diff:.3e}, tol {tol:.3e}"
    );
}

fn assert_vec(actual: Vector3<f64>, expected: Vector3<f64>, tol: f64, what: &str) {
    let diff = (actual - expected).norm();
    assert!(
        diff <= tol,
        "{what}: actual {actual:?}, expected {expected:?}, |diff| {diff:.3e}, tol {tol:.3e}"
    );
}

fn assert_jacobian(system: &System, q: &DVector<f64>, t: f64) {
    let constraints = system.constraints(q, t);
    let eps = 1e-7;
    for column in 0..q.len() {
        let mut plus = q.clone();
        let mut minus = q.clone();
        plus[column] += eps;
        minus[column] -= eps;
        let fd =
            (system.constraints(&plus, t).phi - system.constraints(&minus, t).phi) / (2.0 * eps);
        let analytic = constraints.jac.column(column).into_owned();
        let err = (&fd - &analytic).norm();
        assert!(
            err < 1e-6,
            "Jacobian column {column} differs from a central difference by {err:.3e}"
        );
    }
    let dt = 1e-7;
    let phi_t_fd =
        (system.constraints(q, t + dt).phi - system.constraints(q, t - dt).phi) / (2.0 * dt);
    let err = (&phi_t_fd - &constraints.phi_t).norm();
    assert!(
        err < 1e-6,
        "Φ_t differs from a central difference by {err:.3e}"
    );
}

fn placed_pair() -> (System, State) {
    let mut system = System::new();
    system.gravity = Vector3::zeros();
    system.add_body(RigidBody::from_principal("a", 1.2, 0.08, 0.09, 0.11));
    system.add_body(RigidBody::from_principal("b", 0.8, 0.05, 0.07, 0.06));
    let mut state = system.neutral_state();
    let pa = quat_from_axis_angle(Vector3::new(0.3, -0.2, 0.8).normalize(), 0.6);
    let pb = quat_from_axis_angle(Vector3::new(-0.4, 0.5, 0.2).normalize(), -0.4);
    state.q[0] = 0.25;
    state.q[1] = -0.15;
    state.q[2] = 0.05;
    state.q[3] = pa[0];
    state.q[4] = pa[1];
    state.q[5] = pa[2];
    state.q[6] = pa[3];
    state.q[7] = 0.55;
    state.q[8] = 0.35;
    state.q[9] = -0.20;
    state.q[10] = pb[0];
    state.q[11] = pb[1];
    state.q[12] = pb[2];
    state.q[13] = pb[3];
    (system, state)
}

#[test]
fn joint_jacobians_match_finite_differences() {
    let cases = [
        Joint::spherical(
            "s",
            Marker::at_body(0, Vector3::new(0.1, -0.2, 0.05)),
            Marker::at_body(1, Vector3::new(-0.05, 0.15, 0.02)),
        ),
        Joint::revolute(
            "r",
            Marker::on_body(0, Vector3::new(0.0, 0.1, 0.0), Vector3::z()),
            Marker::on_body(1, Vector3::new(0.02, 0.0, 0.0), Vector3::z()),
        ),
        Joint::prismatic(
            "p",
            Marker::on_body(0, Vector3::zeros(), Vector3::y()),
            Marker::on_body(1, Vector3::new(0.0, 0.1, 0.0), Vector3::y()),
        ),
        Joint::fixed(
            "f",
            Marker::on_body(0, Vector3::new(0.1, 0.0, 0.0), Vector3::x()),
            Marker::on_ground(Vector3::new(0.2, 0.1, 0.0), Vector3::x()),
        ),
        Joint::universal(
            "u",
            Marker::on_body(0, Vector3::zeros(), Vector3::z()),
            Marker::on_body(1, Vector3::new(0.0, 0.1, 0.0), Vector3::x()),
        ),
    ];
    for joint in cases {
        let (mut system, state) = placed_pair();
        system.add_joint(joint);
        assert_jacobian(&system, &state.q, 0.2);
    }
}

#[test]
fn geometric_stiffness_of_the_unit_norm_is_exact() {
    let mut system = System::new();
    system.gravity = Vector3::zeros();
    system.add_body(RigidBody::from_principal("body", 1.0, 0.2, 0.3, 0.4));
    let state = system.neutral_state();
    let mut lambda = DVector::zeros(system.num_constraints());
    lambda[0] = 2.5;
    let mut kkt = nalgebra::DMatrix::zeros(state.q.len(), state.q.len());
    add_configuration_tangent(
        &system,
        &state.q,
        &state.v,
        &state.a,
        &lambda,
        0.0,
        TangentScale {
            mass_q: 0.0,
            force_q: 0.0,
            force_v: 0.0,
            constraint_q: 1.0,
        },
        &mut kkt,
    );
    // Φ = p·p − 1, so Φ_q^T λ = [0, 0, 0, 2 λ p] and its derivative w.r.t. p is 2 λ I.
    for i in 0..4 {
        for j in 0..4 {
            let expected = if i == j { 5.0 } else { 0.0 };
            let actual = kkt[(3 + i, 3 + j)];
            assert!(
                (actual - expected).abs() < 1e-6,
                "norm geometric stiffness ({i},{j}) = {actual}, expected {expected}"
            );
        }
    }
}

#[test]
fn quadratic_velocity_tangent_matches_an_independent_difference() {
    let mut system = System::new();
    system.gravity = Vector3::zeros();
    system.add_body(RigidBody::from_principal("body", 1.2, 0.2, 0.3, 0.4));
    let mut state = system.neutral_state();
    let p = quat_from_axis_angle(Vector3::new(0.2, -0.4, 0.8).normalize(), 0.5);
    for i in 0..4 {
        state.q[3 + i] = p[i];
    }
    let omega = Vector3::new(0.7, -0.2, 0.4);
    let pdot = g_matrix(&p).transpose() * omega * 0.5;
    for i in 0..4 {
        state.v[3 + i] = pdot[i];
    }
    let mut kkt = nalgebra::DMatrix::zeros(state.q.len(), state.q.len());
    add_configuration_tangent(
        &system,
        &state.q,
        &state.v,
        &state.a,
        &DVector::zeros(system.num_constraints()),
        0.0,
        TangentScale {
            mass_q: 0.0,
            force_q: 0.0,
            force_v: 1.0,
            constraint_q: 0.0,
        },
        &mut kkt,
    );
    let eps = 1.0e-6;
    for column in 0..state.v.len() {
        let mut plus = state.v.clone();
        let mut minus = state.v.clone();
        plus[column] += eps;
        minus[column] -= eps;
        let deriv = (system.generalized_force(&state.q, &plus, 0.0)
            - system.generalized_force(&state.q, &minus, 0.0))
            / (2.0 * eps);
        for row in 0..state.v.len() {
            let err = (kkt[(row, column)] - deriv[row]).abs();
            assert!(
                err < 1e-5,
                "quadratic-velocity column {column} row {row}: {err:.3e}"
            );
        }
    }
}

#[test]
fn free_fall_is_exact_under_the_trapezoidal_rule() {
    let mut system = System::new();
    system.gravity = Vector3::new(0.0, -9.81, 0.0);
    system.add_body(RigidBody::from_principal("mass", 2.0, 0.1, 0.2, 0.3));
    let mut state = system.neutral_state();
    state.q[1] = 1.0;
    let integrator = GeneralizedAlpha {
        rho_inf: 1.0,
        ..GeneralizedAlpha::default()
    };
    integrator.initialize(&system, &mut state).unwrap();
    assert_close(state.a[1], -9.81, 1e-9, "initial vertical acceleration");
    assert!(state.a[0].abs() < 1e-10 && state.a[2].abs() < 1e-10);
    let h = 0.01;
    for _ in 0..100 {
        integrator.step(&system, &mut state, h).unwrap();
    }
    assert_close(state.t, 1.0, 1e-12, "final time");
    assert_close(state.q[1], 1.0 - 0.5 * 9.81, 1e-8, "free-fall position");
    assert_close(state.v[1], -9.81, 1e-8, "free-fall velocity");
    let phi = system.constraints(&state.q, state.t).phi.amax();
    assert!(phi < 1e-10, "quaternion drift {phi:.3e}");
}

#[test]
fn constant_torque_sets_the_quaternion_acceleration() {
    let mut system = System::new();
    system.gravity = Vector3::zeros();
    let izz = 0.2;
    let body = system.add_body(RigidBody::from_principal("rotor", 1.0, 0.1, 0.15, izz));
    let torque = 0.4;
    system.add_load(ConstantGlobalTorque {
        name: "spin".into(),
        body,
        torque: Vector3::new(0.0, 0.0, torque),
    });
    let mut state = system.neutral_state();
    let integrator = GeneralizedAlpha {
        rho_inf: 1.0,
        epsilon: 1e-12,
        ..GeneralizedAlpha::default()
    };
    integrator.initialize(&system, &mut state).unwrap();
    // θ̈ = τ / Izz and, at the identity, θ̈ = 2 ë3.
    assert_close(state.a[6], torque / (2.0 * izz), 1e-8, "ë3");
    assert!(
        state.a[3].abs() < 1e-8,
        "ë0 should stay zero at rest, got {}",
        state.a[3]
    );
}

#[test]
fn free_rigid_body_conserves_energy_and_angular_momentum() {
    let mut system = System::new();
    system.gravity = Vector3::zeros();
    let inertia = nalgebra::Matrix3::from_diagonal(&Vector3::new(0.20, 0.30, 0.40));
    system.add_body(RigidBody::new("free", 1.5, inertia));
    let mut state = system.neutral_state();
    let omega = Vector3::new(0.7, -0.25, 0.45);
    let p = mbd_core::math::quat_identity();
    let pdot = g_matrix(&p).transpose() * omega * 0.5;
    for i in 0..4 {
        state.v[3 + i] = pdot[i];
    }
    let integrator = GeneralizedAlpha {
        rho_inf: 1.0,
        epsilon: 1e-11,
        tol_phi: 1e-10,
        tol_res: 1e-9,
        ..GeneralizedAlpha::default()
    };
    integrator.initialize(&system, &mut state).unwrap();

    let momentum = |q: &DVector<f64>, v: &DVector<f64>| {
        let rot = rotation_matrix(&mbd_core::math::quat_from_slice(&q.as_slice()[3..7]));
        let omega_local = angular_velocity_local(q.as_slice(), v.as_slice());
        rot * (inertia * omega_local)
    };
    let energy0 = mechanical_energy(&system, &state.q, &state.v);
    let momentum0 = momentum(&state.q, &state.v);
    let h = 1.0e-3;
    for _ in 0..1000 {
        integrator.step(&system, &mut state, h).unwrap();
    }
    let energy = mechanical_energy(&system, &state.q, &state.v);
    let momentum1 = momentum(&state.q, &state.v);
    assert_close(energy, energy0, 1e-6, "rotational energy");
    assert_vec(momentum1, momentum0, 1e-5, "angular momentum");
    assert!(
        state.q.rows(0, 3).amax() < 1e-8,
        "a free body with no force must not translate, COM = {}",
        state.q.rows(0, 3)
    );
}

#[test]
fn spring_on_a_prismatic_joint_has_the_harmonic_period() {
    let mut system = System::new();
    system.gravity = Vector3::zeros();
    let body = system.add_body(RigidBody::from_principal("slider", 1.0, 0.01, 0.01, 0.01));
    system.add_joint(Joint::prismatic(
        "guide",
        Marker::on_body(body, Vector3::zeros(), Vector3::y()),
        Marker::on_ground(Vector3::zeros(), Vector3::y()),
    ));
    system.add_load(SpringDamper {
        name: "spring".into(),
        a: Marker::at_body(body, Vector3::zeros()),
        b: Marker::at_ground(Vector3::zeros()),
        stiffness: 100.0,
        damping: 0.0,
        rest_length: 1.0,
    });
    let mut state = system.neutral_state();
    state.q[1] = 1.1;
    let integrator = GeneralizedAlpha {
        rho_inf: 1.0,
        ..GeneralizedAlpha::default()
    };
    integrator.initialize(&system, &mut state).unwrap();
    let energy0 = mechanical_energy(&system, &state.q, &state.v);
    let omega = 10.0_f64;
    let h = 1.0e-3;
    let steps = 1500;
    let mut max_phi = 0.0_f64;
    for _ in 0..steps {
        integrator.step(&system, &mut state, h).unwrap();
        max_phi = max_phi.max(system.constraints(&state.q, state.t).phi.amax());
    }
    let t = steps as f64 * h;
    let expected = 1.0 + 0.1 * (omega * t).cos();
    assert_close(state.q[1], expected, 2e-4, "spring position");
    let energy = mechanical_energy(&system, &state.q, &state.v);
    assert_close(energy, energy0, 1e-5, "spring energy");
    assert!(max_phi < 1e-8, "constraint drift {max_phi:.3e}");
}

#[test]
fn simple_pendulum_period_energy_and_constraints() {
    let spec = PendulumSpec {
        length: 1.0,
        mass: 1.0,
        gravity: 9.81,
        angle: 2.0_f64.to_radians(),
    };
    let (system, mut state) = simple_pendulum(&spec);
    assert!(system.constraints(&state.q, 0.0).phi.amax() < 1e-9);
    let integrator = GeneralizedAlpha {
        rho_inf: 1.0,
        ..GeneralizedAlpha::default()
    };
    integrator.initialize(&system, &mut state).unwrap();
    let energy0 = mechanical_energy(&system, &state.q, &state.v);
    let h = 2.0e-3;
    let mut prev = frame_angle_z(&state.q.as_slice()[0..7]);
    let mut prev_t = 0.0_f64;
    let mut crossings = Vec::new();
    let mut max_phi = 0.0_f64;
    let mut energy_drift = 0.0_f64;
    for _ in 0..4000 {
        integrator.step(&system, &mut state, h).unwrap();
        let angle = frame_angle_z(&state.q.as_slice()[0..7]);
        if prev <= 0.0 && angle > 0.0 {
            let frac = -prev / (angle - prev);
            crossings.push(prev_t + frac * h);
        }
        prev = angle;
        prev_t = state.t;
        max_phi = max_phi.max(system.constraints(&state.q, state.t).phi.amax());
        energy_drift =
            energy_drift.max((mechanical_energy(&system, &state.q, &state.v) - energy0).abs());
    }
    assert!(
        crossings.len() >= 3,
        "need several periods, got {crossings:?}"
    );
    let periods: Vec<f64> = crossings.windows(2).map(|pair| pair[1] - pair[0]).collect();
    let mean = periods.iter().sum::<f64>() / periods.len() as f64;
    let expected = spec.analytical_period();
    assert_close(mean, expected, 2.0e-3, "pendulum period");
    assert!(energy_drift < 1e-4, "energy drift {energy_drift:.3e}");
    assert!(max_phi < 1e-8, "constraint drift {max_phi:.3e}");
}

#[test]
fn double_pendulum_stays_on_its_constraints() {
    let spec = DoublePendulumSpec::default();
    let (system, mut state) = double_pendulum(&spec).unwrap();
    assert!(system.constraints(&state.q, 0.0).phi.amax() < 1e-9);
    let integrator = GeneralizedAlpha {
        rho_inf: 1.0,
        ..GeneralizedAlpha::default()
    };
    integrator.initialize(&system, &mut state).unwrap();
    let energy0 = mechanical_energy(&system, &state.q, &state.v);
    let mut max_phi = 0.0_f64;
    let mut drift = 0.0_f64;
    for _ in 0..1000 {
        integrator.step(&system, &mut state, 1.0e-3).unwrap();
        max_phi = max_phi.max(system.constraints(&state.q, state.t).phi.amax());
        drift = drift.max((mechanical_energy(&system, &state.q, &state.v) - energy0).abs());
    }
    assert!(max_phi < 1e-8, "constraint drift {max_phi:.3e}");
    assert!(drift < 5e-3, "energy drift {drift:.3e} over 1 s");
}

#[test]
fn piston_series_matches_numerical_derivatives() {
    let params = EngineParams::default();
    let omega = rpm_to_omega(3000.0);
    for deg in [0.0_f64, 20.0, 90.0, 150.0, 180.0, 270.0] {
        let theta = deg.to_radians();
        let (y, v, a) =
            piston_analytical(params.crank_radius(), params.rod_length, theta, omega, 0.0);
        let eps = 1e-4;
        let yp = piston_analytical(
            params.crank_radius(),
            params.rod_length,
            theta + eps,
            0.0,
            0.0,
        )
        .0;
        let ym = piston_analytical(
            params.crank_radius(),
            params.rod_length,
            theta - eps,
            0.0,
            0.0,
        )
        .0;
        let d1 = (yp - ym) / (2.0 * eps);
        let d2 = (yp - 2.0 * y + ym) / (eps * eps);
        assert_close(v, omega * d1, 1e-4, "analytical velocity");
        assert_close(a, omega * omega * d2, 5.0e-2, "analytical acceleration");
    }
}

fn march(built: &mut mbd_core::BuiltEngine, theta: f64) {
    let omega = built.system.drives[0].omega;
    let t = theta / omega;
    // March in small increments so the π-ambiguous drive stays on the right branch.
    let step = 2.0_f64.to_radians();
    let options = SolveOptions::default();
    while built.state.t + 1e-12 < t {
        let next = (built.state.t + step / omega).min(t);
        solve_position(&built.system, &mut built.state.q, next, &options).unwrap();
        built.state.t = next;
    }
    solve_velocity(
        &built.system,
        &built.state.q,
        &mut built.state.v,
        built.state.t,
        &options,
    )
    .unwrap();
    solve_acceleration(
        &built.system,
        &built.state.q,
        &built.state.v,
        &mut built.state.a,
        built.state.t,
        &options,
    )
    .unwrap();
}

#[test]
fn engine_size_rank_and_static_reactions() {
    let params = EngineParams::default();
    let mut driven = build_kinematic(&params, rpm_to_omega(3000.0), WristModel::Spherical).unwrap();
    let driven_size = model_size(&driven.system, &driven.state.q, 0.0);
    assert_eq!(driven_size.n_coords, 21);
    assert_eq!(driven_size.n_constraints, 22);
    assert_eq!(
        driven_size.rank, 21,
        "singular values around {}",
        driven_size.singular_min
    );
    assert_eq!(driven_size.dof, 0);

    let free = build_dynamic(&params, rpm_to_omega(3000.0), WristModel::Spherical, None).unwrap();
    let free_size = model_size(&free.system, &free.state.q, 0.0);
    assert_eq!(free_size.n_constraints, 21);
    assert_eq!(
        free_size.rank, 20,
        "min singular value {}",
        free_size.singular_min
    );
    assert_eq!(free_size.dof, 1);

    let redundant = build_dynamic(&params, 0.0, WristModel::Revolute, Some(0.0)).unwrap();
    let redundant_size = model_size(&redundant.system, &redundant.state.q, 0.0);
    assert_eq!(redundant_size.n_constraints, 23);
    assert_eq!(
        redundant_size.rank, 20,
        "min singular value {}",
        redundant_size.singular_min
    );
    assert_eq!(redundant_size.dof, 1);

    // Static balance at TDC: the main bearing carries the whole weight.
    driven.system.drives[0].omega = 0.0;
    solve_velocity(
        &driven.system,
        &driven.state.q,
        &mut driven.state.v,
        0.0,
        &SolveOptions::default(),
    )
    .unwrap();
    solve_acceleration(
        &driven.system,
        &driven.state.q,
        &driven.state.v,
        &mut driven.state.a,
        0.0,
        &SolveOptions::default(),
    )
    .unwrap();
    let lambda = recover_multipliers(
        &driven.system,
        &driven.state.q,
        &driven.state.v,
        &driven.state.a,
        0.0,
    )
    .unwrap();
    let reactions = joint_reactions(&driven.system, &driven.state.q, &lambda, 0.0);
    let planar = planar_reactions(&params, 0.0, 0.0, 0.0, false);
    let weight = (params.crank_mass + params.rod_mass + params.piston_mass) * params.gravity;
    assert_close(
        planar.force_main_on_crank.y,
        weight,
        1e-8,
        "planar static bearing",
    );
    compare_reactions(&reactions, &planar, 1e-6);
}

#[test]
fn engine_kinematics_and_reactions_follow_the_slider_crank() {
    let params = EngineParams::default();
    let omega = rpm_to_omega(3000.0);
    let mut built = build_kinematic(&params, omega, WristModel::Spherical).unwrap();
    assert_jacobian(&built.system, &built.state.q, 0.0);
    solve_acceleration(
        &built.system,
        &built.state.q,
        &built.state.v,
        &mut built.state.a,
        0.0,
        &SolveOptions::default(),
    )
    .unwrap();
    for deg in [0.0_f64, 30.0, 90.0, 150.0, 210.0, 330.0] {
        let theta = deg.to_radians();
        if deg > 0.0 {
            march(&mut built, theta);
        }
        let crank = &built.state.q.as_slice()[built.system.offset(built.handles.crank)..][..7];
        let crank_v = &built.state.v.as_slice()[built.system.offset(built.handles.crank)..][..7];
        assert_close(
            wrap_to_pi(crank_angle(crank) - theta),
            0.0,
            1e-8,
            "crank angle",
        );
        assert_close(crank_omega(crank, crank_v), omega, 1e-6, "crank speed");
        let piston = built.system.offset(built.handles.piston);
        let (y, v, a) =
            piston_analytical(params.crank_radius(), params.rod_length, theta, omega, 0.0);
        assert_close(built.state.q[piston + 1], y, 1e-8, "piston position");
        assert_close(built.state.v[piston + 1], v, 1e-6, "piston velocity");
        assert_close(built.state.a[piston + 1], a, 1e-3, "piston acceleration");
        assert!(
            built.state.q[piston].abs() < 1e-9,
            "piston left the cylinder axis"
        );
        assert!(
            built.state.q[piston + 2].abs() < 1e-9,
            "piston left the plane"
        );
        let lambda = recover_multipliers(
            &built.system,
            &built.state.q,
            &built.state.v,
            &built.state.a,
            built.state.t,
        )
        .unwrap();
        let reactions = joint_reactions(&built.system, &built.state.q, &lambda, built.state.t);
        let planar = planar_reactions(&params, theta, omega, 0.0, false);
        compare_reactions(&reactions, &planar, 1e-3);
        let phi = built
            .system
            .constraints(&built.state.q, built.state.t)
            .phi
            .amax();
        assert!(phi < 1e-9, "constraint residual {phi:.3e} at {deg}°");
    }
}

#[test]
fn redundant_revolute_wrist_still_tracks_the_piston() {
    let params = EngineParams::default();
    let omega = rpm_to_omega(1500.0);
    let mut built = build_kinematic(&params, omega, WristModel::Revolute).unwrap();
    march(&mut built, 80.0_f64.to_radians());
    let theta = 80.0_f64.to_radians();
    let piston = built.system.offset(built.handles.piston);
    let (y, v, a) = piston_analytical(params.crank_radius(), params.rod_length, theta, omega, 0.0);
    assert_close(
        built.state.q[piston + 1],
        y,
        1e-8,
        "redundant-model position",
    );
    assert_close(
        built.state.v[piston + 1],
        v,
        1e-6,
        "redundant-model velocity",
    );
    assert_close(
        built.state.a[piston + 1],
        a,
        1e-3,
        "redundant-model acceleration",
    );
}

#[test]
fn indicated_torque_is_positive_and_dimensionally_plausible() {
    let torque = mean_indicated_torque(&EngineParams::default());
    // A 0.5 L single at this illustrative pressure curve produces tens of N·m, not nothing and not kN·m.
    assert!(
        torque > 20.0 && torque < 200.0,
        "mean indicated torque {torque:.3} N·m"
    );
}

fn compare_reactions(
    reactions: &[mbd_core::JointReaction],
    planar: &mbd_core::PlanarReactions,
    tol: f64,
) {
    let by_name = |name: &str| {
        reactions
            .iter()
            .find(|reaction| reaction.name == name)
            .unwrap()
    };
    let main = by_name("main_bearing").on_a.as_ref().unwrap();
    let pin = by_name("crank_pin").on_a.as_ref().unwrap();
    let wrist = by_name("wrist_pin").on_a.as_ref().unwrap();
    let cyl = by_name("cylinder").on_a.as_ref().unwrap();
    assert_vec(main.force, planar.force_main_on_crank, tol, "main bearing");
    assert_vec(pin.force, planar.force_crankpin_on_rod, tol, "crank pin");
    assert_vec(wrist.force, planar.force_wrist_on_piston, tol, "wrist pin");
    assert_vec(cyl.force, planar.force_cylinder_on_piston, tol, "cylinder");
    // Frictionless spherical wrist and frictionless guide: no moment at the marker.
    assert!(
        wrist.torque_about_point.norm() < tol.max(1e-6),
        "wrist moment {:?}",
        wrist.torque_about_point
    );
    assert!(
        cyl.torque_about_point.norm() < tol.max(1e-6),
        "guide moment {:?}",
        cyl.torque_about_point
    );
}

#[test]
fn dynamic_engine_step_keeps_the_loop_closed() {
    let params = EngineParams::default();
    let mut built =
        build_dynamic(&params, rpm_to_omega(3000.0), WristModel::Spherical, None).unwrap();
    let integrator = GeneralizedAlpha {
        rho_inf: 0.8,
        ..GeneralizedAlpha::default()
    };
    integrator
        .initialize(&built.system, &mut built.state)
        .unwrap();
    let h = 1.0e-4;
    for _ in 0..20 {
        integrator.step(&built.system, &mut built.state, h).unwrap();
    }
    let phi = built
        .system
        .constraints(&built.state.q, built.state.t)
        .phi
        .amax();
    assert!(phi < 1e-8, "dynamic constraint drift {phi:.3e}");
    let snap: DynamicsSnapshot = mbd_core::dynamics_snapshot(
        &built.system,
        &built.state.q,
        &built.state.v,
        built.state.t,
        integrator.epsilon,
    )
    .unwrap();
    assert!(
        snap.equation_inf < 1e-4,
        "Newton-Euler residual {}",
        snap.equation_inf
    );
}

#[test]
fn rk4_baumgarte_pendulum_stays_near_the_constraint() {
    let spec = PendulumSpec::default();
    let (system, mut state) = simple_pendulum(&spec);
    let energy0 = mechanical_energy(&system, &state.q, &state.v);
    let h = 1.0e-3;
    let mut max_phi = 0.0_f64;
    for _ in 0..500 {
        rk4_step(&system, &mut state, h, 1.0e-8).unwrap();
        max_phi = max_phi.max(system.constraints(&state.q, state.t).phi.amax());
    }
    assert!(max_phi < 1.0e-3, "rk4 constraint drift {max_phi:.3e}");
    let drift = (mechanical_energy(&system, &state.q, &state.v) - energy0).abs();
    assert!(drift < 1.0e-2, "rk4 energy drift {drift:.3e}");
}
