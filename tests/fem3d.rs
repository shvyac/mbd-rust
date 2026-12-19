//! Solid hex checks: HEX20 bending, free-free frequencies, mesh import, rigid limit.

use std::path::PathBuf;

use nalgebra::{DVector, Vector3};

use mbd_core::{
    brick_mesh, build_dynamic_piston, cantilever_tip_deflection, crank_angle, crank_omega,
    euler_bernoulli_tip, free_free_modes, parse_inp, piston_mesh, read_inp, reduce_solid,
    rpm_to_omega, write_inp, write_json, Body, EngineParams, GeneralizedAlpha, HexType, MassKind,
    PistonMeshSpec, RigidBody, SolidMaterial, SolidModel, WristModel,
};

fn temp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(name)
}

#[test]
fn hex20_cantilever_matches_euler_bernoulli() {
    let length = 0.40;
    let height = 0.016;
    let width = 0.020;
    let mesh = brick_mesh(
        Vector3::zeros(),
        Vector3::new(length, height, width),
        [8, 1, 1],
        true,
        SolidMaterial::aluminum(),
    );
    assert_eq!(mesh.element_type, HexType::Hex20);
    let model = SolidModel::assemble(mesh, MassKind::Consistent).unwrap();
    let force = 200.0;
    let tip = cantilever_tip_deflection(&model, Vector3::new(0.0, -force, 0.0)).unwrap();
    let inertia = width * height.powi(3) / 12.0;
    let expected = euler_bernoulli_tip(force, length, 70.0e9, inertia);
    let error = (tip.y.abs() - expected).abs() / expected;
    assert!(
        error < 0.03,
        "HEX20 tip {} m, Euler-Bernoulli {} m, relative {error:.3e}",
        tip.y.abs(),
        expected
    );
    assert!(tip.x.abs() < 0.05 * tip.y.abs(), "axial leak {}", tip.x);
}

#[test]
fn hex20_free_free_beam_has_six_rigid_modes_and_beam_frequencies() {
    let length = 0.40;
    let side = 0.016;
    let mesh = brick_mesh(
        Vector3::new(0.0, -0.5 * side, -0.5 * side),
        Vector3::new(length, side, side),
        [8, 1, 1],
        true,
        SolidMaterial::aluminum(),
    );
    let model = SolidModel::assemble(mesh, MassKind::Consistent).unwrap();
    let (omega2, _) = free_free_modes(&model, 18).unwrap();
    let mut frequencies: Vec<f64> = omega2.iter().map(|value| value.max(0.0).sqrt()).collect();
    frequencies.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let rigid = frequencies.iter().filter(|omega| **omega < 50.0).count();
    assert!(
        rigid >= 6,
        "expected 6 rigid modes, got {rigid} below 50 rad/s: {frequencies:?}"
    );
    let elastic: Vec<f64> = frequencies
        .iter()
        .copied()
        .filter(|omega| *omega >= 50.0)
        .collect();
    assert!(elastic.len() >= 3, "elastic modes {elastic:?}");

    let inertia = side * side.powi(3) / 12.0;
    let area = side * side;
    let mu = 2700.0 * area;
    let beta_l = 4.730_040_74;
    let bending = beta_l * beta_l * (70.0e9 * inertia / mu).sqrt() / (length * length);
    let axial = std::f64::consts::PI / length * f64::sqrt(70.0e9 / 2700.0);
    let bending_error = (elastic[0] - bending).abs() / bending;
    assert!(
        bending_error < 0.08,
        "first bending {} rad/s vs Euler-Bernoulli {bending} rad/s, relative {bending_error:.3e}",
        elastic[0]
    );
    // Square section: the second bending plane is degenerate with the first.
    let second_error = (elastic[1] - bending).abs() / bending;
    assert!(
        second_error < 0.08,
        "second bending {} vs {bending}, relative {second_error:.3e}",
        elastic[1]
    );
    let axial_error = elastic
        .iter()
        .map(|omega| (omega - axial).abs() / axial)
        .fold(f64::INFINITY, f64::min);
    assert!(
        axial_error < 0.08,
        "no free-free axial mode near {axial} rad/s; elastic {elastic:?}"
    );
}

#[test]
fn calculix_inp_round_trip_keeps_c3d8_and_c3d20_sets() {
    for hex20 in [false, true] {
        let spec = PistonMeshSpec {
            hex20,
            square_divisions: 1,
            radial_divisions: 1,
            axial_divisions: 4,
            ..PistonMeshSpec::default()
        };
        let mesh = piston_mesh(&spec).unwrap();
        let path = temp_path(if hex20 {
            "mbd-piston-c3d20.inp"
        } else {
            "mbd-piston-c3d8.inp"
        });
        write_inp(&mesh, &path).unwrap();
        let loaded = read_inp(&path).unwrap();
        assert_eq!(loaded.element_type, mesh.element_type);
        assert_eq!(loaded.n_nodes(), mesh.n_nodes());
        assert_eq!(loaded.n_elements(), mesh.n_elements());
        assert_eq!(loaded.node_set("CROWN").len(), mesh.node_set("CROWN").len());
        assert_eq!(
            loaded.node_set("WRIST_PIN").len(),
            mesh.node_set("WRIST_PIN").len()
        );
        assert!((loaded.material.young - mesh.material.young).abs() < 1.0);
        assert!((loaded.material.density - mesh.material.density).abs() < 1e-9);
        let text = std::fs::read_to_string(&path).unwrap();
        let parsed = parse_inp(&text).unwrap();
        assert_eq!(parsed.n_elements(), mesh.n_elements());
        let json_path = temp_path(if hex20 {
            "mbd-piston-hex20.json"
        } else {
            "mbd-piston-hex8.json"
        });
        write_json(&mesh, &json_path).unwrap();
        let from_json = mbd_core::read_json(&json_path).unwrap();
        assert_eq!(from_json.n_nodes(), mesh.n_nodes());
        assert_eq!(from_json.node_set("SKIRT").len(), mesh.node_set("SKIRT").len());
    }
    let generated = parse_inp(
        "*NODE\n1,0,0,0\n2,1,0,0\n3,1,1,0\n4,0,1,0\n5,0,0,1\n6,1,0,1\n7,1,1,1\n8,0,1,1\n\
         *ELEMENT, TYPE=C3D8\n1,1,2,3,4,5,6,7,8\n\
         *NSET, NSET=CROWN, GENERATE\n1,4,1\n\
         *ELASTIC\n70.0e9, 0.33\n*DENSITY\n2700.\n",
    )
    .unwrap();
    assert_eq!(generated.node_set("CROWN"), &[0, 1, 2, 3]);
}

#[test]
fn stiff_solid_piston_matches_a_rigid_piston() {
    let spec = PistonMeshSpec {
        hex20: false,
        ..PistonMeshSpec::default()
    };
    let mesh = piston_mesh(&spec).unwrap();
    let mut reduced = reduce_solid(mesh, 6, 4, 0.0, "solid_piston").unwrap();
    reduced.body.stiffness *= 1.0e6;
    let wrist = reduced.wrist;
    let crown = reduced.crown;
    let inertia = (reduced.body.integrals.j0 + reduced.body.integrals.j0.transpose()) * 0.5;
    let rigid = RigidBody::new("piston", reduced.body.mass(), inertia);
    let params = EngineParams::default();
    let omega = rpm_to_omega(3000.0);
    let flexible = build_dynamic_piston(
        &params,
        omega,
        WristModel::Spherical,
        Some(0.0),
        Box::new(reduced.body),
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
