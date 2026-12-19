//! Fired single-cylinder engine with a 3D HEX20 Craig-Bampton piston.

use std::time::Instant;

use nalgebra::{DVector, Vector3};
use serde::Serialize;

use mbd_core::{
    build_dynamic, build_dynamic_piston, crank_angle, crank_omega, describe_mode,
    dynamics_snapshot, joint_reactions, model_size, piston_mesh, recover_multipliers, reduce_solid,
    rpm_from_omega, rpm_to_omega, surface_quads, write_inp, write_json, Body, BuiltEngine,
    EngineParams, GeneralizedAlpha, JointReaction, PistonMeshSpec, RigidBody, State,
};

#[allow(dead_code)]
mod plot {
    include!("support/plot.rs");
}

fn main() {
    let params = EngineParams::default();
    let omega = rpm_to_omega(3000.0);
    std::fs::create_dir_all("output").expect("output directory");

    let spec = PistonMeshSpec::default();
    let mesh = piston_mesh(&spec).expect("piston mesh");
    write_inp(&mesh, std::path::Path::new("output/solid_piston_3d.inp")).expect("write inp");
    write_json(&mesh, std::path::Path::new("output/solid_piston_3d.json")).expect("write json");

    let started = Instant::now();
    let reduced = reduce_solid(mesh, 12, 8, 0.02, "solid_piston").expect("Craig-Bampton reduction");
    let reduction_seconds = started.elapsed().as_secs_f64();
    reduced
        .body
        .write_mbc(std::path::Path::new("output/solid_piston_3d.mbc"))
        .expect("write mbc");

    println!("3D HEX20 piston");
    println!(
        "nodes {}  hex elements {}  full dof {}  boundary dof {}  modal dof {}",
        reduced.mesh.n_nodes(),
        reduced.mesh.n_elements(),
        reduced.full_dof,
        reduced.boundary_dof,
        reduced.body.n_modes()
    );
    println!(
        "mass {:.5} kg  reduction {:.3} s  wrist {:?}  crown {:?}",
        reduced.body.mass(),
        reduction_seconds,
        reduced.wrist,
        reduced.crown
    );
    for (index, omega) in reduced.frequencies_rad_s.iter().enumerate() {
        let khz = omega / (2.0 * std::f64::consts::PI * 1000.0);
        let label = describe_mode(&reduced.mesh, &reduced.mode_shapes[index]);
        println!("mode {}  {:.3} kHz  ({:.1} rad/s)  {label}", index + 1, khz, omega);
    }

    let rigid = fired_rigid(&params, omega);
    let matched = fired_matched_rigid(&params, omega, &reduced);
    let flexible = fired_solid(&params, omega, &reduced);

    println!(
        "rigid catalog: steps {} revs {:.4} wall {:.3} s  rpm end {:.4}  peak side {:.3} N  main {:.3} N  wrist {:.3} N",
        rigid.steps, rigid.revs, rigid.seconds, rigid.rpm_end, rigid.peak_side, rigid.peak_main, rigid.peak_wrist
    );
    println!(
        "rigid mass-matched: steps {} revs {:.4} wall {:.3} s  rpm end {:.4}  peak side {:.3} N  main {:.3} N  wrist {:.3} N",
        matched.steps, matched.revs, matched.seconds, matched.rpm_end, matched.peak_side, matched.peak_main, matched.peak_wrist
    );
    println!(
        "solid piston: steps {} revs {:.4} integration {:.3} s  rpm end {:.4}  peak side {:.3} N  main {:.3} N  wrist {:.3} N",
        flexible.steps,
        flexible.revs,
        flexible.seconds,
        flexible.rpm_end,
        flexible.peak_side,
        flexible.peak_main,
        flexible.peak_wrist
    );
    println!(
        "vs mass-matched rigid: end rpm {:+.4}  side {:+.3} N  main {:+.3} N  wrist {:+.3} N",
        flexible.rpm_end - matched.rpm_end,
        flexible.peak_side - matched.peak_side,
        flexible.peak_main - matched.peak_main,
        flexible.peak_wrist - matched.peak_wrist
    );
    println!(
        "peak crown {:.3} um  peak skirt {:.3} um  peak |eta| {:?}",
        flexible.peak_crown_m * 1.0e6,
        flexible.peak_skirt_m * 1.0e6,
        flexible.peak_modal
    );

    write_results(&reduced, &flexible, reduction_seconds);
    println!("wrote output/solid_piston_3d.mbc and output/solid_piston_results.json");
}

struct Run {
    steps: usize,
    revs: f64,
    seconds: f64,
    rpm_end: f64,
    peak_side: f64,
    peak_main: f64,
    peak_wrist: f64,
}

struct SolidRun {
    steps: usize,
    revs: f64,
    seconds: f64,
    rpm_end: f64,
    peak_side: f64,
    peak_main: f64,
    peak_wrist: f64,
    peak_crown_m: f64,
    peak_skirt_m: f64,
    peak_modal: Vec<f64>,
    history: Vec<HistorySample>,
}

#[derive(Clone, Serialize)]
struct HistorySample {
    crank_deg: f64,
    piston_pose: [f64; 7],
    modal_amplitudes: Vec<f64>,
}

fn fired_rigid(params: &EngineParams, omega: f64) -> Run {
    let mut built = build_dynamic(params, omega, mbd_core::WristModel::Spherical, None).expect("rigid");
    integrate_rigid(&mut built)
}

fn fired_matched_rigid(
    params: &EngineParams,
    omega: f64,
    reduced: &mbd_core::SolidReduction,
) -> Run {
    let inertia = (reduced.body.integrals.j0 + reduced.body.integrals.j0.transpose()) * 0.5;
    let body = RigidBody::new("piston", reduced.body.mass(), inertia);
    let mut built = build_dynamic_piston(
        params,
        omega,
        mbd_core::WristModel::Spherical,
        None,
        Box::new(body),
        reduced.wrist,
        reduced.crown,
    )
    .expect("matched rigid");
    integrate_rigid(&mut built)
}

fn integrate_rigid(built: &mut BuiltEngine) -> Run {
    let h = 1.0e-4;
    let target = 4.0 * std::f64::consts::TAU;
    let integrator = GeneralizedAlpha {
        rho_inf: 0.0,
        configuration_tangent: true,
        max_newton: 40,
        ..GeneralizedAlpha::default()
    };
    integrator
        .initialize(&built.system, &mut built.state)
        .expect("initialize");
    let crank = built.handles.crank;
    let mut theta = 0.0;
    let mut peak_side = 0.0_f64;
    let mut peak_main = 0.0_f64;
    let mut peak_wrist = 0.0_f64;
    let mut steps = 0;
    let started = Instant::now();
    while theta < target {
        steps += 1;
        integrator
            .step(&built.system, &mut built.state, h)
            .expect("rigid step");
        let wrapped = crank_angle(built.system.body_coords(&built.state.q, crank));
        theta = plot::unwrap_angle(theta, wrapped);
        let (side, main, wrist) = reaction_peaks(built, integrator.epsilon);
        peak_side = peak_side.max(side);
        peak_main = peak_main.max(main);
        peak_wrist = peak_wrist.max(wrist);
    }
    Run {
        steps,
        revs: theta / std::f64::consts::TAU,
        seconds: started.elapsed().as_secs_f64(),
        rpm_end: rpm_from_omega(speed(built, crank)),
        peak_side,
        peak_main,
        peak_wrist,
    }
}

fn fired_solid(params: &EngineParams, omega: f64, reduced: &mbd_core::SolidReduction) -> SolidRun {
    let h = 1.0e-4;
    let target = 4.0 * std::f64::consts::TAU;
    let body = reduced.body.clone();
    let stiffness = body.stiffness.clone();
    let wrist = reduced.wrist;
    let crown = reduced.crown;
    let mut built = build_dynamic_piston(
        params,
        omega,
        mbd_core::WristModel::Spherical,
        None,
        Box::new(body),
        wrist,
        crown,
    )
    .expect("solid assembly");
    let size = model_size(&built.system, &built.state.q, 0.0);
    println!(
        "solid engine coords {} constraints {} rank {} dof {}",
        size.n_coords, size.n_constraints, size.rank, size.dof
    );
    relax_modes(
        &built.system,
        built.handles.piston,
        &mut built.state,
        &stiffness,
    );
    let integrator = GeneralizedAlpha {
        rho_inf: 0.0,
        configuration_tangent: true,
        max_newton: 40,
        ..GeneralizedAlpha::default()
    };
    integrator
        .initialize(&built.system, &mut built.state)
        .expect("solid initialize");

    let crank = built.handles.crank;
    let piston = built.handles.piston;
    let crown_nodes = reduced.mesh.node_set("CROWN").to_vec();
    let skirt_nodes = reduced.mesh.node_set("SKIRT").to_vec();
    let mut theta = 0.0;
    let mut peak_side = 0.0_f64;
    let mut peak_main = 0.0_f64;
    let mut peak_wrist = 0.0_f64;
    let mut peak_crown = 0.0_f64;
    let mut peak_skirt = 0.0_f64;
    let mut peak_modal = vec![0.0; reduced.body.n_modes()];
    let mut history = Vec::new();
    let mut steps = 0;
    let started = Instant::now();
    while theta < target {
        steps += 1;
        integrator
            .step(&built.system, &mut built.state, h)
            .unwrap_or_else(|err| panic!("solid step {steps}: {err}"));
        let wrapped = crank_angle(built.system.body_coords(&built.state.q, crank));
        theta = plot::unwrap_angle(theta, wrapped);
        let coords = built.system.body_coords(&built.state.q, piston);
        let eta = DVector::from_column_slice(&coords[7..]);
        for (mode, amplitude) in eta.iter().enumerate() {
            peak_modal[mode] = f64::max(peak_modal[mode], f64::abs(*amplitude));
        }
        peak_crown = peak_crown.max(peak_nodes(&reduced.mode_shapes, &crown_nodes, &eta));
        peak_skirt = peak_skirt.max(peak_nodes(&reduced.mode_shapes, &skirt_nodes, &eta));
        let (side, main, wrist_force) = reaction_peaks(&built, integrator.epsilon);
        peak_side = peak_side.max(side);
        peak_main = peak_main.max(main);
        peak_wrist = peak_wrist.max(wrist_force);
        if steps % 2 == 0 {
            history.push(HistorySample {
                crank_deg: theta.to_degrees(),
                piston_pose: [
                    coords[0], coords[1], coords[2], coords[3], coords[4], coords[5], coords[6],
                ],
                modal_amplitudes: eta.iter().copied().collect(),
            });
        }
    }
    SolidRun {
        steps,
        revs: theta / std::f64::consts::TAU,
        seconds: started.elapsed().as_secs_f64(),
        rpm_end: rpm_from_omega(speed(&built, crank)),
        peak_side,
        peak_main,
        peak_wrist,
        peak_crown_m: peak_crown,
        peak_skirt_m: peak_skirt,
        peak_modal,
        history,
    }
}

fn peak_nodes(modes: &[Vec<Vector3<f64>>], nodes: &[usize], eta: &DVector<f64>) -> f64 {
    let mut peak = 0.0_f64;
    for &node in nodes {
        let mut displacement = Vector3::zeros();
        for (mode, shape) in modes.iter().enumerate() {
            displacement += shape[node] * eta[mode];
        }
        peak = peak.max(displacement.norm());
    }
    peak
}

fn relax_modes(
    system: &mbd_core::System,
    piston: usize,
    state: &mut State,
    stiffness: &nalgebra::DMatrix<f64>,
) {
    let offset = system.offset(piston);
    let n_modes = stiffness.nrows();
    for _ in 0..12 {
        let snapshot = dynamics_snapshot(system, &state.q, &state.v, state.t, 1e-8).expect("relax");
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

fn reaction_peaks(built: &BuiltEngine, epsilon: f64) -> (f64, f64, f64) {
    let snapshot = dynamics_snapshot(
        &built.system,
        &built.state.q,
        &built.state.v,
        built.state.t,
        epsilon,
    )
    .expect("snapshot");
    let lambda = recover_multipliers(
        &built.system,
        &built.state.q,
        &built.state.v,
        &snapshot.acceleration,
        built.state.t,
    )
    .expect("multipliers");
    let reactions = joint_reactions(&built.system, &built.state.q, &lambda, built.state.t);
    (
        force_named(&reactions, "cylinder").x.abs(),
        force_named(&reactions, "main_bearing").norm(),
        force_named(&reactions, "wrist_pin").norm(),
    )
}

fn force_named(reactions: &[JointReaction], name: &str) -> Vector3<f64> {
    reactions
        .iter()
        .find(|reaction| reaction.name == name)
        .unwrap()
        .on_a
        .as_ref()
        .unwrap()
        .force
}

fn speed(built: &BuiltEngine, crank: usize) -> f64 {
    crank_omega(
        built.system.body_coords(&built.state.q, crank),
        built.system.body_coords(&built.state.v, crank),
    )
}

#[derive(Serialize)]
struct ResultsFile {
    reduction_seconds: f64,
    integration_seconds: f64,
    nodes: Vec<[f64; 3]>,
    hex_corners: Vec<[usize; 8]>,
    surface_quads: Vec<[usize; 4]>,
    crown: Vec<usize>,
    wrist_pin: Vec<usize>,
    skirt: Vec<usize>,
    frequencies_hz: Vec<f64>,
    mode_shapes: Vec<Vec<[f64; 3]>>,
    history: Vec<HistorySample>,
    peak_crown_m: f64,
    peak_skirt_m: f64,
}

fn write_results(reduced: &mbd_core::SolidReduction, run: &SolidRun, reduction_seconds: f64) {
    let nodes = reduced
        .mesh
        .nodes
        .iter()
        .map(|node| [node.x, node.y, node.z])
        .collect();
    let hex_corners = reduced
        .mesh
        .elements
        .iter()
        .map(|connectivity| {
            [
                connectivity[0],
                connectivity[1],
                connectivity[2],
                connectivity[3],
                connectivity[4],
                connectivity[5],
                connectivity[6],
                connectivity[7],
            ]
        })
        .collect();
    let mode_shapes = reduced
        .mode_shapes
        .iter()
        .map(|shape| shape.iter().map(|u| [u.x, u.y, u.z]).collect())
        .collect();
    let document = ResultsFile {
        reduction_seconds,
        integration_seconds: run.seconds,
        nodes,
        hex_corners,
        surface_quads: surface_quads(&reduced.mesh),
        crown: reduced.mesh.node_set("CROWN").to_vec(),
        wrist_pin: reduced.mesh.node_set("WRIST_PIN").to_vec(),
        skirt: reduced.mesh.node_set("SKIRT").to_vec(),
        frequencies_hz: reduced
            .frequencies_rad_s
            .iter()
            .map(|omega| omega / (2.0 * std::f64::consts::PI))
            .collect(),
        mode_shapes,
            history: run.history.clone(),
        peak_crown_m: run.peak_crown_m,
        peak_skirt_m: run.peak_skirt_m,
    };
    let text = serde_json::to_string(&document).expect("json");
    std::fs::write("output/solid_piston_results.json", text).expect("write results");
}
