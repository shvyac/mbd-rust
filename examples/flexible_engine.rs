//! Fired engine with a Craig-Bampton piston, plus the rigid energy balance
//! before and after the geometric-stiffness term.

use std::time::Instant;

use nalgebra::{DVector, Vector3};

use mbd_core::{
    analytical_free_free, build_dynamic, build_dynamic_piston, crank_angle, crank_omega,
    cylinder_pressure, dynamics_snapshot, euler_bernoulli_tip, joint_reactions, mechanical_energy,
    model_size, piston_modal_body, recover_multipliers, rpm_from_omega, rpm_to_omega, BeamMesh,
    BeamModel, BeamSection, BuiltEngine, EngineParams, GeneralizedAlpha, JointReaction, ModalBody,
    State, WristModel,
};

#[allow(dead_code)]
mod plot {
    include!("support/plot.rs");
}

fn main() {
    let params = EngineParams::default();
    let omega = rpm_to_omega(3000.0);
    let mut report = String::new();
    line(&mut report, "flexible piston, stage A");

    let (tip, expected) = cantilever_numbers();
    line(
        &mut report,
        &format!(
            "cantilever tip {tip:.12e} m, Euler-Bernoulli {expected:.12e} m, relative error {:.3e}",
            (tip - expected).abs() / expected
        ),
    );
    let (reduced, analytical) = free_free_numbers();
    for (index, (got, want)) in reduced.iter().zip(analytical.iter()).enumerate() {
        line(
            &mut report,
            &format!(
                "free-free mode {}  reduced {:.6} rad/s  analytical {:.6} rad/s  relative {:.3e}",
                index + 1,
                got,
                want,
                (got - want).abs() / want
            ),
        );
    }

    let before = fired_rigid(&params, omega, 1.0, false, false);
    let after = fired_rigid(&params, omega, 1.0, true, true);
    let rigid_damped = fired_rigid(&params, omega, 0.0, true, true);
    line(&mut report, &format_rigid("tangent off, rho 1", &before));
    line(&mut report, &format_rigid("tangent on, rho 1", &after));
    line(
        &mut report,
        &format_rigid("tangent on, rho 0", &rigid_damped),
    );

    let flexible = fired_flexible(&params, omega);
    line(&mut report, &format_flexible(&flexible));
    line(
        &mut report,
        &format!(
            "vs rigid rho 0: end rpm {:+.4}, min rpm {:+.4}, max rpm {:+.4}, peak |side| {:+.4} N, peak |main| {:+.4} N, peak |wrist| {:+.4} N",
            flexible.rpm_end - rigid_damped.rpm_end,
            flexible.rpm_min - rigid_damped.rpm_min,
            flexible.rpm_max - rigid_damped.rpm_max,
            flexible.peak_side - rigid_damped.peak_side,
            flexible.peak_main - rigid_damped.peak_main,
            flexible.peak_wrist - rigid_damped.peak_wrist
        ),
    );

    plot::write_text("output/flexible_summary.txt", &report);
    println!("{report}");
}

fn line(report: &mut String, text: &str) {
    report.push_str(text);
    report.push('\n');
}

struct RigidRun {
    steps: usize,
    revs: f64,
    seconds: f64,
    mean_newton: f64,
    max_newton: usize,
    energy0: f64,
    energy_end: f64,
    work_gas: f64,
    work_brake: f64,
    rpm_end: f64,
    rpm_min: f64,
    rpm_max: f64,
    max_phi: f64,
    peak_side: f64,
    peak_main: f64,
    peak_wrist: f64,
}

fn format_rigid(label: &str, run: &RigidRun) -> String {
    format!(
        "{label}: h=1e-4 steps {} revs {:.4} wall {:.4} s  newton mean {:.2} max {}  energy {:.6} -> {:.6} (rise {:.6} J)  gas {:.6} brake {:.6} residual {:.6} J  rpm end {:.4} min {:.4} max {:.4}  |Φ| {:.3e}  peak |side| {:.4} N peak |main| {:.4} N peak |wrist| {:.4} N",
        run.steps,
        run.revs,
        run.seconds,
        run.mean_newton,
        run.max_newton,
        run.energy0,
        run.energy_end,
        run.energy_end - run.energy0,
        run.work_gas,
        run.work_brake,
        run.energy_end - run.energy0 - run.work_gas - run.work_brake,
        run.rpm_end,
        run.rpm_min,
        run.rpm_max,
        run.max_phi,
        run.peak_side,
        run.peak_main,
        run.peak_wrist
    )
}

struct FlexibleRun {
    modes: usize,
    frequencies: Vec<f64>,
    size: String,
    steps: usize,
    revs: f64,
    seconds_integration: f64,
    seconds_instrumented: f64,
    mean_newton: f64,
    max_newton: usize,
    rpm_end: f64,
    rpm_min: f64,
    rpm_max: f64,
    max_phi: f64,
    peak_side: f64,
    peak_main: f64,
    peak_wrist: f64,
    peak_deformation_m: f64,
    peak_axial_m: f64,
    peak_lateral_m: f64,
    peak_modal: Vec<f64>,
    energy0: f64,
    energy_end: f64,
    work_gas: f64,
    work_brake: f64,
}

fn format_flexible(run: &FlexibleRun) -> String {
    let modes = run
        .peak_modal
        .iter()
        .enumerate()
        .map(|(i, value)| format!("η{i} {:.6e}", value))
        .collect::<Vec<_>>()
        .join(", ");
    let freqs = run
        .frequencies
        .iter()
        .map(|omega| format!("{:.3} rad/s", omega))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "flexible piston: {} modes [{}]  {}  rho 0 h=1e-4 steps {} revs {:.4}  integration {:.4} s instrumented {:.4} s  newton mean {:.2} max {}  rpm end {:.4} min {:.4} max {:.4}  |Φ| {:.3e}  peak |side| {:.4} N peak |main| {:.4} N peak |wrist| {:.4} N  peak |u| {:.6e} m axial {:.6e} m lateral {:.6e} m  peak amplitudes {modes}  energy {:.6} -> {:.6} residual {:.6} J",
        run.modes,
        freqs,
        run.size,
        run.steps,
        run.revs,
        run.seconds_integration,
        run.seconds_instrumented,
        run.mean_newton,
        run.max_newton,
        run.rpm_end,
        run.rpm_min,
        run.rpm_max,
        run.max_phi,
        run.peak_side,
        run.peak_main,
        run.peak_wrist,
        run.peak_deformation_m,
        run.peak_axial_m,
        run.peak_lateral_m,
        run.energy0,
        run.energy_end,
        run.energy_end - run.energy0 - run.work_gas - run.work_brake
    )
}

fn fired_rigid(
    params: &EngineParams,
    omega: f64,
    rho_inf: f64,
    tangent: bool,
    reactions: bool,
) -> RigidRun {
    let h = 1.0e-4;
    let target = 4.0 * std::f64::consts::TAU;
    let mut built =
        build_dynamic(params, omega, WristModel::Spherical, None).expect("rigid assembly");
    let integrator = GeneralizedAlpha {
        rho_inf,
        configuration_tangent: tangent,
        ..GeneralizedAlpha::default()
    };
    integrator
        .initialize(&built.system, &mut built.state)
        .expect("rigid initialize");
    integrate_rigid(params, &mut built, &integrator, h, target, reactions)
}

fn integrate_rigid(
    params: &EngineParams,
    built: &mut BuiltEngine,
    integrator: &GeneralizedAlpha,
    h: f64,
    target: f64,
    reactions: bool,
) -> RigidRun {
    let crank = built.handles.crank;
    let piston = built.handles.piston;
    let brake = built.brake_torque;
    let mut theta = 0.0;
    let energy0 = mechanical_energy(&built.system, &built.state.q, &built.state.v);
    let mut work_gas = 0.0;
    let mut work_brake = 0.0;
    let mut power_gas_prev = gas_power(
        &built.system,
        &built.state,
        piston,
        &Vector3::zeros(),
        params,
        theta,
    );
    let mut power_brake_prev = brake * speed(&built.system, &built.state, crank);
    let mut rpm_min = rpm_from_omega(speed(&built.system, &built.state, crank));
    let mut rpm_max = rpm_min;
    let mut max_phi = 0.0_f64;
    let mut peak_side = 0.0_f64;
    let mut peak_main = 0.0_f64;
    let mut peak_wrist = 0.0_f64;
    let mut newton_sum = 0;
    let mut max_newton = 0;
    let mut steps = 0;
    let started = Instant::now();
    while theta < target {
        steps += 1;
        let info = integrator
            .step(&built.system, &mut built.state, h)
            .expect("rigid step");
        newton_sum += info.newton_iters;
        max_newton = max_newton.max(info.newton_iters);
        let wrapped = crank_angle(built.system.body_coords(&built.state.q, crank));
        theta = plot::unwrap_angle(theta, wrapped);
        let rpm = rpm_from_omega(speed(&built.system, &built.state, crank));
        rpm_min = rpm_min.min(rpm);
        rpm_max = rpm_max.max(rpm);
        max_phi = max_phi.max(phi_inf(built));
        let power_gas = gas_power(
            &built.system,
            &built.state,
            piston,
            &Vector3::zeros(),
            params,
            theta,
        );
        let power_brake = brake * speed(&built.system, &built.state, crank);
        work_gas += 0.5 * (power_gas_prev + power_gas) * h;
        work_brake += 0.5 * (power_brake_prev + power_brake) * h;
        power_gas_prev = power_gas;
        power_brake_prev = power_brake;
        if reactions {
            let (side, main, wrist) = reaction_peaks(built, integrator.epsilon);
            peak_side = peak_side.max(side);
            peak_main = peak_main.max(main);
            peak_wrist = peak_wrist.max(wrist);
        }
    }
    RigidRun {
        steps,
        revs: theta / std::f64::consts::TAU,
        seconds: started.elapsed().as_secs_f64(),
        mean_newton: newton_sum as f64 / steps as f64,
        max_newton,
        energy0,
        energy_end: mechanical_energy(&built.system, &built.state.q, &built.state.v),
        work_gas,
        work_brake,
        rpm_end: rpm_from_omega(speed(&built.system, &built.state, crank)),
        rpm_min,
        rpm_max,
        max_phi,
        peak_side,
        peak_main,
        peak_wrist,
    }
}

fn fired_flexible(params: &EngineParams, omega: f64) -> FlexibleRun {
    let h = 1.0e-4;
    let target = 4.0 * std::f64::consts::TAU;
    let body = piston_modal_body(4, 0.02);
    let path = std::path::Path::new("output/piston.mbc");
    std::fs::create_dir_all("output").expect("output directory");
    body.write_mbc(path).expect("write piston component");
    let loaded = ModalBody::read_mbc(path).expect("read piston component");
    let frequencies: Vec<f64> = (0..loaded.n_modes())
        .map(|mode| loaded.stiffness[(mode, mode)].sqrt())
        .collect();
    let wrist = loaded
        .nodes
        .iter()
        .find(|node| node.interface)
        .unwrap()
        .position;
    let crown_node = loaded
        .nodes
        .iter()
        .find(|node| !node.interface)
        .unwrap()
        .clone();
    let crown = crown_node.position;
    let stiffness = loaded.stiffness.clone();
    let mut built = build_dynamic_piston(
        params,
        omega,
        WristModel::Spherical,
        None,
        Box::new(loaded),
        wrist,
        crown,
    )
    .expect("flexible assembly");
    let size = model_size(&built.system, &built.state.q, 0.0);
    let size_text = format!(
        "coords {} constraints {} rank {} dof {}",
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
        .expect("flexible initialize");

    let crank = built.handles.crank;
    let piston = built.handles.piston;
    let brake = built.brake_torque;
    let mut theta = 0.0;
    let energy0 = mechanical_energy(&built.system, &built.state.q, &built.state.v);
    let mut work_gas = 0.0;
    let mut work_brake = 0.0;
    let mut power_gas_prev = gas_power(&built.system, &built.state, piston, &crown, params, theta);
    let mut power_brake_prev = brake * speed(&built.system, &built.state, crank);
    let mut rpm_min = rpm_from_omega(speed(&built.system, &built.state, crank));
    let mut rpm_max = rpm_min;
    let mut max_phi = 0.0_f64;
    let mut peak_side = 0.0_f64;
    let mut peak_main = 0.0_f64;
    let mut peak_wrist = 0.0_f64;
    let mut peak_deformation = 0.0_f64;
    let mut peak_axial = 0.0_f64;
    let mut peak_lateral = 0.0_f64;
    let mut peak_modal = vec![0.0_f64; crown_node.shape.ncols()];
    let mut newton_sum = 0;
    let mut max_newton = 0;
    let mut steps = 0;
    let mut rows = Vec::new();
    let started = Instant::now();
    while theta < target {
        steps += 1;
        let info = integrator
            .step(&built.system, &mut built.state, h)
            .unwrap_or_else(|err| panic!("flexible step {steps}: {err}"));
        newton_sum += info.newton_iters;
        max_newton = max_newton.max(info.newton_iters);
        let wrapped = crank_angle(built.system.body_coords(&built.state.q, crank));
        theta = plot::unwrap_angle(theta, wrapped);
        let rpm = rpm_from_omega(speed(&built.system, &built.state, crank));
        rpm_min = rpm_min.min(rpm);
        rpm_max = rpm_max.max(rpm);
        max_phi = max_phi.max(phi_inf(&built));
        let coords = built.system.body_coords(&built.state.q, piston);
        let eta = DVector::from_column_slice(&coords[7..]);
        let disp = &crown_node.shape * &eta;
        let deformation = Vector3::new(disp[0], disp[1], disp[2]);
        peak_deformation = peak_deformation.max(deformation.norm());
        peak_axial = peak_axial.max(deformation.y.abs());
        peak_lateral = peak_lateral.max(deformation.x.hypot(deformation.z));
        for (mode, amplitude) in eta.iter().enumerate() {
            peak_modal[mode] = peak_modal[mode].max(amplitude.abs());
        }
        let power_gas = gas_power(&built.system, &built.state, piston, &crown, params, theta);
        let power_brake = brake * speed(&built.system, &built.state, crank);
        work_gas += 0.5 * (power_gas_prev + power_gas) * h;
        work_brake += 0.5 * (power_brake_prev + power_brake) * h;
        power_gas_prev = power_gas;
        power_brake_prev = power_brake;
        let (side, main, wrist_force) = reaction_peaks(&built, integrator.epsilon);
        peak_side = peak_side.max(side);
        peak_main = peak_main.max(main);
        peak_wrist = peak_wrist.max(wrist_force);
        if steps % 2 == 0 {
            rows.push(vec![
                built.state.t,
                theta.to_degrees(),
                rpm,
                deformation.norm(),
                deformation.y,
                eta.amax(),
            ]);
        }
    }
    let seconds_instrumented = started.elapsed().as_secs_f64();
    plot::write_csv(
        "output/flexible_engine.csv",
        "t_s,crank_deg,rpm,crown_deformation_m,axial_m,max_modal",
        &rows,
    );
    let degrees: Vec<f64> = rows.iter().map(|row| row[1]).collect();
    let microns: Vec<f64> = rows.iter().map(|row| row[3] * 1.0e6).collect();
    plot::write_svg(
        "output/figures/flexible_deformation.svg",
        "Piston crown deformation",
        "crank angle (deg)",
        "deformation (µm)",
        &[plot::Series {
            name: "crown |u|",
            color: "#1f4e79",
            dash: None,
            x: degrees,
            y: microns,
        }],
    );

    let seconds_integration = time_flexible(params, omega, h, steps, wrist, crown);
    FlexibleRun {
        modes: frequencies.len(),
        frequencies,
        size: size_text,
        steps,
        revs: theta / std::f64::consts::TAU,
        seconds_integration,
        seconds_instrumented,
        mean_newton: newton_sum as f64 / steps as f64,
        max_newton,
        rpm_end: rpm_from_omega(speed(&built.system, &built.state, crank)),
        rpm_min,
        rpm_max,
        max_phi,
        peak_side,
        peak_main,
        peak_wrist,
        peak_deformation_m: peak_deformation,
        peak_axial_m: peak_axial,
        peak_lateral_m: peak_lateral,
        peak_modal,
        energy0,
        energy_end: mechanical_energy(&built.system, &built.state.q, &built.state.v),
        work_gas,
        work_brake,
    }
}

fn time_flexible(
    params: &EngineParams,
    omega: f64,
    h: f64,
    steps: usize,
    wrist: Vector3<f64>,
    crown: Vector3<f64>,
) -> f64 {
    let body = ModalBody::read_mbc(std::path::Path::new("output/piston.mbc")).expect("reload");
    let stiffness = body.stiffness.clone();
    let mut built = build_dynamic_piston(
        params,
        omega,
        WristModel::Spherical,
        None,
        Box::new(body),
        wrist,
        crown,
    )
    .expect("retime");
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
        .expect("retime initialize");
    let started = Instant::now();
    for _ in 0..steps {
        integrator
            .step(&built.system, &mut built.state, h)
            .expect("retime step");
    }
    started.elapsed().as_secs_f64()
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
        let snapshot =
            dynamics_snapshot(system, &state.q, &state.v, state.t, 1e-8).expect("modal relaxation");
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

fn gas_power(
    system: &mbd_core::System,
    state: &State,
    piston: usize,
    crown: &Vector3<f64>,
    params: &EngineParams,
    theta: f64,
) -> f64 {
    let pressure = cylinder_pressure(params, theta);
    let force_y = -(pressure - params.p_crankcase) * params.piston_area();
    let velocity = system.bodies[piston].point_velocity(
        system.body_coords(&state.q, piston),
        system.body_coords(&state.v, piston),
        crown,
    );
    force_y * velocity.y
}

fn speed(system: &mbd_core::System, state: &State, crank: usize) -> f64 {
    crank_omega(
        system.body_coords(&state.q, crank),
        system.body_coords(&state.v, crank),
    )
}

fn phi_inf(built: &BuiltEngine) -> f64 {
    built
        .system
        .constraints(&built.state.q, built.state.t)
        .phi
        .amax()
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
        .unwrap_or_else(|| panic!("missing {name}"))
        .on_a
        .as_ref()
        .unwrap_or_else(|| panic!("{name} has no wrench"))
        .force
}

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

fn cantilever_numbers() -> (f64, f64) {
    let section = rectangle();
    let length = 0.8;
    let model = BeamModel::assemble(BeamMesh::along_y(length, 4, section, true));
    let force = 1000.0;
    let tip = model.cantilever_tip(Vector3::new(force, 0.0, 0.0)).x;
    let expected = euler_bernoulli_tip(force, length, section.young, section.i_z);
    (tip, expected)
}

fn free_free_numbers() -> (Vec<f64>, Vec<f64>) {
    let section = rectangle();
    let length = 1.0;
    let model = BeamModel::assemble(BeamMesh::along_y(length, 16, section, false));
    let last = model.mesh.nodes.len() - 1;
    let mut boundary = Vec::new();
    for node in [0, last] {
        boundary.extend((0..6).map(|dof| node * 6 + dof));
    }
    let basis =
        mbd_core::reduction::craig_bampton_basis(&model.stiffness, &model.mass, &boundary, 8);
    let (frequencies, _) =
        mbd_core::reduction::free_flexible_modes(&model.stiffness, &model.mass, &basis, 3);
    let mu = section.density * section.area;
    let weak = analytical_free_free(length, section.young, section.i_z.min(section.i_y), mu, 2);
    let strong = analytical_free_free(length, section.young, section.i_z.max(section.i_y), mu, 1);
    let mut expected = vec![weak[0], strong[0], weak[1]];
    expected.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (frequencies, expected)
}
