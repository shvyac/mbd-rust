//! Single-cylinder engine: kinematic drive at 3000 rpm, then a fired dynamic run.
//!
//! The default wrist is a spherical joint. That removes the two bending
//! redundancies of an all-revolute pin set. One geometric dependency remains,
//! and the multiplier solve is Tikhonov-regularized either way. An all-revolute
//! wrist is swept as well, to show that the same solver accepts the redundant
//! model. Reactions quoted below are the minimum-norm values of the spherical
//! model, which match an independent planar Newton-Euler balance.

use std::time::Instant;

use mbd_core::{
    angular_acceleration_global, build_dynamic, build_kinematic, crank_angle, crank_omega,
    cylinder_pressure, joint_reactions, mean_indicated_torque, mechanical_energy, model_size,
    piston_analytical, planar_reactions, recover_multipliers, rpm_from_omega, rpm_to_omega,
    solve_acceleration, solve_position, solve_velocity, EngineParams, GeneralizedAlpha,
    JointReaction, ModelSize, PlanarReactions, SolveOptions, WristModel,
};

#[allow(dead_code)]
mod plot {
    include!("support/plot.rs");
}

struct LineBuffer(Vec<String>);

impl LineBuffer {
    fn new() -> Self {
        Self(Vec::new())
    }

    fn line(&mut self, line: impl AsRef<str>) {
        let line = line.as_ref();
        println!("{line}");
        self.0.push(line.to_string());
    }
}

struct Sweep {
    stations: usize,
    step_deg: f64,
    step_s: f64,
    seconds: f64,
    max_y: f64,
    max_v: f64,
    max_a: f64,
    max_reaction: f64,
    max_phi: f64,
    a_tdc: f64,
    peak_side: f64,
    peak_main: f64,
    table: Vec<String>,
}

fn main() {
    let params = EngineParams::default();
    let omega = rpm_to_omega(3000.0);
    let mut report = LineBuffer::new();
    report.line("single-cylinder engine");
    report.line(format!(
        "bore {:.1} mm, stroke {:.1} mm, rod {:.1} mm, displacement {:.2} cm^3, rod ratio λ = {:.4}",
        params.bore * 1e3,
        params.stroke * 1e3,
        params.rod_length * 1e3,
        params.displacement() * 1e6,
        params.rod_ratio()
    ));
    report.line(format!(
        "masses: crank+flywheel {:.2} kg (Izz {:.4} kg·m²), rod {:.2} kg, piston {:.2} kg",
        params.crank_mass, params.crank_izz, params.rod_mass, params.piston_mass
    ));
    let indicated = mean_indicated_torque(&params);
    report.line(format!(
        "mean indicated torque {:.6} N·m (brake set to the opposite value)",
        indicated
    ));

    let kinematic =
        build_kinematic(&params, omega, WristModel::Spherical).expect("kinematic assembly");
    print_size(
        &mut report,
        "kinematic, spherical wrist",
        &model_size(&kinematic.system, &kinematic.state.q, 0.0),
    );
    let dynamic =
        build_dynamic(&params, omega, WristModel::Spherical, None).expect("dynamic assembly");
    print_size(
        &mut report,
        "dynamic, spherical wrist",
        &model_size(&dynamic.system, &dynamic.state.q, 0.0),
    );
    let redundant =
        build_dynamic(&params, omega, WristModel::Revolute, Some(0.0)).expect("revolute assembly");
    print_size(
        &mut report,
        "dynamic, revolute wrist",
        &model_size(&redundant.system, &redundant.state.q, 0.0),
    );

    report.line("");
    report.line("case 1: constant 3000 rpm, spherical wrist");
    let spherical = sweep(&params, omega, WristModel::Spherical, true);
    print_sweep(&mut report, &spherical);
    report.line("");
    report.line("case 1b: constant 3000 rpm, all-revolute wrist (redundant)");
    let revolute = sweep(&params, omega, WristModel::Revolute, false);
    print_sweep(&mut report, &revolute);

    report.line("");
    report.line("case 2: fired engine, spherical wrist, brake = -mean indicated torque");
    let fired = run_dynamic(&params, omega);
    print_dynamic(&mut report, &fired);

    plot::write_text(
        "output/engine_summary.txt",
        &format!("{}\n", report.0.join("\n")),
    );

    assert!(
        spherical.max_y < 1e-8,
        "piston position error {}",
        spherical.max_y
    );
    assert!(
        spherical.max_v < 1e-6,
        "piston velocity error {}",
        spherical.max_v
    );
    assert!(
        spherical.max_a < 1e-3,
        "piston acceleration error {}",
        spherical.max_a
    );
    assert!(
        spherical.max_reaction < 1e-3,
        "reaction error {}",
        spherical.max_reaction
    );
    assert!(
        spherical.max_phi < 1e-9,
        "kinematic |Φ| {}",
        spherical.max_phi
    );
    assert!(
        revolute.max_y < 1e-8,
        "redundant position error {}",
        revolute.max_y
    );
    assert!(
        revolute.max_v < 1e-6,
        "redundant velocity error {}",
        revolute.max_v
    );
    assert!(
        revolute.max_a < 1e-3,
        "redundant acceleration error {}",
        revolute.max_a
    );
    assert!(fired.max_phi < 1e-8, "dynamic |Φ| {}", fired.max_phi);
    assert!(
        fired.max_reaction < 1e-2,
        "dynamic reaction error {}",
        fired.max_reaction
    );
    assert!(
        (fired.rpm_end - fired.rpm_start).abs() < 30.0,
        "rpm changed from {} to {} over a whole number of revolutions",
        fired.rpm_start,
        fired.rpm_end
    );
    assert!(
        (fired.work_gas + fired.work_brake).abs() < 2.0,
        "cycle work did not cancel: gas {} brake {}",
        fired.work_gas,
        fired.work_brake
    );
}

fn print_size(report: &mut LineBuffer, label: &str, size: &ModelSize) {
    let redundant = size.n_constraints as i64 - size.rank as i64;
    report.line(format!(
        "{label}: coords {} constraints {} rank {} dof {} redundant {} (σ_min {:.3e}, σ_max {:.3e})",
        size.n_coords,
        size.n_constraints,
        size.rank,
        size.dof,
        redundant,
        size.singular_min,
        size.singular_max
    ));
}

fn print_sweep(report: &mut LineBuffer, sweep: &Sweep) {
    report.line(format!(
        "stations {} at {:.0}°, Δt = {:.6e} s, wall clock {:.6} s",
        sweep.stations, sweep.step_deg, sweep.step_s, sweep.seconds
    ));
    report.line(format!(
        "max |y error| {:.3e} m, |v error| {:.3e} m/s, |a error| {:.3e} m/s², |reaction| {:.3e} N, |Φ|_∞ {:.3e}",
        sweep.max_y, sweep.max_v, sweep.max_a, sweep.max_reaction, sweep.max_phi
    ));
    report.line(format!(
        "piston acceleration at TDC {:.6} m/s², peak |cylinder side| {:.3} N, peak |main bearing| {:.3} N",
        sweep.a_tdc, sweep.peak_side, sweep.peak_main
    ));
    for row in &sweep.table {
        report.line(row.clone());
    }
}

struct DynamicRun {
    h: f64,
    steps: usize,
    revs: f64,
    seconds_integration: f64,
    seconds_instrumented: f64,
    mean_newton: f64,
    max_newton: usize,
    max_phi: f64,
    max_reaction: f64,
    max_y: f64,
    max_v: f64,
    max_a: f64,
    rpm_start: f64,
    rpm_end: f64,
    rpm_min: f64,
    rpm_max: f64,
    energy0: f64,
    energy_end: f64,
    work_gas: f64,
    work_brake: f64,
    equation_inf: f64,
    brake: f64,
}

fn print_dynamic(report: &mut LineBuffer, run: &DynamicRun) {
    report.line(format!(
        "h = {:.3e} s, steps = {}, revolutions = {:.4}, ρ_∞ = 1",
        run.h, run.steps, run.revs
    ));
    report.line(format!(
        "wall clock integration {:.6} s, instrumented {:.6} s, mean Newton iters {:.2}, max {}",
        run.seconds_integration, run.seconds_instrumented, run.mean_newton, run.max_newton
    ));
    report.line(format!(
        "rpm start {:.4}, end {:.4}, min {:.4}, max {:.4}",
        run.rpm_start, run.rpm_end, run.rpm_min, run.rpm_max
    ));
    report.line(format!(
        "max |Φ|_∞ {:.3e}, max |reaction vs planar| {:.3e} N",
        run.max_phi, run.max_reaction
    ));
    report.line(format!(
        "max piston |y error| {:.3e} m, |v error| {:.3e} m/s, |a error| {:.3e} m/s²",
        run.max_y, run.max_v, run.max_a
    ));
    report.line(format!(
        "energy {:.6} → {:.6} J, gas work {:.6} J, brake work {:.6} J, residual {:.3e} J",
        run.energy0,
        run.energy_end,
        run.work_gas,
        run.work_brake,
        (run.energy_end - run.energy0) - run.work_gas - run.work_brake
    ));
    report.line(format!(
        "brake {:.6} N·m, final momentum residual {:.3e}",
        run.brake, run.equation_inf
    ));
}

fn sweep(params: &EngineParams, omega: f64, wrist: WristModel, write_plots: bool) -> Sweep {
    let mut built = build_kinematic(params, omega, wrist).expect("kinematic assembly");
    let options = SolveOptions::default();
    let steps = 360;
    let dtheta = std::f64::consts::TAU / steps as f64;
    let mut rows = Vec::with_capacity(steps + 1);
    let mut deg_s = Vec::new();
    let mut a_mbd = Vec::new();
    let mut a_ref = Vec::new();
    let mut side_mbd = Vec::new();
    let mut side_ref = Vec::new();
    let mut main_mbd = Vec::new();
    let mut main_ref = Vec::new();
    let mut max_y = 0.0_f64;
    let mut max_v = 0.0_f64;
    let mut max_a = 0.0_f64;
    let mut max_reaction = 0.0_f64;
    let mut max_phi = 0.0_f64;
    let mut a_tdc = 0.0_f64;
    let mut peak_side = 0.0_f64;
    let mut peak_main = 0.0_f64;
    let mut table = Vec::new();
    let piston = built.handles.piston;

    let started = Instant::now();
    for i in 0..=steps {
        let theta = i as f64 * dtheta;
        let t = theta / omega;
        solve_position(&built.system, &mut built.state.q, t, &options).expect("position");
        built.state.t = t;
        solve_velocity(
            &built.system,
            &built.state.q,
            &mut built.state.v,
            t,
            &options,
        )
        .expect("velocity");
        solve_acceleration(
            &built.system,
            &built.state.q,
            &built.state.v,
            &mut built.state.a,
            t,
            &options,
        )
        .expect("acceleration");

        let piston_off = built.system.offset(piston);
        let (y_ref, v_ref, a_anal) =
            piston_analytical(params.crank_radius(), params.rod_length, theta, omega, 0.0);
        let y = built.state.q[piston_off + 1];
        let v = built.state.v[piston_off + 1];
        let a = built.state.a[piston_off + 1];
        max_y = max_y.max((y - y_ref).abs());
        max_v = max_v.max((v - v_ref).abs());
        max_a = max_a.max((a - a_anal).abs());
        if i == 0 {
            a_tdc = a;
        }
        let phi = built.system.constraints(&built.state.q, t).phi.amax();
        max_phi = max_phi.max(phi);
        let lambda = recover_multipliers(
            &built.system,
            &built.state.q,
            &built.state.v,
            &built.state.a,
            t,
        )
        .expect("multipliers");
        let reactions = joint_reactions(&built.system, &built.state.q, &lambda, t);
        let planar = planar_reactions(params, theta, omega, 0.0, false);
        max_reaction = max_reaction.max(force_error(&reactions, &planar));
        let side = force_named(&reactions, "cylinder").x;
        let main = force_named(&reactions, "main_bearing");
        peak_side = peak_side.max(side.abs());
        peak_main = peak_main.max(main.norm());

        let deg = i as f64;
        if write_plots {
            deg_s.push(deg);
            a_mbd.push(a);
            a_ref.push(a_anal);
            side_mbd.push(side);
            side_ref.push(planar.force_cylinder_on_piston.x);
            main_mbd.push(main.y);
            main_ref.push(planar.force_main_on_crank.y);
            rows.push(vec![
                deg,
                y,
                y_ref,
                v,
                v_ref,
                a,
                a_anal,
                main.x,
                main.y,
                planar.force_main_on_crank.x,
                planar.force_main_on_crank.y,
                force_named(&reactions, "crank_pin").x,
                force_named(&reactions, "crank_pin").y,
                planar.force_crankpin_on_rod.x,
                planar.force_crankpin_on_rod.y,
                force_named(&reactions, "wrist_pin").x,
                force_named(&reactions, "wrist_pin").y,
                planar.force_wrist_on_piston.x,
                planar.force_wrist_on_piston.y,
                side,
                planar.force_cylinder_on_piston.x,
                phi,
            ]);
        }
        if matches!(i, 0 | 30 | 90 | 180 | 270 | 360) {
            table.push(format!(
                "  {deg:>6.0}°  y {y:.6} m  v {v:>10.4} m/s  a {a:>11.3} m/s²  main ({:>8.2}, {:>8.2}) N  side {:>8.2} N",
                main.x, main.y, side
            ));
        }
    }
    let seconds = started.elapsed().as_secs_f64();

    if write_plots {
        plot::write_csv(
            "output/engine_kinematic.csv",
            "deg,y_m,y_ref_m,v_m_s,v_ref,a_m_s2,a_ref,main_x,main_y,main_x_ref,main_y_ref,pin_x,pin_y,pin_x_ref,pin_y_ref,wrist_x,wrist_y,wrist_x_ref,wrist_y_ref,side_x,side_x_ref,phi_inf",
            &rows,
        );
        plot::write_svg(
            "output/figures/engine_acceleration.svg",
            "Piston acceleration at 3000 rpm",
            "crank angle (deg)",
            "acceleration (m/s²)",
            &[
                plot::Series {
                    name: "multibody",
                    color: "#1f4e79",
                    dash: None,
                    x: deg_s.clone(),
                    y: a_mbd,
                },
                plot::Series {
                    name: "analytical",
                    color: "#c45911",
                    dash: Some("7 4"),
                    x: deg_s.clone(),
                    y: a_ref,
                },
            ],
        );
        plot::write_svg(
            "output/figures/engine_reactions.svg",
            "Joint reactions at 3000 rpm",
            "crank angle (deg)",
            "force (N)",
            &[
                plot::Series {
                    name: "main Y",
                    color: "#1f4e79",
                    dash: None,
                    x: deg_s.clone(),
                    y: main_mbd,
                },
                plot::Series {
                    name: "main Y planar",
                    color: "#1f4e79",
                    dash: Some("5 4"),
                    x: deg_s.clone(),
                    y: main_ref,
                },
                plot::Series {
                    name: "side X",
                    color: "#c45911",
                    dash: None,
                    x: deg_s.clone(),
                    y: side_mbd,
                },
                plot::Series {
                    name: "side X planar",
                    color: "#c45911",
                    dash: Some("5 4"),
                    x: deg_s,
                    y: side_ref,
                },
            ],
        );
    }

    Sweep {
        stations: steps + 1,
        step_deg: 1.0,
        step_s: dtheta / omega,
        seconds,
        max_y,
        max_v,
        max_a,
        max_reaction,
        max_phi,
        a_tdc,
        peak_side,
        peak_main,
        table,
    }
}

fn run_dynamic(params: &EngineParams, omega: f64) -> DynamicRun {
    let h = 1.0e-4;
    let revs = 4.0;
    let target = revs * std::f64::consts::TAU;

    let mut built =
        build_dynamic(params, omega, WristModel::Spherical, None).expect("dynamic assembly");
    let brake = built.brake_torque;
    let integrator = GeneralizedAlpha {
        rho_inf: 1.0,
        ..GeneralizedAlpha::default()
    };
    integrator
        .initialize(&built.system, &mut built.state)
        .expect("dynamic initial acceleration");

    let crank = built.handles.crank;
    let mut theta = 0.0_f64;
    let energy0 = mechanical_energy(&built.system, &built.state.q, &built.state.v);
    let mut work_gas = 0.0_f64;
    let mut work_brake = 0.0_f64;
    let mut power_gas_prev = gas_power(params, &built, theta);
    let mut power_brake_prev = brake * omega;
    let mut max_phi: f64;
    let mut track = MotionError::default();
    let mut newton_sum = 0;
    let mut max_newton = 0;
    let mut steps = 0_usize;
    let mut rows = Vec::new();
    let mut deg_s = Vec::new();
    let mut rpm_s = Vec::new();
    let mut pressure_s = Vec::new();

    let push_sample = |built: &mbd_core::BuiltEngine,
                       theta: f64,
                       rows: &mut Vec<Vec<f64>>,
                       deg_s: &mut Vec<f64>,
                       rpm_s: &mut Vec<f64>,
                       pressure_s: &mut Vec<f64>,
                       work_gas: f64,
                       work_brake: f64| {
        let crank_off = built.system.offset(built.handles.crank);
        let piston_off = built.system.offset(built.handles.piston);
        let rpm = rpm_from_omega(crank_omega(
            &built.state.q.as_slice()[crank_off..crank_off + 7],
            &built.state.v.as_slice()[crank_off..crank_off + 7],
        ));
        let pressure = cylinder_pressure(params, theta);
        let phi = built
            .system
            .constraints(&built.state.q, built.state.t)
            .phi
            .amax();
        deg_s.push(theta.to_degrees());
        rpm_s.push(rpm);
        pressure_s.push(pressure / 1.0e6);
        rows.push(vec![
            built.state.t,
            theta.to_degrees(),
            rpm,
            built.state.q[piston_off + 1],
            built.state.v[piston_off + 1],
            pressure,
            phi,
            mechanical_energy(&built.system, &built.state.q, &built.state.v),
            work_gas,
            work_brake,
        ]);
    };

    sample_motion(params, &built, theta, integrator.epsilon, &mut track);
    let rpm_start = rpm_now(&built, crank);
    let mut rpm_min = rpm_start;
    let mut rpm_max = rpm_start;
    max_phi = built
        .system
        .constraints(&built.state.q, built.state.t)
        .phi
        .amax();
    push_sample(
        &built,
        theta,
        &mut rows,
        &mut deg_s,
        &mut rpm_s,
        &mut pressure_s,
        work_gas,
        work_brake,
    );

    let started = Instant::now();
    while theta < target {
        steps += 1;
        if steps > 20_000 {
            panic!("crank did not reach {revs} revolutions");
        }
        let info = integrator
            .step(&built.system, &mut built.state, h)
            .expect("dynamic step");
        newton_sum += info.newton_iters;
        max_newton = max_newton.max(info.newton_iters);
        let wrapped = {
            let off = built.system.offset(crank);
            crank_angle(&built.state.q.as_slice()[off..off + 7])
        };
        theta = plot::unwrap_angle(theta, wrapped);
        let rpm = rpm_now(&built, crank);
        rpm_min = rpm_min.min(rpm);
        rpm_max = rpm_max.max(rpm);
        let phi = built
            .system
            .constraints(&built.state.q, built.state.t)
            .phi
            .amax();
        max_phi = max_phi.max(phi);
        let power_gas = gas_power(params, &built, theta);
        let power_brake = brake * crank_omega_of(&built, crank);
        work_gas += 0.5 * (power_gas_prev + power_gas) * h;
        work_brake += 0.5 * (power_brake_prev + power_brake) * h;
        power_gas_prev = power_gas;
        power_brake_prev = power_brake;
        sample_motion(params, &built, theta, integrator.epsilon, &mut track);
        if steps % 2 == 0 {
            push_sample(
                &built,
                theta,
                &mut rows,
                &mut deg_s,
                &mut rpm_s,
                &mut pressure_s,
                work_gas,
                work_brake,
            );
        }
    }
    let seconds_instrumented = started.elapsed().as_secs_f64();
    let rpm_end = rpm_now(&built, crank);
    let energy_end = mechanical_energy(&built.system, &built.state.q, &built.state.v);
    let equation_inf = mbd_core::dynamics_snapshot(
        &built.system,
        &built.state.q,
        &built.state.v,
        built.state.t,
        integrator.epsilon,
    )
    .expect("final snapshot")
    .equation_inf;

    plot::write_csv(
        "output/engine_dynamic.csv",
        "t_s,crank_deg,rpm,piston_y_m,piston_v_m_s,pressure_Pa,phi_inf,energy_J,work_gas_J,work_brake_J",
        &rows,
    );
    plot::write_svg(
        "output/figures/engine_dynamic_rpm.svg",
        "Fired engine at a mean 3000 rpm",
        "crank angle (deg)",
        "crank speed (rpm)",
        &[plot::Series {
            name: "crank speed",
            color: "#1f4e79",
            dash: None,
            x: deg_s.clone(),
            y: rpm_s,
        }],
    );
    plot::write_svg(
        "output/figures/engine_pressure.svg",
        "Cylinder pressure",
        "crank angle (deg)",
        "pressure (MPa)",
        &[plot::Series {
            name: "absolute pressure",
            color: "#833c0c",
            dash: None,
            x: deg_s,
            y: pressure_s,
        }],
    );

    let seconds_integration = time_integration_only(params, omega, h, steps);

    DynamicRun {
        h,
        steps,
        revs: theta / std::f64::consts::TAU,
        seconds_integration,
        seconds_instrumented,
        mean_newton: newton_sum as f64 / steps as f64,
        max_newton,
        max_phi,
        max_reaction: track.reaction,
        max_y: track.y,
        max_v: track.v,
        max_a: track.a,
        rpm_start,
        rpm_end,
        rpm_min,
        rpm_max,
        energy0,
        energy_end,
        work_gas,
        work_brake,
        equation_inf,
        brake,
    }
}

fn time_integration_only(params: &EngineParams, omega: f64, h: f64, steps: usize) -> f64 {
    let mut built =
        build_dynamic(params, omega, WristModel::Spherical, None).expect("retimed assembly");
    let integrator = GeneralizedAlpha {
        rho_inf: 1.0,
        ..GeneralizedAlpha::default()
    };
    integrator
        .initialize(&built.system, &mut built.state)
        .expect("retimed initial acceleration");
    let started = Instant::now();
    for _ in 0..steps {
        integrator
            .step(&built.system, &mut built.state, h)
            .expect("retimed step");
    }
    started.elapsed().as_secs_f64()
}

#[derive(Clone, Copy, Debug, Default)]
struct MotionError {
    y: f64,
    v: f64,
    a: f64,
    reaction: f64,
}

fn sample_motion(
    params: &EngineParams,
    built: &mbd_core::BuiltEngine,
    theta: f64,
    epsilon: f64,
    error: &mut MotionError,
) {
    let crank_off = built.system.offset(built.handles.crank);
    let piston_off = built.system.offset(built.handles.piston);
    // Kinematic least squares is underdetermined once the drive is removed.
    // The dynamic acceleration, not the minimum-norm one, is what the joint
    // reactions have to balance.
    let acceleration = mbd_core::dynamics_snapshot(
        &built.system,
        &built.state.q,
        &built.state.v,
        built.state.t,
        epsilon,
    )
    .expect("sample acceleration")
    .acceleration;
    let q = &built.state.q.as_slice()[crank_off..crank_off + 7];
    let v = &built.state.v.as_slice()[crank_off..crank_off + 7];
    let a = &acceleration.as_slice()[crank_off..crank_off + 7];
    let omega = crank_omega(q, v);
    let alpha = angular_acceleration_global(q, v, a).z;
    let (y_ref, v_ref, a_ref) = piston_analytical(
        params.crank_radius(),
        params.rod_length,
        theta,
        omega,
        alpha,
    );
    error.y = error.y.max((built.state.q[piston_off + 1] - y_ref).abs());
    error.v = error.v.max((built.state.v[piston_off + 1] - v_ref).abs());
    error.a = error.a.max((acceleration[piston_off + 1] - a_ref).abs());
    let lambda = recover_multipliers(
        &built.system,
        &built.state.q,
        &built.state.v,
        &acceleration,
        built.state.t,
    )
    .expect("sample multipliers");
    let reactions = joint_reactions(&built.system, &built.state.q, &lambda, built.state.t);
    let planar = planar_reactions(params, theta, omega, alpha, true);
    error.reaction = error.reaction.max(force_error(&reactions, &planar));
}

fn gas_power(params: &EngineParams, built: &mbd_core::BuiltEngine, theta: f64) -> f64 {
    let pressure = cylinder_pressure(params, theta);
    let force_y = -(pressure - params.p_crankcase) * params.piston_area();
    let piston = built.system.offset(built.handles.piston);
    force_y * built.state.v[piston + 1]
}

fn rpm_now(built: &mbd_core::BuiltEngine, crank: usize) -> f64 {
    rpm_from_omega(crank_omega_of(built, crank))
}

fn crank_omega_of(built: &mbd_core::BuiltEngine, crank: usize) -> f64 {
    let off = built.system.offset(crank);
    crank_omega(
        &built.state.q.as_slice()[off..off + 7],
        &built.state.v.as_slice()[off..off + 7],
    )
}

fn force_named(reactions: &[JointReaction], name: &str) -> nalgebra::Vector3<f64> {
    reactions
        .iter()
        .find(|reaction| reaction.name == name)
        .unwrap_or_else(|| panic!("missing joint {name}"))
        .on_a
        .as_ref()
        .unwrap_or_else(|| panic!("{name} has no body-A wrench"))
        .force
}

fn force_error(reactions: &[JointReaction], planar: &PlanarReactions) -> f64 {
    let pairs = [
        ("main_bearing", planar.force_main_on_crank),
        ("crank_pin", planar.force_crankpin_on_rod),
        ("wrist_pin", planar.force_wrist_on_piston),
        ("cylinder", planar.force_cylinder_on_piston),
    ];
    pairs
        .into_iter()
        .map(|(name, expected)| (force_named(reactions, name) - expected).norm())
        .fold(0.0, f64::max)
}
