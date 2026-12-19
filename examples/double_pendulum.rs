//! Double pendulum released from rest. Checks constraint drift and energy.

use std::time::Instant;

use mbd_core::{
    double_pendulum, frame_angle_z, mechanical_energy, model_size, DoublePendulumSpec,
    GeneralizedAlpha,
};

#[allow(dead_code)]
mod plot {
    include!("support/plot.rs");
}

fn main() {
    let spec = DoublePendulumSpec::default();
    let (system, mut state) = double_pendulum(&spec).expect("assemble double pendulum");
    let size = model_size(&system, &state.q, 0.0);
    let integrator = GeneralizedAlpha {
        rho_inf: 1.0,
        ..GeneralizedAlpha::default()
    };
    integrator
        .initialize(&system, &mut state)
        .expect("double-pendulum initial acceleration");
    let energy0 = mechanical_energy(&system, &state.q, &state.v);
    let h = 1.0e-3;
    let steps = 4000;
    let mut times = Vec::with_capacity(steps + 1);
    let mut upper = Vec::with_capacity(steps + 1);
    let mut lower = Vec::with_capacity(steps + 1);
    let mut energy = Vec::with_capacity(steps + 1);
    let mut phi = Vec::with_capacity(steps + 1);
    let mut upper_angle = frame_angle_z(&state.q.as_slice()[0..7]);
    let mut lower_angle = frame_angle_z(&state.q.as_slice()[7..14]);
    let mut max_phi = 0.0_f64;
    let mut energy_drift = 0.0_f64;

    let push = |times: &mut Vec<f64>,
                upper: &mut Vec<f64>,
                lower: &mut Vec<f64>,
                energy: &mut Vec<f64>,
                phi: &mut Vec<f64>,
                t: f64,
                upper_angle: f64,
                lower_angle: f64,
                energy_now: f64,
                phi_now: f64| {
        times.push(t);
        upper.push(upper_angle);
        lower.push(lower_angle);
        energy.push(energy_now);
        phi.push(phi_now);
    };
    push(
        &mut times,
        &mut upper,
        &mut lower,
        &mut energy,
        &mut phi,
        0.0,
        upper_angle,
        lower_angle,
        energy0,
        0.0,
    );

    let started = Instant::now();
    for _ in 0..steps {
        integrator
            .step(&system, &mut state, h)
            .expect("double-pendulum step");
        upper_angle = plot::unwrap_angle(upper_angle, frame_angle_z(&state.q.as_slice()[0..7]));
        lower_angle = plot::unwrap_angle(lower_angle, frame_angle_z(&state.q.as_slice()[7..14]));
        let phi_now = system.constraints(&state.q, state.t).phi.amax();
        let energy_now = mechanical_energy(&system, &state.q, &state.v);
        max_phi = max_phi.max(phi_now);
        energy_drift = energy_drift.max((energy_now - energy0).abs());
        push(
            &mut times,
            &mut upper,
            &mut lower,
            &mut energy,
            &mut phi,
            state.t,
            upper_angle,
            lower_angle,
            energy_now,
            phi_now,
        );
    }
    let elapsed = started.elapsed().as_secs_f64();

    let mut rows = Vec::with_capacity(times.len());
    for i in 0..times.len() {
        rows.push(vec![times[i], upper[i], lower[i], energy[i], phi[i]]);
    }
    plot::write_csv(
        "output/double_pendulum.csv",
        "t_s,upper_rad,lower_rad,energy_J,phi_inf",
        &rows,
    );
    plot::write_svg(
        "output/figures/double_pendulum.svg",
        "Double pendulum from 30° and -20°",
        "time (s)",
        "angle from downward (rad)",
        &[
            plot::Series {
                name: "upper",
                color: "#1f4e79",
                dash: None,
                x: times.clone(),
                y: upper,
            },
            plot::Series {
                name: "lower",
                color: "#c45911",
                dash: None,
                x: times,
                y: lower,
            },
        ],
    );

    println!("double pendulum");
    println!(
        "size: coords {} constraints {} rank {} dof {}",
        size.n_coords, size.n_constraints, size.rank, size.dof
    );
    println!("step h = {h:.3e} s, steps = {steps}, wall clock = {elapsed:.6} s");
    println!("energy drift |ΔE|_max = {energy_drift:.3e} J, |Φ|_∞ max = {max_phi:.3e}");
    assert!(max_phi < 1.0e-7, "constraint drift {max_phi:.3e}");
    assert!(energy_drift < 5.0e-2, "energy drift {energy_drift:.3e}");
}
