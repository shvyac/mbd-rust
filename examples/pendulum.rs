//! Small-angle simple pendulum. The period is compared with `2π sqrt(2L / 3g)`.

use std::time::Instant;

use mbd_core::{
    frame_angle_z, mechanical_energy, model_size, simple_pendulum, GeneralizedAlpha, PendulumSpec,
};

#[allow(dead_code)]
mod plot {
    include!("support/plot.rs");
}

fn main() {
    let spec = PendulumSpec::default();
    let (system, mut state) = simple_pendulum(&spec);
    let size = model_size(&system, &state.q, 0.0);
    let integrator = GeneralizedAlpha {
        rho_inf: 1.0,
        ..GeneralizedAlpha::default()
    };
    integrator
        .initialize(&system, &mut state)
        .expect("pendulum initial acceleration");
    let energy0 = mechanical_energy(&system, &state.q, &state.v);
    let h = 2.0e-3;
    let steps = 4000;
    let mut prev = frame_angle_z(&state.q.as_slice()[0..7]);
    let mut unwrapped = prev;
    let mut prev_t = 0.0;
    let mut crossings = Vec::new();
    let mut max_phi = 0.0_f64;
    let mut energy_drift = 0.0_f64;
    let mut times = Vec::with_capacity(steps + 1);
    let mut angles = Vec::with_capacity(steps + 1);
    let mut analytical = Vec::with_capacity(steps + 1);
    let omega = std::f64::consts::TAU / spec.analytical_period();
    times.push(0.0);
    angles.push(unwrapped);
    analytical.push(spec.angle);

    let started = Instant::now();
    for _ in 0..steps {
        integrator
            .step(&system, &mut state, h)
            .expect("pendulum step");
        let angle = frame_angle_z(&state.q.as_slice()[0..7]);
        if prev <= 0.0 && angle > 0.0 {
            let frac = -prev / (angle - prev);
            crossings.push(prev_t + frac * h);
        }
        prev = angle;
        prev_t = state.t;
        unwrapped = plot::unwrap_angle(unwrapped, angle);
        times.push(state.t);
        angles.push(unwrapped);
        analytical.push(spec.angle * (omega * state.t).cos());
        max_phi = max_phi.max(system.constraints(&state.q, state.t).phi.amax());
        energy_drift =
            energy_drift.max((mechanical_energy(&system, &state.q, &state.v) - energy0).abs());
    }
    let elapsed = started.elapsed().as_secs_f64();
    let periods: Vec<f64> = crossings.windows(2).map(|pair| pair[1] - pair[0]).collect();
    let mean = periods.iter().sum::<f64>() / periods.len() as f64;
    let expected = spec.analytical_period();

    let mut rows = Vec::with_capacity(times.len());
    for i in 0..times.len() {
        rows.push(vec![times[i], angles[i], analytical[i]]);
    }
    plot::write_csv(
        "output/pendulum.csv",
        "t_s,angle_rad,small_angle_rad",
        &rows,
    );
    plot::write_svg(
        "output/figures/pendulum_angle.svg",
        "Simple pendulum, 2° release",
        "time (s)",
        "angle (rad)",
        &[
            plot::Series {
                name: "multibody",
                color: "#1f4e79",
                dash: None,
                x: times.clone(),
                y: angles,
            },
            plot::Series {
                name: "small-angle",
                color: "#c45911",
                dash: Some("6 4"),
                x: times,
                y: analytical,
            },
        ],
    );

    println!("simple pendulum");
    println!(
        "size: coords {} constraints {} rank {} dof {}",
        size.n_coords, size.n_constraints, size.rank, size.dof
    );
    println!("step h = {h:.3e} s, steps = {steps}, wall clock = {elapsed:.6} s");
    println!(
        "period: measured {mean:.6} s, analytical {expected:.6} s, |error| {:.3e} s ({:.3e} relative)",
        (mean - expected).abs(),
        (mean - expected).abs() / expected
    );
    println!("energy drift |ΔE|_max = {energy_drift:.3e} J, |Φ|_∞ max = {max_phi:.3e}");
    assert!(
        (mean - expected).abs() < 2.0e-3,
        "period error {}",
        (mean - expected).abs()
    );
    assert!(energy_drift < 1.0e-4, "energy drift {energy_drift:.3e}");
    assert!(max_phi < 1.0e-8, "constraint drift {max_phi:.3e}");
}
