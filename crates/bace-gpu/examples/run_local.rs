//! Run the GPU missile and aircraft models on this machine and print the match
//! against bace-core.

use bace_core::missile::{flyout_supported, velocity_ms, TargetState};
use bace_core::units::SConv;
use bace_core::wez::gen::aircraft;
use bace_gpu::{fly_aircraft_cpu, fly_cpu, launch_flyout, miss_name, run_aircraft, run_flyouts, Aircraft, GpuDevice};
use std::time::Instant;

fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn scale(a: [f64; 3], k: f64) -> [f64; 3] {
    [a[0] * k, a[1] * k, a[2] * k]
}

fn level(alt_ft: f64, z_nm: f64, hdg: f64, kt: f64) -> TargetState {
    TargetState {
        pos: [0.0, alt_ft * SConv::FT2GDM, z_nm * SConv::NM2GDM],
        vel: velocity_ms(hdg, 0.0, kt * SConv::KNOT2GDM_S),
        alive: true,
    }
}

fn straight(dt: f64, t: &TargetState) -> TargetState {
    TargetState {
        pos: add(t.pos, scale(t.vel, dt / SConv::GDM2M)),
        ..*t
    }
}

fn main() {
    let gpu = GpuDevice::open().expect("Vulkan device");
    println!("adapter: {} ({})", gpu.adapter_name, gpu.backend);

    let cases = [
        ("head-on 20 NM", 25_000.0, 20.0, 180.0),
        ("tail 4 NM", 25_000.0, 4.0, 0.0),
        ("head-on 50 NM", 25_000.0, 50.0, 180.0),
    ];
    println!("\n{:<16} {:>8} {:>8} {:>10} {:>10}", "case", "core", "gpu", "core_s", "gpu_s");
    for (name, alt, range, hdg) in cases {
        let shooter = level(alt, 0.0, 0.0, 600.0);
        let target = level(alt, -range, hdg, 600.0);
        let (hit, tof, cause) = flyout_supported(
            shooter.pos,
            0.0,
            shooter.vel,
            target,
            true,
            straight,
        );
        let gpu_state = launch_flyout(
            shooter.pos.map(|v| v as f32),
            0.0,
            shooter.vel.map(|v| v as f32),
            target.pos.map(|v| v as f32),
            target.vel.map(|v| v as f32),
            true,
        );
        let mut cpu = gpu_state;
        fly_cpu(&mut cpu, 2_000);
        let mut batch = [gpu_state];
        let mut left = 2_000u32;
        while batch[0].alive > 0.5 && left > 0 {
            let n = left.min(40);
            run_flyouts(&gpu, &mut batch, n);
            left -= n;
        }
        let gpu_state = batch[0];
        let gpu_hit = gpu_state.hit > 0.5;
        println!(
            "{:<16} {:>8} {:>8} {:>10.2} {:>10.2}  {}",
            name,
            if hit { "hit" } else { "miss" },
            if gpu_hit { "hit" } else { "miss" },
            tof,
            gpu_state.time_alive,
            if hit { "" } else { &cause }
        );
        let _ = miss_name(cpu.miss);
    }

    let n = 128usize;
    let shooter = level(25_000.0, 0.0, 0.0, 600.0);
    let target = level(25_000.0, -20.0, 180.0, 600.0);
    let seed = launch_flyout(
        shooter.pos.map(|v| v as f32),
        0.0,
        shooter.vel.map(|v| v as f32),
        target.pos.map(|v| v as f32),
        target.vel.map(|v| v as f32),
        true,
    );
    let mut cpu_batch = vec![seed; n];
    let t0 = Instant::now();
    for m in &mut cpu_batch {
        fly_cpu(m, 2_000);
    }
    let cpu_s = t0.elapsed().as_secs_f64();

    let mut gpu_batch = vec![seed; n];
    let t1 = Instant::now();
    let mut left = 2_000u32;
    while gpu_batch.iter().any(|m| m.alive > 0.5) && left > 0 {
        let n_outer = left.min(80);
        run_flyouts(&gpu, &mut gpu_batch, n_outer);
        left -= n_outer;
    }
    let gpu_s = t1.elapsed().as_secs_f64();
    let hits = gpu_batch.iter().filter(|m| m.hit > 0.5).count();
    println!(
        "\nbatch of {n} head-on flyouts: cpu f32 {cpu_s:.3} s, gpu {gpu_s:.3} s, gpu hits {hits}/{n}"
    );

    let mut fighter = aircraft(25_000.0, [0.0, 0.0, 0.0], 0.0);
    fighter.hdg_cmd = 90.0;
    fighter.g_cmd = 9.0;
    fighter.level_cmd = fighter.pos[1];
    let ac = Aircraft {
        pos: fighter.pos.map(|v| v as f32),
        hdg: fighter.hdg as f32,
        pitch: fighter.pitch as f32,
        speed: fighter.speed as f32,
        hdg_cmd: fighter.hdg_cmd as f32,
        level_cmd: fighter.level_cmd as f32,
        g_cmd: fighter.g_cmd as f32,
        max_speed: fighter.max_speed as f32,
        max_g: fighter.max_g as f32,
        max_level: fighter.max_level as f32,
        min_level: fighter.min_level as f32,
        pad0: 0.0,
        pad1: 0.0,
        pad2: 0.0,
    };
    for _ in 0..200 {
        fighter.physics_tick(0.05);
    }
    let mut cpu_ac = ac;
    fly_aircraft_cpu(&mut cpu_ac, 200);
    let mut gpu_ac = [ac];
    run_aircraft(&gpu, &mut gpu_ac, 200);
    println!(
        "energy aircraft 10 s at 9 g: core speed {:.2} kt, f32 {:.2} kt, gpu {:.2} kt",
        fighter.speed / SConv::KNOT2GDM_S,
        cpu_ac.speed / SConv::KNOT2GDM_S as f32,
        gpu_ac[0].speed / SConv::KNOT2GDM_S as f32
    );
}
