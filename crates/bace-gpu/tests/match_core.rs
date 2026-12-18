use bace_core::missile::{flyout_supported, velocity_ms, TargetState};
use bace_core::units::SConv;
use bace_core::wez::gen::aircraft;
use bace_gpu::{
    fly_aircraft_cpu, fly_cpu, launch_flyout, run_aircraft, run_flyouts, Aircraft, GpuDevice,
};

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

fn gpu_fly(gpu: &GpuDevice, state: bace_gpu::Flyout) -> bace_gpu::Flyout {
    let mut batch = [state];
    let mut left = 2_000u32;
    while batch[0].alive > 0.5 && left > 0 {
        let n = left.min(40);
        run_flyouts(gpu, &mut batch, n);
        left -= n;
    }
    batch[0]
}

#[test]
fn gpu_flyouts_match_core_outcomes() {
    let gpu = GpuDevice::open().expect("vulkan");
    let cases = [
        (25_000.0, 20.0, 180.0, true),
        (25_000.0, 4.0, 0.0, true),
        (25_000.0, 50.0, 180.0, false),
    ];
    for (alt, range, hdg, expect_hit) in cases {
        let shooter = level(alt, 0.0, 0.0, 600.0);
        let target = level(alt, -range, hdg, 600.0);
        let (hit, tof, _) = flyout_supported(shooter.pos, 0.0, shooter.vel, target, true, straight);
        assert_eq!(hit, expect_hit, "core outcome at {range} NM");
        let state = launch_flyout(
            shooter.pos.map(|v| v as f32),
            0.0,
            shooter.vel.map(|v| v as f32),
            target.pos.map(|v| v as f32),
            target.vel.map(|v| v as f32),
            true,
        );
        let mut cpu = state;
        fly_cpu(&mut cpu, 2_000);
        let gpu_state = gpu_fly(&gpu, state);
        assert_eq!(cpu.hit > 0.5, hit, "f32 cpu vs core at {range} NM");
        assert_eq!(gpu_state.hit > 0.5, hit, "gpu vs core at {range} NM");
        assert!(
            (gpu_state.time_alive - cpu.time_alive).abs() < 0.06,
            "gpu tof {} cpu {}",
            gpu_state.time_alive,
            cpu.time_alive
        );
        assert!((cpu.time_alive as f64 - tof).abs() < 0.25, "f32 {0} core {tof}", cpu.time_alive);
    }
}

#[test]
fn gpu_aircraft_matches_energy_model() {
    let gpu = GpuDevice::open().expect("vulkan");
    let mut fighter = aircraft(25_000.0, [0.0, 0.0, 0.0], 0.0);
    fighter.hdg_cmd = 90.0;
    fighter.g_cmd = 9.0;
    fighter.level_cmd = fighter.pos[1];
    let ac = Aircraft {
        pos: fighter.pos.map(|v| v as f32),
        hdg: fighter.hdg as f32,
        pitch: 0.0,
        speed: fighter.speed as f32,
        hdg_cmd: 90.0,
        level_cmd: fighter.level_cmd as f32,
        g_cmd: 9.0,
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
    let mut cpu = ac;
    fly_aircraft_cpu(&mut cpu, 200);
    let mut gpu_ac = [ac];
    run_aircraft(&gpu, &mut gpu_ac, 200);
    let core_kt = fighter.speed / SConv::KNOT2GDM_S;
    let cpu_kt = cpu.speed as f64 / SConv::KNOT2GDM_S;
    let gpu_kt = gpu_ac[0].speed as f64 / SConv::KNOT2GDM_S;
    assert!((cpu_kt - core_kt).abs() < 0.5, "f32 {cpu_kt} core {core_kt}");
    assert!((gpu_kt - cpu_kt).abs() < 0.05, "gpu {gpu_kt} f32 {cpu_kt}");
}
