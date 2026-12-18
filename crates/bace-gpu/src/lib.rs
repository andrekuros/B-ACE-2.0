//! Vulkan compute batch for the generic missile and the energy aircraft.
//!
//! `bace-core` stays the f64 reference. This crate steps many independent
//! flyouts and aircraft ticks in one dispatch. On a machine with no hardware
//! GPU the same shader runs through Lavapipe (Mesa's software Vulkan).

mod gpu;
mod model;

pub use gpu::{run_aircraft, run_flyouts, GpuDevice};
pub use model::{fly_aircraft_cpu, fly_cpu, launch_flyout, miss_name, Aircraft, Flyout};
