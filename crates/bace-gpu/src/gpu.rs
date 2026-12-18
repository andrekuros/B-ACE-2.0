//! One compute pipeline per model. State lives in a storage buffer.

use crate::model::{Aircraft, Flyout};
use std::time::Instant;

pub struct GpuDevice {
    device: wgpu::Device,
    queue: wgpu::Queue,
    missile: Pipeline,
    aircraft: Pipeline,
    pub adapter_name: String,
    pub backend: String,
}

struct Pipeline {
    pipeline: wgpu::ComputePipeline,
    bind_layout: wgpu::BindGroupLayout,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    n_outer: u32,
    count: u32,
    pad0: u32,
    pad1: u32,
}

impl GpuDevice {
    /// Open a Vulkan device. A hardware adapter is preferred. If none is
    /// present, the fallback adapter (Lavapipe, when installed) is used.
    pub fn open() -> Result<Self, String> {
        // This machine class has no /dev/dri. Point the loader at Lavapipe
        // before the instance is created so broken hardware ICDs are skipped.
        if std::env::var_os("VK_DRIVER_FILES").is_none()
            && std::fs::read_dir("/dev/dri").is_err()
            && std::path::Path::new("/usr/share/vulkan/icd.d/lvp_icd.json").exists()
        {
            std::env::set_var(
                "VK_DRIVER_FILES",
                "/usr/share/vulkan/icd.d/lvp_icd.json",
            );
        }
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .or_else(|| {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: true,
            }))
        })
        .ok_or_else(|| {
            "no Vulkan adapter. Install mesa-vulkan-drivers or set VK_DRIVER_FILES to lvp_icd.json"
                .to_string()
        })?;
        let info = adapter.get_info();
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("bace-gpu"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| e.to_string())?;
        let missile_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bace-missile"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });
        let aircraft_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bace-aircraft"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader_aircraft.wgsl").into()),
        });
        let missile = pipeline(&device, &missile_shader, "missile_main");
        let aircraft = pipeline(&device, &aircraft_shader, "aircraft_main");
        Ok(Self {
            device,
            queue,
            missile,
            aircraft,
            adapter_name: info.name,
            backend: format!("{:?}", info.backend),
        })
    }
}

fn pipeline(device: &wgpu::Device, shader: &wgpu::ShaderModule, entry: &str) -> Pipeline {
    let bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(entry),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(entry),
        bind_group_layouts: &[&bind_layout],
        push_constant_ranges: &[],
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: Some(&layout),
        module: shader,
        entry_point: entry,
        compilation_options: Default::default(),
        cache: None,
    });
    Pipeline {
        pipeline,
        bind_layout,
    }
}

fn dispatch(
    gpu: &GpuDevice,
    pipe: &Pipeline,
    bytes: &[u8],
    n_outer: u32,
    count: u32,
) -> Vec<u8> {
    let size = bytes.len() as u64;
    let storage = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("states"),
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    gpu.queue.write_buffer(&storage, 0, bytes);
    let params = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("params"),
        size: std::mem::size_of::<Params>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    gpu.queue.write_buffer(
        &params,
        0,
        bytemuck::bytes_of(&Params {
            n_outer,
            count,
            pad0: 0,
            pad1: 0,
        }),
    );
    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("batch"),
        layout: &pipe.bind_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: storage.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: params.as_entire_binding(),
            },
        ],
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipe.pipeline);
        pass.set_bind_group(0, &bind, &[]);
        let groups = count.div_ceil(64).max(1);
        pass.dispatch_workgroups(groups, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&storage, 0, &staging, 0, size);
    gpu.queue.submit(Some(encoder.finish()));
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    gpu.device.poll(wgpu::Maintain::Wait);
    rx.recv().expect("map callback").expect("map buffer");
    let out = slice.get_mapped_range().to_vec();
    staging.unmap();
    out
}

/// Step every flyout `n_outer` physics ticks (0.05 s each) on the GPU.
pub fn run_flyouts(gpu: &GpuDevice, states: &mut [Flyout], n_outer: u32) -> std::time::Duration {
    assert!(!states.is_empty());
    let t0 = Instant::now();
    let bytes = bytemuck::cast_slice::<Flyout, u8>(states);
    let out = dispatch(gpu, &gpu.missile, bytes, n_outer, states.len() as u32);
    let read: &[Flyout] = bytemuck::cast_slice(&out);
    states.copy_from_slice(read);
    t0.elapsed()
}

/// Step every aircraft `n_ticks` times at 0.05 s on the GPU.
pub fn run_aircraft(gpu: &GpuDevice, states: &mut [Aircraft], n_ticks: u32) -> std::time::Duration {
    assert!(!states.is_empty());
    let t0 = Instant::now();
    let bytes = bytemuck::cast_slice::<Aircraft, u8>(states);
    let out = dispatch(gpu, &gpu.aircraft, bytes, n_ticks, states.len() as u32);
    let read: &[Aircraft] = bytemuck::cast_slice(&out);
    states.copy_from_slice(read);
    t0.elapsed()
}
