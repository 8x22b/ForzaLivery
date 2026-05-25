use crate::engine_math::{pack_rgb, pack_rgb_pixels};
use crate::search_options::{MAX_ALPHA_VALUES, OVERPAINT_PROTECT_ERROR_SQ};
use crate::types::{ScoredCandidate, ShapeRecord};
use bytemuck::{bytes_of, cast_slice, Pod, Zeroable};
use std::sync::mpsc;
use wgpu::util::DeviceExt;
const MIN_SHAPE_DIM: f32 = 0.000001;
pub enum SearchBackend {
    Cpu,
    GpuPrototype(GpuBatchScorer),
}

impl SearchBackend {
    pub fn new(
        request: &str,
        width: usize,
        height: usize,
        target: &[u8],
        initial_canvas: &[u8],
        alpha_mask: Option<&[u8]>,
    ) -> Self {
        match request {
            "cpu" | "auto" => Self::Cpu,
            "gpu" => GpuBatchScorer::new(width, height, target, initial_canvas, alpha_mask)
                .map(Self::GpuPrototype)
                .unwrap_or(Self::Cpu),
            _ => Self::Cpu,
        }
    }

    pub fn name(&self) -> &str {
        match self {
            Self::Cpu => "cpu",
            Self::GpuPrototype(_) => "gpu",
        }
    }
}
pub struct GpuBatchScorer {
    width: usize,
    height: usize,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    target_buffer: wgpu::Buffer,
    canvas_buffer: wgpu::Buffer,
    params_buffer: wgpu::Buffer,
    buffers: Option<GpuBuffers>,
    alpha_present: u32,
    canvas_revision: Option<u64>,
}

impl GpuBatchScorer {
    fn new(
        width: usize,
        height: usize,
        target: &[u8],
        initial_canvas: &[u8],
        alpha_mask: Option<&[u8]>,
    ) -> Result<Self, String> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
        }))
        .map_err(|err| format!("request_adapter failed: {err}"))?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("fd6_gpu_prototype"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_defaults(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .map_err(|err| format!("request_device failed: {err}"))?;

        let target_packed = pack_target_with_alpha(target, alpha_mask);
        let canvas_packed = pack_rgb_pixels(initial_canvas);
        let alpha_present = u32::from(alpha_mask.is_some());
        let target_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fd6_gpu_target"),
            contents: cast_slice(&target_packed),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let canvas_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fd6_gpu_canvas"),
            contents: cast_slice(&canvas_packed),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fd6_gpu_params"),
            contents: bytes_of(&make_eval_params(
                width,
                height,
                0,
                alpha_present,
                &[128],
                1.0,
                0.0,
                0.0,
            )),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fd6_gpu_bind_group_layout"),
            entries: &[
                storage_layout_entry(0, true),
                storage_layout_entry(1, true),
                storage_layout_entry(2, true),
                storage_layout_entry(3, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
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
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fd6_gpu_pipeline_layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fd6_gpu_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("gpu_eval.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("fd6_gpu_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            cache: None,
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        });

        Ok(Self {
            width,
            height,
            device,
            queue,
            pipeline,
            bind_group_layout,
            target_buffer,
            canvas_buffer,
            params_buffer,
            buffers: None,
            alpha_present,
            canvas_revision: None,
        })
    }

    pub fn evaluate(
        &mut self,
        shapes: &[ShapeRecord],
        canvas_packed: &[u32],
        canvas_revision: u64,
        alpha_values: &[u8],
        overpaint_penalty: f64,
        edge_purity_penalty: f64,
        detail_boost: f64,
    ) -> Result<Vec<ScoredCandidate>, String> {
        if shapes.is_empty() {
            return Ok(Vec::new());
        }
        if self.canvas_revision != Some(canvas_revision) {
            self.queue
                .write_buffer(&self.canvas_buffer, 0, cast_slice(canvas_packed));
            self.canvas_revision = Some(canvas_revision);
        }

        let gpu_candidates: Vec<GpuCandidate> = shapes
            .iter()
            .map(|shape| GpuCandidate::from_shape(shape, self.width, self.height))
            .collect();
        let output_size = (std::mem::size_of::<GpuResult>() * gpu_candidates.len()) as u64;
        self.ensure_buffers(gpu_candidates.len());
        let buffers = self
            .buffers
            .as_ref()
            .ok_or_else(|| "GPU buffers were not initialized".to_string())?;
        self.queue
            .write_buffer(&buffers.candidate_buffer, 0, cast_slice(&gpu_candidates));
        self.queue.write_buffer(
            &self.params_buffer,
            0,
            bytes_of(&make_eval_params(
                self.width,
                self.height,
                gpu_candidates.len(),
                self.alpha_present,
                alpha_values,
                overpaint_penalty,
                edge_purity_penalty,
                detail_boost,
            )),
        );

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("fd6_gpu_encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fd6_gpu_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &buffers.bind_group, &[]);
            pass.dispatch_workgroups(gpu_candidates.len() as u32, 1, 1);
        }
        encoder.copy_buffer_to_buffer(
            &buffers.output_buffer,
            0,
            &buffers.readback_buffer,
            0,
            output_size,
        );
        self.queue.submit(Some(encoder.finish()));

        let slice = buffers.readback_buffer.slice(..output_size);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        let _ = self.device.poll(wgpu::PollType::Wait);
        rx.recv()
            .map_err(|_| "GPU readback channel closed".to_string())?
            .map_err(|err| format!("GPU readback failed: {err}"))?;

        let mapped = slice.get_mapped_range();
        let raw: Vec<GpuResult> = cast_slice(&mapped).to_vec();
        drop(mapped);
        buffers.readback_buffer.unmap();

        Ok(shapes
            .iter()
            .cloned()
            .zip(raw)
            .filter_map(|(shape, result)| result.to_scored(shape))
            .collect())
    }
    fn ensure_buffers(&mut self, capacity: usize) {
        if self
            .buffers
            .as_ref()
            .map(|buffers| buffers.capacity >= capacity)
            .unwrap_or(false)
        {
            return;
        }
        self.buffers = Some(GpuBuffers::new(
            &self.device,
            &self.bind_group_layout,
            &self.target_buffer,
            &self.canvas_buffer,
            &self.params_buffer,
            capacity.max(1),
        ));
    }
}

struct GpuBuffers {
    capacity: usize,
    candidate_buffer: wgpu::Buffer,
    output_buffer: wgpu::Buffer,
    readback_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}
impl GpuBuffers {
    fn new(
        device: &wgpu::Device,
        bind_group_layout: &wgpu::BindGroupLayout,
        target_buffer: &wgpu::Buffer,
        canvas_buffer: &wgpu::Buffer,
        params_buffer: &wgpu::Buffer,
        capacity: usize,
    ) -> Self {
        let candidate_buffer = create_buffer(
            device,
            "fd6_gpu_candidates",
            std::mem::size_of::<GpuCandidate>() as u64 * capacity as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let output_buffer = create_buffer(
            device,
            "fd6_gpu_output",
            std::mem::size_of::<GpuResult>() as u64 * capacity as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let readback_buffer = create_buffer(
            device,
            "fd6_gpu_readback",
            std::mem::size_of::<GpuResult>() as u64 * capacity as u64,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fd6_gpu_bind_group"),
            layout: bind_group_layout,
            entries: &[
                bind_group_entry(0, target_buffer),
                bind_group_entry(1, canvas_buffer),
                bind_group_entry(2, &candidate_buffer),
                bind_group_entry(3, &output_buffer),
                bind_group_entry(4, params_buffer),
            ],
        });
        Self {
            capacity,
            candidate_buffer,
            output_buffer,
            readback_buffer,
            bind_group,
        }
    }
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EvalParams {
    dims: [u32; 4],
    settings: [u32; 4],
    alpha0: [u32; 4],
    alpha1: [u32; 4],
    scoring: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuCandidate {
    params0: [f32; 4],
    params1: [f32; 4],
    bbox: [u32; 4],
    meta: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuResult {
    header: [f32; 4],
    color: [u32; 4],
    counts: [u32; 4],
}

impl GpuCandidate {
    fn from_shape(shape: &ShapeRecord, width: usize, height: usize) -> Self {
        let bbox = shape.bbox(width, height);
        match shape {
            ShapeRecord::Circle { x, y, r } => Self {
                params0: [*x as f32, *y as f32, *r as f32, 0.0],
                params1: [(*r as f32).max(MIN_SHAPE_DIM).powi(2), 0.0, 0.0, 0.0],
                bbox: [
                    bbox.x0 as u32,
                    bbox.y0 as u32,
                    bbox.x1 as u32,
                    bbox.y1 as u32,
                ],
                meta: [0, 0, 0, 0],
            },
            ShapeRecord::Ellipse { x, y, rx, ry } => Self {
                params0: [*x as f32, *y as f32, *rx as f32, *ry as f32],
                params1: [
                    inv_shape_dim(*rx as f32),
                    inv_shape_dim(*ry as f32),
                    0.0,
                    0.0,
                ],
                bbox: [
                    bbox.x0 as u32,
                    bbox.y0 as u32,
                    bbox.x1 as u32,
                    bbox.y1 as u32,
                ],
                meta: [1, 0, 0, 0],
            },
            ShapeRecord::RotatedEllipse {
                x,
                y,
                rx,
                ry,
                angle,
            } => {
                let (sin_a, cos_a) = (*angle as f32).to_radians().sin_cos();
                Self {
                    params0: [*x as f32, *y as f32, *rx as f32, *ry as f32],
                    params1: [
                        cos_a,
                        sin_a,
                        inv_shape_dim(*rx as f32),
                        inv_shape_dim(*ry as f32),
                    ],
                    bbox: [
                        bbox.x0 as u32,
                        bbox.y0 as u32,
                        bbox.x1 as u32,
                        bbox.y1 as u32,
                    ],
                    meta: [2, 0, 0, 0],
                }
            }
            ShapeRecord::Rectangle { x, y, hw, hh } => Self {
                params0: [*x as f32, *y as f32, *hw as f32, *hh as f32],
                params1: [0.0; 4],
                bbox: [
                    bbox.x0 as u32,
                    bbox.y0 as u32,
                    bbox.x1 as u32,
                    bbox.y1 as u32,
                ],
                meta: [3, 0, 0, 0],
            },
            ShapeRecord::RotatedRectangle {
                x,
                y,
                hw,
                hh,
                angle,
            } => {
                let (sin_a, cos_a) = (*angle as f32).to_radians().sin_cos();
                Self {
                    params0: [*x as f32, *y as f32, *hw as f32, *hh as f32],
                    params1: [cos_a, sin_a, 0.0, 0.0],
                    bbox: [
                        bbox.x0 as u32,
                        bbox.y0 as u32,
                        bbox.x1 as u32,
                        bbox.y1 as u32,
                    ],
                    meta: [4, 0, 0, 0],
                }
            }
            ShapeRecord::Line {
                x,
                y,
                half_len,
                half_thickness,
                angle,
            } => {
                let (sin_a, cos_a) = (*angle as f32).to_radians().sin_cos();
                Self {
                    params0: [
                        *x as f32,
                        *y as f32,
                        *half_len as f32,
                        *half_thickness as f32,
                    ],
                    params1: [cos_a, sin_a, 0.0, 0.0],
                    bbox: [
                        bbox.x0 as u32,
                        bbox.y0 as u32,
                        bbox.x1 as u32,
                        bbox.y1 as u32,
                    ],
                    meta: [6, 0, 0, 0],
                }
            }
            ShapeRecord::Triangle {
                x1,
                y1,
                x2,
                y2,
                x3,
                y3,
            } => Self {
                params0: [*x1 as f32, *y1 as f32, *x2 as f32, *y2 as f32],
                params1: [*x3 as f32, *y3 as f32, 0.0, 0.0],
                bbox: [
                    bbox.x0 as u32,
                    bbox.y0 as u32,
                    bbox.x1 as u32,
                    bbox.y1 as u32,
                ],
                meta: [5, 0, 0, 0],
            },
            ShapeRecord::GradientSquare {
                x,
                y,
                hw,
                hh,
                angle,
            } => {
                let (sin_a, cos_a) = (*angle as f32).to_radians().sin_cos();
                Self {
                    params0: [*x as f32, *y as f32, *hw as f32, *hh as f32],
                    params1: [cos_a, sin_a, 0.0, 0.0],
                    bbox: [
                        bbox.x0 as u32,
                        bbox.y0 as u32,
                        bbox.x1 as u32,
                        bbox.y1 as u32,
                    ],
                    meta: [7, 0, 0, 0],
                }
            }
            ShapeRecord::GradientTriangle {
                x,
                y,
                hw,
                hh,
                angle,
            } => {
                let (sin_a, cos_a) = (*angle as f32).to_radians().sin_cos();
                Self {
                    params0: [*x as f32, *y as f32, *hw as f32, *hh as f32],
                    params1: [cos_a, sin_a, 0.0, 0.0],
                    bbox: [
                        bbox.x0 as u32,
                        bbox.y0 as u32,
                        bbox.x1 as u32,
                        bbox.y1 as u32,
                    ],
                    meta: [8, 0, 0, 0],
                }
            }
        }
    }
}

fn inv_shape_dim(value: f32) -> f32 {
    1.0 / value.max(MIN_SHAPE_DIM)
}

impl GpuResult {
    fn to_scored(self, shape: ShapeRecord) -> Option<ScoredCandidate> {
        if self.counts[2] == 0 {
            return None;
        }
        Some(ScoredCandidate {
            shape,
            color: [
                self.color[0].min(255) as u8,
                self.color[1].min(255) as u8,
                self.color[2].min(255) as u8,
                self.color[3].clamp(1, 255) as u8,
            ],
            improvement: self.header[0] as f64,
        })
    }
}

fn make_eval_params(
    width: usize,
    height: usize,
    candidate_count: usize,
    alpha_present: u32,
    alpha_values: &[u8],
    overpaint_penalty: f64,
    edge_purity_penalty: f64,
    detail_boost: f64,
) -> EvalParams {
    let mut packed_alphas = [0u32; MAX_ALPHA_VALUES];
    let mut count = 0usize;
    for alpha in alpha_values.iter().copied().filter(|value| *value > 0) {
        if count == MAX_ALPHA_VALUES {
            break;
        }
        packed_alphas[count] = u32::from(alpha);
        count += 1;
    }
    if count == 0 {
        packed_alphas[0] = 128;
        count = 1;
    }
    EvalParams {
        dims: [
            width as u32,
            height as u32,
            candidate_count as u32,
            alpha_present,
        ],
        settings: [count as u32, 0, 0, 0],
        alpha0: [
            packed_alphas[0],
            packed_alphas[1],
            packed_alphas[2],
            packed_alphas[3],
        ],
        alpha1: [
            packed_alphas[4],
            packed_alphas[5],
            packed_alphas[6],
            packed_alphas[7],
        ],
        scoring: [
            overpaint_penalty.max(1.0) as f32,
            OVERPAINT_PROTECT_ERROR_SQ as f32,
            detail_boost.max(0.0) as f32,
            edge_purity_penalty.max(0.0) as f32,
        ],
    }
}
fn bind_group_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}
fn create_buffer(
    device: &wgpu::Device,
    label: &'static str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

fn storage_layout_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn pack_target_with_alpha(target: &[u8], alpha_mask: Option<&[u8]>) -> Vec<u32> {
    target
        .chunks_exact(3)
        .enumerate()
        .map(|(index, pixel)| {
            let alpha = alpha_mask.map(|mask| mask[index]).unwrap_or(0);
            pack_rgb(pixel[0], pixel[1], pixel[2]) | ((alpha as u32) << 24)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(left: f32, right: f32) {
        assert!((left - right).abs() < 0.00001, "{left} != {right}");
    }

    #[test]
    fn gpu_candidate_precomputes_circle_radius_sq() {
        let candidate = GpuCandidate::from_shape(
            &ShapeRecord::Circle {
                x: 10.0,
                y: 11.0,
                r: 4.0,
            },
            64,
            64,
        );

        approx_eq(candidate.params1[0], 16.0);
    }

    #[test]
    fn gpu_candidate_precomputes_rotated_shape_trig_and_inverse_axes() {
        let candidate = GpuCandidate::from_shape(
            &ShapeRecord::RotatedEllipse {
                x: 10.0,
                y: 11.0,
                rx: 4.0,
                ry: 8.0,
                angle: 90.0,
            },
            64,
            64,
        );

        approx_eq(candidate.params1[0], 0.0);
        approx_eq(candidate.params1[1], 1.0);
        approx_eq(candidate.params1[2], 0.25);
        approx_eq(candidate.params1[3], 0.125);
    }

    #[test]
    fn eval_params_pack_alpha_values_for_shader_vecs() {
        let params = make_eval_params(16, 24, 3, 0, &[96, 128, 180, 220, 255], 2.5, 0.8, 1.25);

        assert_eq!(params.dims, [16, 24, 3, 0]);
        assert_eq!(params.settings[0], 5);
        assert_eq!(params.alpha0, [96, 128, 180, 220]);
        assert_eq!(params.alpha1, [255, 0, 0, 0]);
        approx_eq(params.scoring[0], 2.5);
        approx_eq(params.scoring[1], OVERPAINT_PROTECT_ERROR_SQ as f32);
        approx_eq(params.scoring[2], 1.25);
        approx_eq(params.scoring[3], 0.8);
    }

    #[test]
    fn line_candidate_uses_rotated_rectangle_gpu_path() {
        let candidate = GpuCandidate::from_shape(
            &ShapeRecord::Line {
                x: 10.0,
                y: 11.0,
                half_len: 12.0,
                half_thickness: 1.5,
                angle: 0.0,
            },
            64,
            64,
        );

        assert_eq!(candidate.meta[0], 6);
        approx_eq(candidate.params0[2], 12.0);
        approx_eq(candidate.params0[3], 1.5);
    }

    #[test]
    fn gradient_triangle_candidate_uses_dedicated_gpu_path() {
        let candidate = GpuCandidate::from_shape(
            &ShapeRecord::GradientTriangle {
                x: 10.0,
                y: 11.0,
                hw: 12.0,
                hh: 6.0,
                angle: 90.0,
            },
            64,
            64,
        );

        assert_eq!(candidate.meta[0], 8);
        approx_eq(candidate.params0[2], 12.0);
        approx_eq(candidate.params0[3], 6.0);
        approx_eq(candidate.params1[0], 0.0);
        approx_eq(candidate.params1[1], 1.0);
    }
}
