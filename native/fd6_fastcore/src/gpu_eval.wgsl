struct CandidateInput {
  params0: vec4<f32>,
  params1: vec4<f32>,
  bbox: vec4<u32>,
  kind_data: vec4<u32>,
}

struct CandidateOutput {
  header: vec4<f32>,
  color: vec4<u32>,
  counts: vec4<u32>,
}

struct EvalParams {
  dims: vec4<u32>,
}

@group(0) @binding(0) var<storage, read> target_pixels: array<u32>;
@group(0) @binding(1) var<storage, read> canvas_pixels: array<u32>;
@group(0) @binding(2) var<storage, read> candidates: array<CandidateInput>;
@group(0) @binding(3) var<storage, read_write> results: array<CandidateOutput>;
@group(0) @binding(4) var<uniform> params: EvalParams;

const FIXED_ALPHA: u32 = 128u;
const OVERLAP_NUMERATOR: u32 = 995u;
const OVERLAP_DENOMINATOR: u32 = 1000u;
const WORKGROUP_SIZE: u32 = 128u;

var<workgroup> partial_rsum: array<f32, 128>;
var<workgroup> partial_gsum: array<f32, 128>;
var<workgroup> partial_bsum: array<f32, 128>;
var<workgroup> partial_old_error: array<f32, 128>;
var<workgroup> partial_improvement: array<f32, 128>;
var<workgroup> partial_body_count: array<u32, 128>;
var<workgroup> partial_effective_count: array<u32, 128>;
var<workgroup> shared_color: vec4<u32>;
var<workgroup> shared_counts: vec4<u32>;
var<workgroup> shared_old_error: f32;

fn unpack_r(pixel: u32) -> u32 {
  return pixel & 255u;
}

fn unpack_g(pixel: u32) -> u32 {
  return (pixel >> 8u) & 255u;
}

fn unpack_b(pixel: u32) -> u32 {
  return (pixel >> 16u) & 255u;
}

fn unpack_a(pixel: u32) -> u32 {
  return (pixel >> 24u) & 255u;
}

fn blend_channel(current: u32, source: u32) -> u32 {
  return (FIXED_ALPHA * source + (255u - FIXED_ALPHA) * current) / 255u;
}

fn edge(ax: f32, ay: f32, bx: f32, by: f32, px: f32, py: f32) -> f32 {
  return (bx - ax) * (py - ay) - (by - ay) * (px - ax);
}

fn inside_shape(shape: CandidateInput, px: u32, py: u32) -> bool {
  let x = f32(px);
  let y = f32(py);
  switch shape.kind_data.x {
    case 0u: {
      let dx = x - shape.params0.x;
      let dy = y - shape.params0.y;
      return dx * dx + dy * dy <= shape.params1.x;
    }
    case 1u: {
      let dx = x - shape.params0.x;
      let dy = y - shape.params0.y;
      let xr = dx * shape.params1.x;
      let yr = dy * shape.params1.y;
      return xr * xr + yr * yr <= 1.0;
    }
    case 2u: {
      let dx = x - shape.params0.x;
      let dy = y - shape.params0.y;
      let cos_a = shape.params1.x;
      let sin_a = shape.params1.y;
      let xr = cos_a * dx + sin_a * dy;
      let yr = -sin_a * dx + cos_a * dy;
      let nx = xr * shape.params1.z;
      let ny = yr * shape.params1.w;
      return nx * nx + ny * ny <= 1.0;
    }
    case 3u: {
      return true;
    }
    case 4u: {
      let dx = x - shape.params0.x;
      let dy = y - shape.params0.y;
      let cos_a = shape.params1.x;
      let sin_a = shape.params1.y;
      let xr = cos_a * dx + sin_a * dy;
      let yr = -sin_a * dx + cos_a * dy;
      return abs(xr) <= shape.params0.z && abs(yr) <= shape.params0.w;
    }
    case 5u: {
      let d1 = edge(shape.params0.x, shape.params0.y, shape.params0.z, shape.params0.w, x, y);
      let d2 = edge(shape.params0.z, shape.params0.w, shape.params1.x, shape.params1.y, x, y);
      let d3 = edge(shape.params1.x, shape.params1.y, shape.params0.x, shape.params0.y, x, y);
      let has_neg = d1 < 0.0 || d2 < 0.0 || d3 < 0.0;
      let has_pos = d1 > 0.0 || d2 > 0.0 || d3 > 0.0;
      return !(has_neg && has_pos);
    }
    default: {
      return false;
    }
  }
}

fn pixel_offset(x: u32, y: u32) -> u32 {
  return y * params.dims.x + x;
}

fn invalid_result() -> CandidateOutput {
  return CandidateOutput(vec4<f32>(-1000000000.0, 0.0, 0.0, 0.0), vec4<u32>(0u), vec4<u32>(0u));
}

@compute @workgroup_size(128)
fn main(
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>,
) {
  let candidate_index = workgroup_id.x;
  if candidate_index >= params.dims.z {
    return;
  }

  let shape = candidates[candidate_index];
  let lane = local_id.x;
  let bbox_width = shape.bbox.z - shape.bbox.x;
  let bbox_height = shape.bbox.w - shape.bbox.y;
  let bbox_area = bbox_width * bbox_height;
  var rsum = 0.0;
  var gsum = 0.0;
  var bsum = 0.0;
  var old_error = 0.0;
  var body_count = 0u;
  var effective_count = 0u;
  let has_alpha = params.dims.w == 1u;
  let alpha_f = f32(FIXED_ALPHA) / 255.0;
  let inv_alpha = 1.0 - alpha_f;

  for (var pixel = lane; pixel < bbox_area; pixel = pixel + WORKGROUP_SIZE) {
    let x = shape.bbox.x + (pixel % bbox_width);
    let y = shape.bbox.y + (pixel / bbox_width);
    if (!inside_shape(shape, x, y)) {
      continue;
    }
    body_count = body_count + 1u;
    let offset = pixel_offset(x, y);
    let target_px = target_pixels[offset];
    if (has_alpha && unpack_a(target_px) == 0u) {
      continue;
    }
    let current_px = canvas_pixels[offset];
    let tr = f32(unpack_r(target_px));
    let tg = f32(unpack_g(target_px));
    let tb = f32(unpack_b(target_px));
    let cr = f32(unpack_r(current_px));
    let cg = f32(unpack_g(current_px));
    let cb = f32(unpack_b(current_px));
    old_error = old_error
      + (tr - cr) * (tr - cr)
      + (tg - cg) * (tg - cg)
      + (tb - cb) * (tb - cb);
    rsum = rsum + (tr - inv_alpha * cr) / alpha_f;
    gsum = gsum + (tg - inv_alpha * cg) / alpha_f;
    bsum = bsum + (tb - inv_alpha * cb) / alpha_f;
    effective_count = effective_count + 1u;
  }

  partial_rsum[lane] = rsum;
  partial_gsum[lane] = gsum;
  partial_bsum[lane] = bsum;
  partial_old_error[lane] = old_error;
  partial_body_count[lane] = body_count;
  partial_effective_count[lane] = effective_count;
  workgroupBarrier();

  var stride = WORKGROUP_SIZE / 2u;
  loop {
    if (stride == 0u) {
      break;
    }
    if (lane < stride) {
      partial_rsum[lane] = partial_rsum[lane] + partial_rsum[lane + stride];
      partial_gsum[lane] = partial_gsum[lane] + partial_gsum[lane + stride];
      partial_bsum[lane] = partial_bsum[lane] + partial_bsum[lane + stride];
      partial_old_error[lane] = partial_old_error[lane] + partial_old_error[lane + stride];
      partial_body_count[lane] = partial_body_count[lane] + partial_body_count[lane + stride];
      partial_effective_count[lane] = partial_effective_count[lane] + partial_effective_count[lane + stride];
    }
    workgroupBarrier();
    stride = stride / 2u;
  }

  if (lane == 0u) {
    let total_body = partial_body_count[0];
    let total_effective = partial_effective_count[0];
    if (
      total_body == 0u ||
      total_effective == 0u ||
      (has_alpha && total_effective * OVERLAP_DENOMINATOR < total_body * OVERLAP_NUMERATOR)
    ) {
      shared_color = vec4<u32>(0u);
      shared_counts = vec4<u32>(0u);
      shared_old_error = 0.0;
      results[candidate_index] = invalid_result();
    } else {
      let count_f = f32(total_effective);
      shared_color = vec4<u32>(
        u32(clamp(partial_rsum[0] / count_f, 0.0, 255.0)),
        u32(clamp(partial_gsum[0] / count_f, 0.0, 255.0)),
        u32(clamp(partial_bsum[0] / count_f, 0.0, 255.0)),
        FIXED_ALPHA,
      );
      shared_counts = vec4<u32>(total_effective, total_body, 1u, 0u);
      shared_old_error = partial_old_error[0];
    }
  }
  workgroupBarrier();
  if (shared_counts.z == 0u) {
    return;
  }
  let sr = shared_color.x;
  let sg = shared_color.y;
  let sb = shared_color.z;

  var new_error = 0.0;
  for (var pixel = lane; pixel < bbox_area; pixel = pixel + WORKGROUP_SIZE) {
    let x = shape.bbox.x + (pixel % bbox_width);
    let y = shape.bbox.y + (pixel / bbox_width);
    if (!inside_shape(shape, x, y)) {
      continue;
    }
    let offset = pixel_offset(x, y);
    let target_px = target_pixels[offset];
    if (has_alpha && unpack_a(target_px) == 0u) {
      continue;
    }
    let current_px = canvas_pixels[offset];
    let tr = f32(unpack_r(target_px));
    let tg = f32(unpack_g(target_px));
    let tb = f32(unpack_b(target_px));
    let cr = unpack_r(current_px);
    let cg = unpack_g(current_px);
    let cb = unpack_b(current_px);
    let nr = f32(blend_channel(cr, sr));
    let ng = f32(blend_channel(cg, sg));
    let nb = f32(blend_channel(cb, sb));
    new_error = new_error
      + (tr - nr) * (tr - nr)
      + (tg - ng) * (tg - ng)
      + (tb - nb) * (tb - nb);
  }

  partial_improvement[lane] = new_error;
  workgroupBarrier();

  stride = WORKGROUP_SIZE / 2u;
  loop {
    if (stride == 0u) {
      break;
    }
    if (lane < stride) {
      partial_improvement[lane] = partial_improvement[lane] + partial_improvement[lane + stride];
    }
    workgroupBarrier();
    stride = stride / 2u;
  }

  if (lane == 0u) {
    results[candidate_index] = CandidateOutput(
      vec4<f32>(shared_old_error - partial_improvement[0], 0.0, 0.0, 0.0),
      shared_color,
      shared_counts,
    );
  }
}
