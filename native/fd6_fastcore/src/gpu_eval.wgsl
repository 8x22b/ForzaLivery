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
const DEG_TO_RAD: f32 = 0.017453292519943295;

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
      let radius = max(shape.params0.z, 0.000001);
      return dx * dx + dy * dy <= radius * radius;
    }
    case 1u: {
      let dx = x - shape.params0.x;
      let dy = y - shape.params0.y;
      let rx = max(shape.params0.z, 0.000001);
      let ry = max(shape.params0.w, 0.000001);
      return (dx / rx) * (dx / rx) + (dy / ry) * (dy / ry) <= 1.0;
    }
    case 2u: {
      let dx = x - shape.params0.x;
      let dy = y - shape.params0.y;
      let angle = shape.params1.x * DEG_TO_RAD;
      let cos_a = cos(angle);
      let sin_a = sin(angle);
      let xr = cos_a * dx + sin_a * dy;
      let yr = -sin_a * dx + cos_a * dy;
      let rx = max(shape.params0.z, 0.000001);
      let ry = max(shape.params0.w, 0.000001);
      return (xr / rx) * (xr / rx) + (yr / ry) * (yr / ry) <= 1.0;
    }
    case 3u: {
      return true;
    }
    case 4u: {
      let dx = x - shape.params0.x;
      let dy = y - shape.params0.y;
      let angle = shape.params1.x * DEG_TO_RAD;
      let cos_a = cos(angle);
      let sin_a = sin(angle);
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

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let candidate_index = gid.x;
  if candidate_index >= params.dims.z {
    return;
  }

  let shape = candidates[candidate_index];
  var rsum = 0.0;
  var gsum = 0.0;
  var bsum = 0.0;
  var body_count = 0u;
  var effective_count = 0u;
  let has_alpha = params.dims.w == 1u;
  let alpha_f = f32(FIXED_ALPHA) / 255.0;
  let inv_alpha = 1.0 - alpha_f;

  for (var y = shape.bbox.y; y < shape.bbox.w; y = y + 1u) {
    for (var x = shape.bbox.x; x < shape.bbox.z; x = x + 1u) {
      if (!inside_shape(shape, x, y)) {
        continue;
      }
      body_count = body_count + 1u;
      let offset = pixel_offset(x, y);
      if (has_alpha && unpack_a(target_pixels[offset]) == 0u) {
        continue;
      }
      let target_px = target_pixels[offset];
      let current_px = canvas_pixels[offset];
      rsum = rsum + (f32(unpack_r(target_px)) - inv_alpha * f32(unpack_r(current_px))) / alpha_f;
      gsum = gsum + (f32(unpack_g(target_px)) - inv_alpha * f32(unpack_g(current_px))) / alpha_f;
      bsum = bsum + (f32(unpack_b(target_px)) - inv_alpha * f32(unpack_b(current_px))) / alpha_f;
      effective_count = effective_count + 1u;
    }
  }

  if (body_count == 0u || effective_count == 0u) {
    results[candidate_index] = invalid_result();
    return;
  }
  if (has_alpha && effective_count * OVERLAP_DENOMINATOR < body_count * OVERLAP_NUMERATOR) {
    results[candidate_index] = invalid_result();
    return;
  }

  let count_f = f32(effective_count);
  let sr = u32(clamp(rsum / count_f, 0.0, 255.0));
  let sg = u32(clamp(gsum / count_f, 0.0, 255.0));
  let sb = u32(clamp(bsum / count_f, 0.0, 255.0));

  var improvement = 0.0;
  for (var y = shape.bbox.y; y < shape.bbox.w; y = y + 1u) {
    for (var x = shape.bbox.x; x < shape.bbox.z; x = x + 1u) {
      if (!inside_shape(shape, x, y)) {
        continue;
      }
      let offset = pixel_offset(x, y);
      if (has_alpha && unpack_a(target_pixels[offset]) == 0u) {
        continue;
      }
      let target_px = target_pixels[offset];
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
      let old_sq = (tr - f32(cr)) * (tr - f32(cr))
        + (tg - f32(cg)) * (tg - f32(cg))
        + (tb - f32(cb)) * (tb - f32(cb));
      let new_sq = (tr - nr) * (tr - nr) + (tg - ng) * (tg - ng) + (tb - nb) * (tb - nb);
      improvement = improvement + (old_sq - new_sq);
    }
  }

  results[candidate_index] = CandidateOutput(
    vec4<f32>(improvement, 0.0, 0.0, 0.0),
    vec4<u32>(sr, sg, sb, FIXED_ALPHA),
    vec4<u32>(effective_count, body_count, 1u, 0u),
  );
}
