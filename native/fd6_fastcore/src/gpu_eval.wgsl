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
  settings: vec4<u32>,
  alpha0: vec4<u32>,
  alpha1: vec4<u32>,
  scoring: vec4<f32>,
}

@group(0) @binding(0) var<storage, read> target_pixels: array<u32>;
@group(0) @binding(1) var<storage, read> canvas_pixels: array<u32>;
@group(0) @binding(2) var<storage, read> candidates: array<CandidateInput>;
@group(0) @binding(3) var<storage, read_write> results: array<CandidateOutput>;
@group(0) @binding(4) var<uniform> params: EvalParams;

const OVERLAP_NUMERATOR: u32 = 995u;
const OVERLAP_DENOMINATOR: u32 = 1000u;
const WORKGROUP_SIZE: u32 = 128u;
const MAX_ALPHA_VALUES: u32 = 8u;

var<workgroup> partial_target_rsum: array<f32, 128>;
var<workgroup> partial_target_gsum: array<f32, 128>;
var<workgroup> partial_target_bsum: array<f32, 128>;
var<workgroup> partial_canvas_rsum: array<f32, 128>;
var<workgroup> partial_canvas_gsum: array<f32, 128>;
var<workgroup> partial_canvas_bsum: array<f32, 128>;
var<workgroup> partial_color_weight: array<f32, 128>;
var<workgroup> partial_old_error: array<f32, 128>;
var<workgroup> partial_improvement0: array<vec4<f32>, 128>;
var<workgroup> partial_improvement1: array<vec4<f32>, 128>;
var<workgroup> partial_body_count: array<u32, 128>;
var<workgroup> partial_effective_count: array<u32, 128>;
var<workgroup> shared_colors: array<vec4<u32>, 8>;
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

fn target_rgb(pixel: u32) -> vec3<f32> {
  return vec3<f32>(f32(unpack_r(pixel)), f32(unpack_g(pixel)), f32(unpack_b(pixel)));
}

fn target_luma(rgb: vec3<f32>) -> f32 {
  return 0.2126 * rgb.x + 0.7152 * rgb.y + 0.0722 * rgb.z;
}

fn ink_protection_weight(rgb: vec3<f32>) -> f32 {
  let luma_weight = clamp(1.0 - target_luma(rgb) / 255.0, 0.0, 1.0);
  let max_chan = max(max(rgb.x, rgb.y), rgb.z);
  let min_chan = min(min(rgb.x, rgb.y), rgb.z);
  let saturation = select(clamp((max_chan - min_chan) / max_chan, 0.0, 1.0), 0.0, max_chan <= 0.0);
  return clamp(luma_weight * (0.7 + 0.3 * (1.0 - saturation)), 0.0, 1.0);
}

fn target_rgb_or_center(x: u32, y: u32, center: vec3<f32>, has_alpha: bool) -> vec3<f32> {
  let pixel = target_pixels[pixel_offset(x, y)];
  if (has_alpha && unpack_a(pixel) == 0u) {
    return center;
  }
  return target_rgb(pixel);
}

fn target_detail_weight(x: u32, y: u32, target_px: u32, has_alpha: bool) -> f32 {
  let center = target_rgb(target_px);
  var left_x = x;
  var right_x = x;
  var up_y = y;
  var down_y = y;
  if (x > 0u) {
    left_x = x - 1u;
  }
  if (x + 1u < params.dims.x) {
    right_x = x + 1u;
  }
  if (y > 0u) {
    up_y = y - 1u;
  }
  if (y + 1u < params.dims.y) {
    down_y = y + 1u;
  }
  let left = target_rgb_or_center(left_x, y, center, has_alpha);
  let right = target_rgb_or_center(right_x, y, center, has_alpha);
  let up = target_rgb_or_center(x, up_y, center, has_alpha);
  let down = target_rgb_or_center(x, down_y, center, has_alpha);
  let luma_gx = target_luma(right) - target_luma(left);
  let luma_gy = target_luma(down) - target_luma(up);
  let luma_weight = clamp(sqrt(luma_gx * luma_gx + luma_gy * luma_gy) / 96.0, 0.0, 1.0);
  let rgb_gx = right - left;
  let rgb_gy = down - up;
  let rgb_weight = clamp(sqrt(dot(rgb_gx, rgb_gx) + dot(rgb_gy, rgb_gy)) / (96.0 * 1.7320508), 0.0, 1.0);
  return max(luma_weight, rgb_weight);
}

fn detail_residual_factor(old_error: f32) -> f32 {
  let start = 256.0;
  let full = max(params.scoring.y, start + 1.0);
  return clamp((old_error - start) / (full - start), 0.0, 1.0);
}

fn residual_detail_multiplier(x: u32, y: u32, target_px: u32, has_alpha: bool, old_error: f32) -> f32 {
  if (params.scoring.z <= 0.0) {
    return 1.0;
  }
  return residual_detail_multiplier_for_weight(target_detail_weight(x, y, target_px, has_alpha), old_error);
}

fn residual_detail_multiplier_for_weight(detail_weight: f32, old_error: f32) -> f32 {
  if (params.scoring.z <= 0.0) {
    return 1.0;
  }
  return 1.0 + params.scoring.z * max(detail_weight, 0.0) * detail_residual_factor(old_error);
}

fn alpha_value(index: u32) -> u32 {
  switch index {
    case 0u: { return params.alpha0.x; }
    case 1u: { return params.alpha0.y; }
    case 2u: { return params.alpha0.z; }
    case 3u: { return params.alpha0.w; }
    case 4u: { return params.alpha1.x; }
    case 5u: { return params.alpha1.y; }
    case 6u: { return params.alpha1.z; }
    default: { return params.alpha1.w; }
  }
}

fn blend_channel(current: u32, source: u32, alpha: u32) -> u32 {
  return (alpha * source + (255u - alpha) * current) / 255u;
}

fn color_error(tr: f32, tg: f32, tb: f32, cr: u32, cg: u32, cb: u32, color: vec4<u32>) -> f32 {
  let nr = f32(blend_channel(cr, color.x, color.w));
  let ng = f32(blend_channel(cg, color.y, color.w));
  let nb = f32(blend_channel(cb, color.z, color.w));
  return (tr - nr) * (tr - nr) + (tg - ng) * (tg - ng) + (tb - nb) * (tb - nb);
}

fn weighted_delta(old_error: f32, new_error: f32, detail_weight: f32, ink_weight: f32) -> f32 {
  let delta = old_error - new_error;
  if (delta < 0.0) {
    let threshold = max(params.scoring.y, 1.0);
    let protection = clamp(1.0 - old_error / threshold, 0.0, 1.0);
    let edge_protection = clamp(detail_weight, 0.0, 1.0) * clamp(ink_weight, 0.0, 1.0);
    let penalty = 1.0 + (params.scoring.x - 1.0) * protection * (1.0 + edge_protection);
    return delta * penalty;
  }
  return delta;
}

fn edge_purity_penalty(detail_weight: f32, new_error: f32, alpha_weight: f32) -> f32 {
  if (params.scoring.w <= 0.0 || detail_weight <= 0.0 || alpha_weight <= 0.0) {
    return 0.0;
  }
  let unresolved = detail_residual_factor(new_error);
  if (unresolved <= 0.0) {
    return 0.0;
  }
  let edge_weight = clamp(detail_weight, 0.0, 1.0);
  return params.scoring.w * 384.0 * edge_weight * edge_weight * unresolved * clamp(alpha_weight, 0.0, 1.0);
}

fn edge(ax: f32, ay: f32, bx: f32, by: f32, px: f32, py: f32) -> f32 {
  return (bx - ax) * (py - ay) - (by - ay) * (px - ax);
}

fn shape_local_alpha(shape: CandidateInput, px: u32, py: u32) -> u32 {
  let x = f32(px);
  let y = f32(py);
  switch shape.kind_data.x {
    case 0u: {
      let dx = x - shape.params0.x;
      let dy = y - shape.params0.y;
      return select(0u, 255u, dx * dx + dy * dy <= shape.params1.x);
    }
    case 1u: {
      let dx = x - shape.params0.x;
      let dy = y - shape.params0.y;
      let xr = dx * shape.params1.x;
      let yr = dy * shape.params1.y;
      return select(0u, 255u, xr * xr + yr * yr <= 1.0);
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
      return select(0u, 255u, nx * nx + ny * ny <= 1.0);
    }
    case 3u: {
      return 255u;
    }
    case 4u: {
      let dx = x - shape.params0.x;
      let dy = y - shape.params0.y;
      let cos_a = shape.params1.x;
      let sin_a = shape.params1.y;
      let xr = cos_a * dx + sin_a * dy;
      let yr = -sin_a * dx + cos_a * dy;
      return select(0u, 255u, abs(xr) <= shape.params0.z && abs(yr) <= shape.params0.w);
    }
    case 5u: {
      let d1 = edge(shape.params0.x, shape.params0.y, shape.params0.z, shape.params0.w, x, y);
      let d2 = edge(shape.params0.z, shape.params0.w, shape.params1.x, shape.params1.y, x, y);
      let d3 = edge(shape.params1.x, shape.params1.y, shape.params0.x, shape.params0.y, x, y);
      let has_neg = d1 < 0.0 || d2 < 0.0 || d3 < 0.0;
      let has_pos = d1 > 0.0 || d2 > 0.0 || d3 > 0.0;
      return select(0u, 255u, !(has_neg && has_pos));
    }
    case 6u: {
      let dx = x - shape.params0.x;
      let dy = y - shape.params0.y;
      let cos_a = shape.params1.x;
      let sin_a = shape.params1.y;
      let xr = cos_a * dx + sin_a * dy;
      let yr = -sin_a * dx + cos_a * dy;
      return select(0u, 255u, abs(xr) <= shape.params0.z && abs(yr) <= shape.params0.w);
    }
    case 7u: {
      let dx = x - shape.params0.x;
      let dy = y - shape.params0.y;
      let cos_a = shape.params1.x;
      let sin_a = shape.params1.y;
      let xr = cos_a * dx + sin_a * dy;
      let yr = -sin_a * dx + cos_a * dy;
      if (abs(xr) > shape.params0.z || abs(yr) > shape.params0.w) {
        return 0u;
      }
      let alpha = 1.0 - clamp((yr + shape.params0.w) / max(2.0 * shape.params0.w, 0.000001), 0.0, 1.0);
      return u32(round(alpha * 255.0));
    }
    case 8u: {
      let dx = x - shape.params0.x;
      let dy = y - shape.params0.y;
      let cos_a = shape.params1.x;
      let sin_a = shape.params1.y;
      let xr = cos_a * dx + sin_a * dy;
      let yr = -sin_a * dx + cos_a * dy;
      if (xr < -shape.params0.z || xr > shape.params0.z) {
        return 0u;
      }
      let span = clamp((xr + shape.params0.z) / max(2.0 * shape.params0.z, 0.000001), 0.0, 1.0);
      let half_height = shape.params0.w * (1.0 - span);
      if (abs(yr) > half_height) {
        return 0u;
      }
      return u32(round(span * 255.0));
    }
    default: {
      return 0u;
    }
  }
}

fn is_gradient_shape(shape: CandidateInput) -> bool {
  return shape.kind_data.x >= 7u && shape.kind_data.x <= 8u;
}

fn color_error_with_alpha(
  tr: f32,
  tg: f32,
  tb: f32,
  cr: u32,
  cg: u32,
  cb: u32,
  color: vec4<u32>,
  alpha: u32,
) -> f32 {
  let weight = f32(alpha) / 255.0;
  let nr = weight * f32(color.x) + (1.0 - weight) * f32(cr);
  let ng = weight * f32(color.y) + (1.0 - weight) * f32(cg);
  let nb = weight * f32(color.z) + (1.0 - weight) * f32(cb);
  return (tr - nr) * (tr - nr) + (tg - ng) * (tg - ng) + (tb - nb) * (tb - nb);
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
  var target_rsum = 0.0;
  var target_gsum = 0.0;
  var target_bsum = 0.0;
  var canvas_rsum = 0.0;
  var canvas_gsum = 0.0;
  var canvas_bsum = 0.0;
  var color_weight = 0.0;
  var gradient_denom = 0.0;
  var old_error = 0.0;
  var body_count = 0u;
  var effective_count = 0u;
  let has_alpha = params.dims.w == 1u;
  let gradient_shape = is_gradient_shape(shape);

  for (var pixel = lane; pixel < bbox_area; pixel = pixel + WORKGROUP_SIZE) {
    let x = shape.bbox.x + (pixel % bbox_width);
    let y = shape.bbox.y + (pixel / bbox_width);
    let local_alpha = shape_local_alpha(shape, x, y);
    if (local_alpha == 0u) {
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
    let old_px_error = (tr - cr) * (tr - cr) + (tg - cg) * (tg - cg) + (tb - cb) * (tb - cb);
    old_error = old_error + old_px_error;
    let detail_weight = target_detail_weight(x, y, target_px, has_alpha);
    let detail_multiplier = residual_detail_multiplier_for_weight(detail_weight, old_px_error);
    if (gradient_shape) {
      let alpha_f = f32(local_alpha) / 255.0;
      let weighted_alpha = detail_multiplier * alpha_f;
      target_rsum = target_rsum + tr * weighted_alpha;
      target_gsum = target_gsum + tg * weighted_alpha;
      target_bsum = target_bsum + tb * weighted_alpha;
      gradient_denom = gradient_denom + weighted_alpha;
    } else {
      target_rsum = target_rsum + tr * detail_multiplier;
      target_gsum = target_gsum + tg * detail_multiplier;
      target_bsum = target_bsum + tb * detail_multiplier;
      canvas_rsum = canvas_rsum + cr * detail_multiplier;
      canvas_gsum = canvas_gsum + cg * detail_multiplier;
      canvas_bsum = canvas_bsum + cb * detail_multiplier;
      color_weight = color_weight + detail_multiplier;
    }
    effective_count = effective_count + 1u;
  }

  partial_target_rsum[lane] = target_rsum;
  partial_target_gsum[lane] = target_gsum;
  partial_target_bsum[lane] = target_bsum;
  partial_canvas_rsum[lane] = canvas_rsum;
  partial_canvas_gsum[lane] = canvas_gsum;
  partial_canvas_bsum[lane] = canvas_bsum;
  partial_color_weight[lane] = select(color_weight, gradient_denom, gradient_shape);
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
      partial_target_rsum[lane] = partial_target_rsum[lane] + partial_target_rsum[lane + stride];
      partial_target_gsum[lane] = partial_target_gsum[lane] + partial_target_gsum[lane + stride];
      partial_target_bsum[lane] = partial_target_bsum[lane] + partial_target_bsum[lane + stride];
      partial_canvas_rsum[lane] = partial_canvas_rsum[lane] + partial_canvas_rsum[lane + stride];
      partial_canvas_gsum[lane] = partial_canvas_gsum[lane] + partial_canvas_gsum[lane + stride];
      partial_canvas_bsum[lane] = partial_canvas_bsum[lane] + partial_canvas_bsum[lane + stride];
      partial_color_weight[lane] = partial_color_weight[lane] + partial_color_weight[lane + stride];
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
    let alpha_count = min(max(params.settings.x, 1u), MAX_ALPHA_VALUES);
    if (
      total_body == 0u ||
      total_effective == 0u ||
      (has_alpha && total_effective * OVERLAP_DENOMINATOR < total_body * OVERLAP_NUMERATOR)
    ) {
      shared_counts = vec4<u32>(0u);
      shared_old_error = 0.0;
      results[candidate_index] = invalid_result();
    } else {
      if (gradient_shape) {
        let denom = max(partial_color_weight[0], 0.000001);
        shared_colors[0] = vec4<u32>(
          u32(clamp(partial_target_rsum[0] / denom, 0.0, 255.0)),
          u32(clamp(partial_target_gsum[0] / denom, 0.0, 255.0)),
          u32(clamp(partial_target_bsum[0] / denom, 0.0, 255.0)),
          255u,
        );
        for (var ai = 1u; ai < MAX_ALPHA_VALUES; ai = ai + 1u) {
          shared_colors[ai] = vec4<u32>(0u);
        }
        shared_counts = vec4<u32>(total_effective, total_body, 1u, 0u);
      } else {
        let count_f = max(partial_color_weight[0], 1.0);
        for (var ai = 0u; ai < MAX_ALPHA_VALUES; ai = ai + 1u) {
          if (ai < alpha_count) {
            let alpha = clamp(alpha_value(ai), 1u, 255u);
            let alpha_f = f32(alpha) / 255.0;
            let inv_alpha = 1.0 - alpha_f;
            shared_colors[ai] = vec4<u32>(
              u32(clamp((partial_target_rsum[0] - inv_alpha * partial_canvas_rsum[0]) / alpha_f / count_f, 0.0, 255.0)),
              u32(clamp((partial_target_gsum[0] - inv_alpha * partial_canvas_gsum[0]) / alpha_f / count_f, 0.0, 255.0)),
              u32(clamp((partial_target_bsum[0] - inv_alpha * partial_canvas_bsum[0]) / alpha_f / count_f, 0.0, 255.0)),
              alpha,
            );
          } else {
            shared_colors[ai] = vec4<u32>(0u);
          }
        }
        shared_counts = vec4<u32>(total_effective, total_body, alpha_count, 0u);
      }
      shared_old_error = partial_old_error[0];
    }
  }
  workgroupBarrier();
  if (shared_counts.z == 0u) {
    return;
  }

  var improvement0 = vec4<f32>(0.0);
  var improvement1 = vec4<f32>(0.0);
  for (var pixel = lane; pixel < bbox_area; pixel = pixel + WORKGROUP_SIZE) {
    let x = shape.bbox.x + (pixel % bbox_width);
    let y = shape.bbox.y + (pixel / bbox_width);
    let local_alpha = shape_local_alpha(shape, x, y);
    if (local_alpha == 0u) {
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
    let crf = f32(cr);
    let cgf = f32(cg);
    let cbf = f32(cb);
    let old_px_error = (tr - crf) * (tr - crf) + (tg - cgf) * (tg - cgf) + (tb - cbf) * (tb - cbf);
    let detail_weight = target_detail_weight(x, y, target_px, has_alpha);
    let ink_weight = ink_protection_weight(vec3<f32>(tr, tg, tb));
    let detail_multiplier = residual_detail_multiplier_for_weight(detail_weight, old_px_error);

    if (gradient_shape) {
      let new_error = color_error_with_alpha(tr, tg, tb, cr, cg, cb, shared_colors[0], local_alpha);
      improvement0.x = improvement0.x + detail_multiplier * weighted_delta(
        old_px_error,
        new_error,
        detail_weight,
        ink_weight,
      ) - edge_purity_penalty(detail_weight, new_error, f32(local_alpha) / 255.0);
    } else {
      if (shared_counts.z > 0u) {
        let new_error = color_error(tr, tg, tb, cr, cg, cb, shared_colors[0]);
        improvement0.x = improvement0.x + detail_multiplier * weighted_delta(old_px_error, new_error, detail_weight, ink_weight) - edge_purity_penalty(detail_weight, new_error, f32(shared_colors[0].w) / 255.0);
      }
      if (shared_counts.z > 1u) {
        let new_error = color_error(tr, tg, tb, cr, cg, cb, shared_colors[1]);
        improvement0.y = improvement0.y + detail_multiplier * weighted_delta(old_px_error, new_error, detail_weight, ink_weight) - edge_purity_penalty(detail_weight, new_error, f32(shared_colors[1].w) / 255.0);
      }
      if (shared_counts.z > 2u) {
        let new_error = color_error(tr, tg, tb, cr, cg, cb, shared_colors[2]);
        improvement0.z = improvement0.z + detail_multiplier * weighted_delta(old_px_error, new_error, detail_weight, ink_weight) - edge_purity_penalty(detail_weight, new_error, f32(shared_colors[2].w) / 255.0);
      }
      if (shared_counts.z > 3u) {
        let new_error = color_error(tr, tg, tb, cr, cg, cb, shared_colors[3]);
        improvement0.w = improvement0.w + detail_multiplier * weighted_delta(old_px_error, new_error, detail_weight, ink_weight) - edge_purity_penalty(detail_weight, new_error, f32(shared_colors[3].w) / 255.0);
      }
      if (shared_counts.z > 4u) {
        let new_error = color_error(tr, tg, tb, cr, cg, cb, shared_colors[4]);
        improvement1.x = improvement1.x + detail_multiplier * weighted_delta(old_px_error, new_error, detail_weight, ink_weight) - edge_purity_penalty(detail_weight, new_error, f32(shared_colors[4].w) / 255.0);
      }
      if (shared_counts.z > 5u) {
        let new_error = color_error(tr, tg, tb, cr, cg, cb, shared_colors[5]);
        improvement1.y = improvement1.y + detail_multiplier * weighted_delta(old_px_error, new_error, detail_weight, ink_weight) - edge_purity_penalty(detail_weight, new_error, f32(shared_colors[5].w) / 255.0);
      }
      if (shared_counts.z > 6u) {
        let new_error = color_error(tr, tg, tb, cr, cg, cb, shared_colors[6]);
        improvement1.z = improvement1.z + detail_multiplier * weighted_delta(old_px_error, new_error, detail_weight, ink_weight) - edge_purity_penalty(detail_weight, new_error, f32(shared_colors[6].w) / 255.0);
      }
      if (shared_counts.z > 7u) {
        let new_error = color_error(tr, tg, tb, cr, cg, cb, shared_colors[7]);
        improvement1.w = improvement1.w + detail_multiplier * weighted_delta(old_px_error, new_error, detail_weight, ink_weight) - edge_purity_penalty(detail_weight, new_error, f32(shared_colors[7].w) / 255.0);
      }
    }
  }

  partial_improvement0[lane] = improvement0;
  partial_improvement1[lane] = improvement1;
  workgroupBarrier();

  stride = WORKGROUP_SIZE / 2u;
  loop {
    if (stride == 0u) {
      break;
    }
    if (lane < stride) {
      partial_improvement0[lane] = partial_improvement0[lane] + partial_improvement0[lane + stride];
      partial_improvement1[lane] = partial_improvement1[lane] + partial_improvement1[lane + stride];
    }
    workgroupBarrier();
    stride = stride / 2u;
  }

  if (lane == 0u) {
    let improvements0 = partial_improvement0[0];
    let improvements1 = partial_improvement1[0];
    var best_improvement = improvements0.x;
    var best_color = shared_colors[0];
    if (shared_counts.z > 1u && improvements0.y > best_improvement) {
      best_improvement = improvements0.y;
      best_color = shared_colors[1];
    }
    if (shared_counts.z > 2u && improvements0.z > best_improvement) {
      best_improvement = improvements0.z;
      best_color = shared_colors[2];
    }
    if (shared_counts.z > 3u && improvements0.w > best_improvement) {
      best_improvement = improvements0.w;
      best_color = shared_colors[3];
    }
    if (shared_counts.z > 4u && improvements1.x > best_improvement) {
      best_improvement = improvements1.x;
      best_color = shared_colors[4];
    }
    if (shared_counts.z > 5u && improvements1.y > best_improvement) {
      best_improvement = improvements1.y;
      best_color = shared_colors[5];
    }
    if (shared_counts.z > 6u && improvements1.z > best_improvement) {
      best_improvement = improvements1.z;
      best_color = shared_colors[6];
    }
    if (shared_counts.z > 7u && improvements1.w > best_improvement) {
      best_improvement = improvements1.w;
      best_color = shared_colors[7];
    }
    results[candidate_index] = CandidateOutput(
      vec4<f32>(best_improvement, 0.0, 0.0, 0.0),
      best_color,
      shared_counts,
    );
  }
}
