// Backdrop filter passes: a dual-Kawase blur pyramid plus the final composite.
//
// Every intermediate texture stores premultiplied alpha, so filtering transparent
// edges never darkens or fringes them, and the composite blends with source-over.

struct BlurBounds {
    origin: vec2<f32>,
    size: vec2<f32>,
}

struct BlurCorners {
    top_left: f32,
    top_right: f32,
    bottom_right: f32,
    bottom_left: f32,
}

struct BlurParams {
    bounds: BlurBounds,
    content_mask: BlurBounds,
    corner_radii: BlurCorners,
    target_size: vec2<f32>,
    source_size: vec2<f32>,
    saturation: f32,
    opacity: f32,
    _padding: vec2<u32>,
}

@group(0) @binding(0) var<uniform> params: BlurParams;
@group(0) @binding(1) var t_source: texture_2d<f32>;
@group(0) @binding(2) var s_source: sampler;

struct BlurVarying {
    @builtin(position) position: vec4<f32>,
}

@vertex
fn vs_blur(@builtin(vertex_index) vertex_id: u32) -> BlurVarying {
    // A single triangle covering the viewport; the scissor limits the work.
    let unit = vec2<f32>(f32((vertex_id << 1u) & 2u), f32(vertex_id & 2u));
    return BlurVarying(vec4<f32>(unit * 2.0 - 1.0, 0.0, 1.0));
}

@fragment
fn fs_blur_copy(input: BlurVarying) -> @location(0) vec4<f32> {
    let uv = input.position.xy / params.target_size;
    return textureSample(t_source, s_source, uv);
}

// 5-tap box downsample with bilinear taps: the standard dual-Kawase downsample.
fn kawase_downsample(uv: vec2<f32>) -> vec4<f32> {
    let texel = 0.5 / params.source_size;
    var sum = textureSample(t_source, s_source, uv) * 4.0;
    sum += textureSample(t_source, s_source, uv - texel);
    sum += textureSample(t_source, s_source, uv + texel);
    sum += textureSample(t_source, s_source, uv + vec2<f32>(texel.x, -texel.y));
    sum += textureSample(t_source, s_source, uv + vec2<f32>(-texel.x, texel.y));
    return sum / 8.0;
}

@fragment
fn fs_blur_downsample(input: BlurVarying) -> @location(0) vec4<f32> {
    let uv = input.position.xy / params.target_size;
    return kawase_downsample(uv);
}

// 9-tap tent upsample, spreading each level back over the finer one.
fn kawase_upsample(uv: vec2<f32>) -> vec4<f32> {
    let texel = 1.0 / params.source_size;
    var sum = textureSample(t_source, s_source, uv) * 4.0;
    sum += textureSample(t_source, s_source, uv + vec2<f32>(-texel.x, 0.0)) * 2.0;
    sum += textureSample(t_source, s_source, uv + vec2<f32>(texel.x, 0.0)) * 2.0;
    sum += textureSample(t_source, s_source, uv + vec2<f32>(0.0, -texel.y)) * 2.0;
    sum += textureSample(t_source, s_source, uv + vec2<f32>(0.0, texel.y)) * 2.0;
    sum += textureSample(t_source, s_source, uv + vec2<f32>(-texel.x, -texel.y));
    sum += textureSample(t_source, s_source, uv + vec2<f32>(texel.x, -texel.y));
    sum += textureSample(t_source, s_source, uv + vec2<f32>(-texel.x, texel.y));
    sum += textureSample(t_source, s_source, uv + vec2<f32>(texel.x, texel.y));
    return sum / 16.0;
}

@fragment
fn fs_blur_upsample(input: BlurVarying) -> @location(0) vec4<f32> {
    let uv = input.position.xy / params.target_size;
    return kawase_upsample(uv);
}

fn pick_corner_radius(center_to_point: vec2<f32>, radii: BlurCorners) -> f32 {
    if (center_to_point.x < 0.0) {
        if (center_to_point.y < 0.0) {
            return radii.top_left;
        } else {
            return radii.bottom_left;
        }
    } else {
        if (center_to_point.y < 0.0) {
            return radii.top_right;
        } else {
            return radii.bottom_right;
        }
    }
}

fn rounded_rect_sdf(point: vec2<f32>, bounds: BlurBounds, corner_radii: BlurCorners) -> f32 {
    let half_size = bounds.size / 2.0;
    let center = bounds.origin + half_size;
    let center_to_point = point - center;
    let corner_radius = pick_corner_radius(center_to_point, corner_radii);
    let corner_to_point = abs(center_to_point) - half_size;
    let corner_center_to_point = corner_to_point + corner_radius;
    if (corner_radius == 0.0) {
        return max(corner_center_to_point.x, corner_center_to_point.y);
    }
    let signed_distance_to_inset_quad =
        length(max(vec2<f32>(0.0), corner_center_to_point)) +
        min(0.0, max(corner_center_to_point.x, corner_center_to_point.y));
    return signed_distance_to_inset_quad - corner_radius;
}

fn content_mask_coverage(point: vec2<f32>, bounds: BlurBounds) -> f32 {
    let from_min = point - bounds.origin;
    let from_max = bounds.origin + bounds.size - point;
    let inside = min(from_min, from_max);
    return clamp(min(inside.x, inside.y) + 0.5, 0.0, 1.0);
}

@fragment
fn fs_blur_composite(input: BlurVarying) -> @location(0) vec4<f32> {
    let point = input.position.xy;
    let uv = point / params.target_size;
    var color = textureSample(t_source, s_source, uv);

    // Filter in premultiplied space: unpremultiply to adjust color, then re-premultiply.
    let alpha = max(color.a, 0.00001);
    var rgb = color.rgb / alpha;
    let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    rgb = mix(vec3<f32>(luma), rgb, max(params.saturation, 0.0));
    color = vec4<f32>(rgb * color.a, color.a);

    let coverage = clamp(
        0.5 - rounded_rect_sdf(point, params.bounds, params.corner_radii),
        0.0,
        1.0,
    ) * content_mask_coverage(point, params.content_mask);
    // Premultiplied source-over: the blend adds this over the scene.
    return color * coverage * params.opacity;
}

@fragment
fn fs_blur_blit(input: BlurVarying) -> @location(0) vec4<f32> {
    return textureSample(t_source, s_source, input.position.xy / params.target_size);
}
