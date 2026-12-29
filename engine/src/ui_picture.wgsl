@group(0) @binding(1) var ui_picture: texture_2d<f32>;
@group(0) @binding(2) var ui_picture_sampler: sampler;

fn picture(uv: vec2<f32>) -> vec4<f32> {
    return textureSampleLevel(ui_picture, ui_picture_sampler, uv, 0.0);
}
