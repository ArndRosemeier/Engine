@group(0) @binding(0) var<uniform> ui_params: array<vec4<f32>,8>;
override encode_srgb: bool = false;

struct UiPoint {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex fn ui_vs(@builtin(vertex_index) i: u32) -> UiPoint {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return UiPoint(vec4<f32>(uv * vec2<f32>(2.,-2.) + vec2<f32>(-1.,1.),0.,1.),uv);
}

@fragment fn ui_fs(in: UiPoint) -> @location(0) vec4<f32> {
    let c = shade(in.uv, ui_params);
    if encode_srgb {
        let v = max(c.rgb,vec3<f32>(0.));
        let rgb = select(1.055*pow(v,vec3<f32>(1./2.4))-0.055, 12.92*v, v <= vec3<f32>(0.0031308));
        return vec4<f32>(rgb,c.a);
    }
    return c;
}
