// R = edge weight, G = flight to 0.8, then downstream wake, B = curtain layer, A = motion scale.
// Sample the engine's seamless 3D noise in the fragment stage. At vertices
// use arithmetic only so no graphics resource needs a new binding.
fn vertex_offset(p: vec3<f32>, n: vec3<f32>, uv: vec2<f32>, c: vec4<f32>, time: f32) -> vec3<f32> {
    let phase = uv.y - time;
    let big = sin(uv.x * 1.9 + phase * 7. + 2. * sin(uv.x * 0.83 - phase * 4.));
    let fine = sin(uv.x * 4.1 + phase * 23. + big);
    let wobble = sin(uv.x * 0.54 + phase * 3.2);
    let roll = smoothstep(0.72, 0.84, c.g);
    let amp = mix(0.065 + c.g * (0.44 + c.b * 1.35), 0.22, roll)
        * smoothstep(0., 0.5, c.r) * c.a;
    return (n * (big * 0.68 + fine * 0.28 + wobble * 0.66) + vec3<f32>(wobble*0.42, 0., 0.)) * amp;
}

fn material(m: MaterialIn, base: MaterialOut) -> MaterialOut {
    var o = base;
    let v = base.color;
    let t = m.time;
    let dx = dpdx(m.world_pos);
    let dy = dpdy(m.world_pos);
    let face = cross(dy, dx);
    let normal = face * inverseSqrt(max(dot(face,face), 1e-14));
    let white = vec3<f32>(0.87, 0.95, 1.);
    let blue = vec3<f32>(0.007,0.10,0.14);
    // Time of flight, not distance, is the coordinate along the fall.
    let flight = m.uv.y - t;
    let p = vec3<f32>(m.uv.x, flight*5.7, t*0.47+v.b*14.);
    let swell = gvalue4(p*vec3<f32>(0.64,0.74,0.7));
    let stream = gvalue4(p*vec3<f32>(2.8,1.3,1.) + swell.xyz*1.76);
    let fold = gvalue4(p*vec3<f32>(6.6,3.8,1.) + stream.xyz*1.9 + swell.zxy);
    let dust = gvalue4(p*vec3<f32>(18.,9.,1.)+fold.zyx*2.);
    // Wide, persistent channels carry clear water between faster white tongues.
    let river = gvalue4(vec3<f32>(m.uv.x * 0.32 + swell.y * 0.34, flight * 0.68, t * 0.14));
    let grain = dot(vec4<f32>(swell.x, stream.y,fold.x,dust.y),vec4<f32>(0.33,0.28,0.24,0.15));
    let channel = sin(m.uv.x * 0.94 + river.y * 3.8 + swell.z * 1.42);
    let hit = smoothstep(0.65,0.82,v.g) * (1.-smoothstep(0.84,1.,v.g));
    let foam = grain + (river.x-0.5)*0.39 + 0.30*min(v.g,0.8) + channel*0.095
        + hit*0.15 - (1.-smoothstep(-0.65,0.13,m.uv.y))*0.075;
    let torn = smoothstep(0.51+v.b*0.24,0.70+v.b*0.19,foam + (v.r-1.)*0.41);
    let body = 1.-smoothstep(0.1,0.38,v.b);
    let edge = smoothstep(0.,0.64,v.r+(grain-0.5)*0.65) * smoothstep(0.,0.14,v.r);
    let alpha = mix(torn*0.86,0.92-0.36*v.g+grain*0.1+hit*0.22,body)*edge;
    let air = smoothstep(0.44,0.78,foam + v.b*0.12);
    let shade = mix(blue,white, air*air) * (0.37+0.54*stream.x+0.5*fold.y);
    let lit_n = mix(m.normal,normal * sign(dot(normal,m.normal)),0.51);
    o.normal = normalize(lit_n+(fold.xyz-0.5)*0.57+(dust.xyz-0.5)*0.34);
    o.color = vec4<f32>(shade,alpha);
    o.roughness = 0.17+air*0.49;
    o.emission = shade*(0.08+air*0.12);
    return o;
}
