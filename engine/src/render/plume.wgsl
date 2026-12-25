
// ---- Exhaust plumes (crate::Plume) ----
// A row: mouth + radius, way out + reach, core colour + brightness, sheath
// colour + its strength, (core width, diamonds, spacing, flicker), (seed,
// throttle, 0, moved), (tan of the spread, speed, 0, 0).
//
// The jet is light only: round its axis two bells of light, a thin core and
// a wide sheath, added to what is behind.

// How big a pixel is at distance `d`, metres.
fn plume_pixel(d: f32) -> f32 {
  let a = view.inv_vp * vec4<f32>(0.0, 0.0, 0.5, 1.0);
  let b = view.inv_vp * vec4<f32>(2.0 / view.size.x, 0.0, 0.5, 1.0);
  let pa = a.xyz / a.w - view.eye;
  let pb = b.xyz / b.w - view.eye;
  return d * distance(pa, pb) / max(length(pa), 1e-6);
}
// Width of the sheath `z` metres behind the mouth.
fn plume_sheath(v: Vol, z: f32) -> f32 {
  return v.center_radius.w * 0.62 + max(z, 0.0) * v.extra.x;
}
// How far behind the mouth's plane the light inside the nozzle starts.
fn plume_throat(v: Vol) -> f32 { return v.center_radius.w * 1.6; }
// Half the width of the box round it, `grow` metres of it for the pixels.
fn plume_half(v: Vol, grow: f32) -> f32 {
  return 2.3 * plume_sheath(v, v.axis_half.w) + grow;
}
// Room for a jet thinner than a pixel, as seen from here.
fn plume_grow(v: Vol) -> f32 {
  return 3.0 * plume_pixel(distance(view.eye, v.center_radius.xyz) + v.axis_half.w);
}

@vertex fn vs_plume(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> BoxOut {
  let v = vols[ii];
  let f = frame_of(v);
  let wide = plume_half(v, plume_grow(v));
  let c = BOX_V[BOX_I[vi]];
  let g = plume_grow(v);
  let z = select(-plume_throat(v) - g, v.axis_half.w + g, c.z > 0.0);
  let p = v.center_radius.xyz + (f.x * c.x + f.y * c.y) * wide + f.z * z;
  var o: BoxOut;
  o.clip = on_screen(vec4<f32>(p, 1.0));
  o.world = p;
  o.id = ii;
  return o;
}

fn plume_box(v: Vol, lo: vec3<f32>, ld: vec3<f32>) -> vec2<f32> {
  let g = plume_grow(v);
  let w = plume_half(v, g);
  let inv = 1.0 / select(ld, vec3<f32>(1e-6), abs(ld) < vec3<f32>(1e-6));
  let a = (vec3<f32>(-w, -w, -plume_throat(v) - g) - lo) * inv;
  let b = (vec3<f32>(w, w, v.axis_half.w + g) - lo) * inv;
  let near = min(a, b);
  let far = max(a, b);
  return vec2<f32>(max(max(near.x, near.y), near.z), min(min(far.x, far.y), far.z));
}

// A bell of light `s` wide, seen with pixels `px` wide: never thinner than
// they are. It dims with distance more slowly than its true share of a pixel
// would: a jet is far brighter than a screen can show, and an eye sees the
// glare of it long after its width is gone.
fn plume_bell(r2: f32, s: f32, px: f32) -> f32 {
  let w2 = s * s + px * px * 0.5;
  return pow(s * s / w2, 0.7) * exp(-r2 / w2);
}
// How much of a jet has shrunk to a spark: all of it once it is no longer
// than a few pixels.
fn plume_spark(v: Vol, px: f32) -> f32 {
  return smoothstep(0.12, 0.45, px / v.axis_half.w);
}

// The light one metre of the jet gives off at `q` (its own frame, z back
// from the mouth), so that a ray straight across its core gathers about the
// core's brightness.
fn plume_light(v: Vol, q: vec3<f32>, px: f32) -> vec3<f32> {
  if (q.z < -plume_throat(v) || q.z > v.axis_half.w) { return vec3<f32>(0.0); }
  let r0 = v.center_radius.w;
  let reach = v.axis_half.w;
  let throttle = bitcast<f32>(v.kind.y);
  let s = clamp(q.z / reach, 0.0, 1.0);
  let r2 = dot(q.xy, q.xy);
  let flicker = v.params.w;
  // Streaks running down the jet, drawn out along it.
  let wide = plume_sheath(v, q.z);
  let run = q.z - v.extra.y * r0 * view.time;
  let n = noise(vec3<f32>(q.xy / wide * 0.34, run / (r0 * 22.0)) + seed_offset(v.kind.x));
  let n2 = noise(vec3<f32>(q.xy / wide * 0.8, run / (r0 * 9.0)) + seed_offset(v.kind.x + 7u));
  let streak = mix(1.0, 0.08 + 2.2 * smoothstep(0.3, 0.8, 0.55 * n.x + 0.45 * n2.w), min(flicker * 1.6, 1.0));
  let tremble = 1.0 + flicker * 0.7 * (n2.z - 0.5);

  // The core pinches and swells between the shocks.
  let core0 = r0 * v.params.x;
  let cell = q.z / (r0 * v.params.z);
  let fade = (1.0 - s) * (1.0 - s);
  let shocks = v.params.y * exp(-2.6 * s) * (1.0 - s) * smoothstep(0.35, 0.8, cell);
  let k = abs(fract(cell) - 0.5) * r0 * v.params.z;
  let core = core0 * (1.0 + 2.2 * s) * (1.0 - 0.3 * shocks * cos(6.2831853 * (fract(cell) - 0.5)));
  // Leaving the mouth full and wide, then drawn together.
  let mouth = exp(-max(q.z, 0.0) / (r0 * 0.9));
  let core_w = mix(core, r0 * 0.5, mouth * 0.75);
  // Where it is wide it is as much dimmer.
  let bell = plume_bell(r2, core_w, px) * core / (core_w * core_w);
  var hot = bell * fade * exp(-1.6 * s) * tremble;
  // A diamond: two cones base to base, standing still in the stream.
  let gem_size = core0 * 2.0 + r0 * 0.16;
  let size = max(gem_size, px);
  let d = sqrt(r2) / size + k / (size * 1.7);
  let gem = smoothstep(1.0, 0.0, d);
  hot += shocks * gem * gem * 9.0 / size * min(gem_size / size, 1.0);
  // Inside the nozzle: the fire one looks into from behind.
  if (q.z < 0.0) {
    hot = 0.9 / r0 * exp(-r2 / (r0 * r0 * 0.5)) * (0.35 - 0.9 * q.z / plume_throat(v));
  }

  let thin = r0 * 0.62 / wide;
  // The rim of the jet shines a little more than its middle.
  let x2 = r2 / (wide * wide);
  let rim = 0.65 + 0.8 * x2;
  let veil = plume_bell(r2, wide, px) * rim * thin * sqrt(thin) / r0 * (1.0 - s) * (1.0 - s * 0.5)
    * streak * smoothstep(-plume_throat(v), 0.0, q.z);
  let edge = smoothstep(2.25, 1.6, sqrt(x2));

  let white = clamp(hot * r0 * 0.05, 0.0, 0.6);
  let core_rgb = mix(v.color_density.rgb, vec3<f32>(1.0), white);
  return (core_rgb * hot * v.color_density.w
    + v.flow_heat.rgb * veil * select(edge, 1.0, px > wide) * v.flow_heat.w * v.color_density.w)
    * throttle * 0.56;
}

@fragment fn fs_plume(in: BoxOut) -> FxOut {
  let v = vols[in.id];
  let rd = normalize(in.world - view.eye);
  let f = frame_of(v);
  let o = view.eye - v.center_radius.xyz;
  let lo = vec3<f32>(dot(o, f.x), dot(o, f.y), dot(o, f.z));
  let ld = vec3<f32>(dot(rd, f.x), dot(rd, f.y), dot(rd, f.z));
  let hit = plume_box(v, lo, ld);
  let t0 = max(hit.x, 0.0);
  let t1 = min(hit.y, scene_distance(in.clip, rd));
  if (t1 <= t0) { discard; }
  // Steps lie thick where the ray passes closest to the axis and thin out
  // to both sides (equal angles seen from the axis), so a core of
  // centimetres in a jet of kilometres is never stepped over.
  let across = max(length(ld.xy), 1e-4);
  let tc = clamp(-dot(lo.xy, ld.xy) / (across * across), t0, t1);
  let near = length(lo.xy + ld.xy * tc);
  let px = plume_pixel(max(tc, 0.01));
  let d = max(near, max(v.center_radius.w * v.params.x, px)) / across;
  let a0 = atan((t0 - tc) / d);
  let a1 = atan((t1 - tc) / d);
  let steps = 36;
  let da = (a1 - a0) / f32(steps);
  let jitter = ign(in.clip.xy + vec2<f32>(view.frame * 5.588238, view.frame * 3.1));
  var light = vec3<f32>(0.0);
  let spark = plume_spark(v, px);
  if (spark < 1.0) { for (var i = 0; i < steps; i++) {
    let w = tan(a0 + (f32(i) + jitter) * da);
    let t = tc + w * d;
    light += plume_light(v, lo + ld * t, px) * ((1.0 + w * w) * d * da);
  } }
  if (spark > 0.0) {
    let c = vec3<f32>(0.0, 0.0, v.axis_half.w * 0.2) - lo;
    let off = length(c - ld * dot(c, ld)) / px;
    let small = pow(min(v.axis_half.w / (3.0 * px), 1.0), 0.8);
    let dot_light = (v.color_density.rgb * 0.7 + v.flow_heat.rgb * 0.3) * v.color_density.w
      * bitcast<f32>(v.kind.y) * small * exp(-off * off * 0.9);
    light = mix(light, dot_light, spark);
  }
  // What the air between lets through (its own light is there already).
  let at = view.eye + rd * tc;
  light = max(through_air(light, at) - through_air(vec3<f32>(0.0), at), vec3<f32>(0.0));
  let glow = clamp(dot(light, vec3<f32>(0.3, 0.5, 0.2)) * 0.5, 0.0, 1.0);
  let moving = smoothstep(0.02, 0.2, bitcast<f32>(v.kind.w));
  return FxOut(vec4<f32>(light, 0.0), vec4<f32>(glow * moving, 0.0, 0.0, 0.0));
}
