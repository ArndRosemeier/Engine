// ---- Comets (crate::comets::Comet) ----
// A row, all lengths in radii of the cloud: middle as seen from the eye +
// the body's radius, way from the sun + dust's length, dust colour +
// brightness, gas colour + gas's length, (the way the dust lags, jets),
// (seed, one metre, the body's turn, 0), cloud's colour.
//
// The eye is the zero of everything here: a tail is a million times as long
// as the body one may stand on.

const COMET_LAG: f32 = 0.30;

@vertex fn vs_comet(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> BoxOut {
  let v = vols[ii];
  let long = max(v.axis_half.w, v.flow_heat.w);
  let c = BOX_V[BOX_I[vi]];
  let n = cross(v.axis_half.xyz, v.params.xyz);
  let out = select(-1.1, max(long, 1.0) * 1.02 + 0.1, c.x > 0.0);
  let p = v.center_radius.xyz + v.axis_half.xyz * out
    + v.params.xyz * c.y * (1.1 + 0.55 * v.axis_half.w)
    + n * c.z * (1.1 + 0.25 * v.axis_half.w);
  // Seen from one place, a thing twice as far and twice as large is the
  // same: it is drawn at a size the numbers hold well.
  let k = 800.0 / max(long, 1.0);
  var o: BoxOut;
  o.clip = on_screen(vec4<f32>(view.eye + p * k, 1.0));
  o.world = p;
  o.id = ii;
  return o;
}

// What a ray gathers of a cloud that thins with the square of the distance:
// `b` its nearest way past the middle, there `tc` along, ending at `t1`.
fn comet_column(b: f32, tc: f32, t1: f32) -> f32 {
  return (atan((t1 - tc) / b) + atan(tc / b)) / b;
}

// Half the dust's tail across: as wide as the cloud (`r`, in the tail's
// length) at the head, then a widening fan.
fn comet_wide(s: f32, r: f32) -> f32 { return 0.34 * r + 0.018 * sqrt(max(s, 0.0)) + 0.16 * max(s, 0.0); }

// The dust's tail at `p`, in its own length: x from the sun, y back.
fn comet_dust(p: vec3<f32>, r: f32, seed: u32) -> f32 {
  let s = p.x;
  if (s <= -r || s >= 1.0) { return 0.0; }
  let w = comet_wide(s, r);
  let h = w * 0.36;
  let e = (p.y - COMET_LAG * pow(max(s, 0.0), 1.55)) / w;
  let z = p.z / h;
  // Its leading edge is sharp, the one that lags fades out.
  let edge = exp(-e * e * select(3.2, 0.8, e > 0.0));
  if (edge < 0.002 || abs(z) > 2.6) { return 0.0; }
  // Streaks: grains of one size along the tail, those thrown out on one day
  // across it.
  let at = seed_offset(seed);
  let n = noise(vec3<f32>(e * 0.55, s * 0.35, 0.3) + at);
  let m = noise(vec3<f32>(e * 0.25 - s * 2.6, s * 0.5, 0.7) + at);
  let drawn = smoothstep(0.02, 0.30, s);
  let streak = mix(0.75, 0.30 + 1.3 * n.x * n.x + 0.5 * smoothstep(0.35, 0.75, m.x), drawn);
  let fall = exp(-1.6 * max(s, 0.0)) * (1.0 - s) * (1.0 - s) * smoothstep(-0.5 * r, 1.6 * r, s);
  return edge * exp(-z * z) * streak * fall / (w * h);
}

@fragment fn fs_comet(in: BoxOut) -> FxOut {
  let v = vols[in.id];
  let rd = normalize(in.world);
  let c = v.center_radius.xyz;
  let body = v.center_radius.w;
  let d = textureLoad(depth_tex, vec2<i32>(in.clip.xy), 0);
  var t1 = 1e9;
  if (d > 0.0) { t1 = depth_distance(in.clip.xy, d, rd) * bitcast<f32>(v.kind.y); }
  let away = v.axis_half.xyz;
  let lag = v.params.xyz;
  let across = cross(away, lag);
  let seed = v.kind.x;
  let eye_far = length(c);
  let jitter = ign(in.clip.xy + vec2<f32>(view.frame * 5.588238, view.frame * 3.1));

  // The cloud. It is as an eye sees it that gets used to the light: dim to
  // one who stands in it, bright from where all of it is a small ball.
  let tc = dot(c, rd);
  let q = rd * tc - c;
  let b = length(q);
  let soft = sqrt(b * b + 1.6e-5);
  let used = mix(0.006, 1.0, eye_far / (eye_far + 0.12));
  let inside = mix(0.012, 1.0, eye_far / (eye_far + 0.5));
  let fade = 1.0 - smoothstep(0.15, 1.0, b);
  // Thinner outward than it is: no screen shows the true fall of it.
  let cloud = 1.5 * pow(0.0032 * max(comet_column(soft, tc, t1), 0.0), 0.72) * fade * fade;
  let halo = 0.13 * exp(-b * 4.5) * (1.0 - smoothstep(0.6, 1.0, b)) * smoothstep(-0.3, 0.3, tc + 0.3);
  let inner = clamp(cloud * 0.35, 0.0, 1.0);
  var light = mix(v.extra.rgb, vec3<f32>(1.0, 0.96, 0.9), inner) * cloud * used;
  light += v.extra.rgb * vec3<f32>(0.50, 1.0, 0.76) * halo * used;

  // Jets from the day side, sweeping round as the body turns.
  if (v.params.w > 0.0 && t1 > 0.0) {
    let bn = sqrt(b * b + body * body * 0.16);
    let turn = bitcast<f32>(v.kind.z) - 0.25 * log(1.0 + bn / body);
    let way = q / max(b, 1e-12);
    let x = dot(way, lag);
    let y = dot(way, away);
    let w = vec3<f32>(x * cos(turn) - y * sin(turn), x * sin(turn) + y * cos(turn), dot(way, across));
    let n1 = noise(w * 0.42 + seed_offset(seed + 3u));
    let n2 = noise(w * 1.1 + seed_offset(seed + 5u));
    let rays = smoothstep(0.42, 0.80, n1.x * 0.65 + n2.x * 0.35) * 1.5 + 0.10;
    let day = smoothstep(-0.5, 0.75, -y);
    let gone = comet_column(bn, tc, t1) * bn / 3.1416;
    let jet = body / bn * rays * (0.12 + day) * gone * v.params.w;
    // They begin at the body's ground: none meet in front of its middle.
    let clear = mix(1.0, smoothstep(0.45, 1.15, b / body), smoothstep(1.1, 1.6, eye_far / body));
    light += vec3<f32>(1.0, 0.97, 0.92) * jet * clear * 0.35 * mix(1.0, 0.25, smoothstep(40.0, 400.0, bn / body));
  }

  // The dust's tail, marched in its own length.
  let long = v.axis_half.w;
  let lo = -vec3<f32>(dot(c, away), dot(c, lag), dot(c, across)) / long;
  let ld = vec3<f32>(dot(rd, away), dot(rd, lag), dot(rd, across));
  let inv = 1.0 / select(ld, vec3<f32>(1e-6), abs(ld) < vec3<f32>(1e-6));
  let a0 = (vec3<f32>(-1.0 / long, -0.34, -0.20) - lo) * inv;
  let a1 = (vec3<f32>(1.0, 0.97, 0.20) - lo) * inv;
  let near = min(a0, a1);
  let far = max(a0, a1);
  let t0 = max(max(max(near.x, near.y), near.z), 0.0);
  let te = min(min(min(far.x, far.y), far.z), t1 / long);
  if (te > t0) {
    // Steps lie thick where the ray crosses the sheet the dust lies in, and
    // near the head, where it is thin.
    let flat = max(abs(ld.z), 0.02);
    let tz = clamp(-lo.z * inv.z, t0, te);
    let s = clamp(lo.x + ld.x * tz, 0.02, 1.0);
    let wide = comet_wide(s, 1.0 / long) * 0.36 / flat;
    let e0 = atan((t0 - tz) / wide);
    let e1 = atan((te - tz) / wide);
    let steps = 26;
    let de = (e1 - e0) / f32(steps);
    var sum = 0.0;
    for (var i = 0; i < steps; i++) {
      let w = tan(e0 + (f32(i) + jitter) * de);
      sum += comet_dust(lo + ld * (tz + w * wide), 1.0 / long, seed) * (1.0 + w * w);
    }
    light += v.color_density.rgb * sum * wide * de * 0.024 * inside;
  }

  // The gas's tail: a thin straight one, in strands, by where the ray comes
  // nearest to its middle line.
  let gas = v.flow_heat.w;
  let go = lo * (long / gas);
  let side = max(length(ld.yz), 1e-4);
  let tg = -dot(go.yz, ld.yz) / (side * side);
  let s = go.x + ld.x * tg;
  if (s > 0.0 && s < 1.0 && tg > 0.0) {
    let w = 0.20 / gas + 0.0012 + 0.021 * s;
    let run = view.time * 0.0006;
    let kink = noise(vec3<f32>(s * 1.3 - run, 0.2, 0.6) + seed_offset(seed + 11u)).x - 0.5;
    let e = (go.y * ld.z - go.z * ld.y) / side / w + kink * 0.7 * smoothstep(0.03, 0.4, s);
    let n = noise(vec3<f32>(e * 0.42, s * 0.30 - run, 0.1) + seed_offset(seed + 13u));
    let m = noise(vec3<f32>(e * 1.15, s * 0.45 - run * 1.6, 0.5) + seed_offset(seed + 17u));
    // Strands come apart only farther down.
    let apart = smoothstep(0.01, 0.16, s);
    let strand = mix(0.55, 0.14 + 1.7 * smoothstep(0.34, 0.80, n.x * 0.6 + m.x * 0.4), apart);
    let knots = 0.6 + 0.8 * noise(vec3<f32>(s * 2.2 - run, e * 0.12, 0.9) + seed_offset(seed + 19u)).x;
    let fall = exp(-1.3 * s) * (1.0 - s) * smoothstep(0.0, 0.02, s);
    let seen = smoothstep(-w, w, t1 / gas - tg);
    light += v.flow_heat.rgb * exp(-e * e * 0.55) * strand * knots * fall * seen
      * 0.0100 / w / max(side, 0.12) * inside;
  }

  light *= v.color_density.w;
  // A step of brightness less than the screen shows is broken up.
  light *= 1.0 + (jitter - 0.5) * 0.03;
  return FxOut(vec4<f32>(light, 0.0), vec4<f32>(0.0));
}
