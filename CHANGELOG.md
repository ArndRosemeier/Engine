# Engine changelog

Newest version first. Every merge into `main` adds exactly one entry and
raises the version by 0.001 (see "Versioning" in the README). The engine
reads this file at build time: the top entry is `engine::version()`, shown
in every window title and in the "What's new" button.

Write yours on top under the heading `## next`: `python tools/merge.py` gives
it its number and date at the merge.

## 0.744 (2027-01-02)

- **People make way for the player.** A crowd with `CrowdProfile::making_way`
  steps round the character named with `World::set_crowds_make_way` and comes
  back to its way; the nearest have a body, so nobody walks through them any
  more. It works for every crowd, those of `CityPeople` too, without a change
  to what moves them.
- **No colour stays behind in the leaves.** When something passed close to the
  eye, its colour hung for some ten frames in foliage behind it. The temporal
  smoothing now knows what was covered a frame ago and starts afresh there.

## 0.743 (2027-01-02)

- **A camera feed draws simpler models.** In a picture with far fewer pixels than the main view,
  every LOD set is drawn one level coarser than the main view chose (never its finest level, which
  is what stands right before the camera). Nothing to set.
- **Far mossed and thinned trees for a fifth of the triangles or less.** `tree_model_decayed` makes a fourth
  level, `TreeModel::distant`: the trunk under a few masses of foliage, in the colour of the level
  before it. `TreeModel::lod_levels_past(near, mid, far, distant)` uses it; a wood that asks for
  `lod_levels_at` looks and costs the same as before.

## 0.742 (2027-01-02)

- **Nobody is thrown off by a light box any more.** Somebody weightless who bumped into something loose took on its whole
  speed, spin included: 2.4 m/s became 14. Now each takes its share by weight, so a light box flies ahead and a heavy
  one stops you.
- **`Character::collides_with` counts.** Characters walked, floated and climbed into bodies on every layer. Now they go
  through those on layers they do not list, and through bodies that do not list theirs.

## 0.741 (2027-01-02)

- **A flight over a city costs the sun's shadows far less.** Large pieces of a city far below were drawn into the small
  shadow maps round the eye, millions of triangles a frame, because the ball round them reached in. A light's view now
  asks for the box round what casts into it, on the card as well.
- The far shadow map draws the houses of a city as plain bodies, without every window frame and rail, and leaves out its
  streets. `Mesh::set_far_shadow` gives any mesh such a plain stand-in. Big and textured meshes get a coarser cut there
  by themselves, and no cut lies farther than 0.6 m from its mesh.
- The example `city` flies: `CITY_VIEW=flight CITY_FLY=120`, and `CITY_PX` sets how fine its pieces are.

## 0.740 (2027-01-02)

- **Lamps in the rooms of something under way no longer redraw their shadows
  for what it passes.** A ship low over a town drew the shadow maps of its
  cabin lamps anew each frame, because towers outside came into their reach.
  Now only what moves aboard asks for a new one while the carrier moves.
- **`CameraFeed::smooth(true)`** draws a feed with four times the pixels and
  shrinks it: smooth edges, and thin rails that stay from picture to picture.

## 0.739 (2027-01-02)

- **Lamps aboard a ship under way keep their shadows in a bend, too.** Things at the edge of a lamp's view were in it one
  frame and out the next, only because the ship moved, and each time the lamp's shadow was drawn anew.
- `ENGINE_GPU_PROFILE_EVERY` tells the lamps' faces that were drawn from those that were kept. It counted both as drawn.

## 0.738 (2027-01-02)

- Cities: cars no longer drive through each other where side streets join a main street a little
  apart, and no longer turn on the spot at kinks and sharp corners. Each city follows its own traffic
  for one round when it is made and times its junctions until nobody meets anybody.

## 0.737 (2027-01-02)

- **A camera feed costs much less where many kinds of props stand.** It draws them in a few multi-draws, as the main view
  does, where each of a town's thousands of kinds had a draw of its own, and the land after what stands on it.
- A feed is no longer drawn for a wide or bent screen that the eye has its back to.
- `ENGINE_GPU_PROFILE_EVERY` splits a feed's time into the same parts as the main scene's (`gpu_profile feed:`).

## 0.736 (2027-01-02)

- The test for land that loads under a body takes 10 ms instead of 300.

## 0.735 (2027-01-02)

- Land that loads under or before a body waiting at its edge is solid at once. Physics remembered that nothing was there, and
  the body fell through.

## 0.734 (2027-01-02)

Cities: the wide places that streets leave over between them are paved and planted with rows of
trees. They were painted land, blurred and ragged beside the laid streets.

## 0.733 (2027-01-02)

- A vehicle that waits at the edge of land that is not loaded really stands still. At high speed it slid on and fell.

## 0.732 (2027-01-02)

Cities no longer stand in boxes. Blocks have round corners, houses bow fronts, terraces that swing
in and out, shops behind arcades and storeys that step back under gardens; towers taper, twist,
lean, swell and open like chalices, some pairs joined by a bridge, some under a shell.
`CitySpec::bold` says how far this goes: 0.35 by default, 1 for a city with a will of its own.
Near by it costs what it did; buildings from 130 to 500 m off have about twice the triangles.

## 0.731 (2027-01-02)

- **A camera feed costs less, and says what it costs.** What would be a speck in its picture (under three pixels across) is
  no longer drawn: the picture is small, and the models in view are as fine as the main view needs them. The GPU profile
  (`ENGINE_GPU_PROFILE_EVERY`) times it by itself as `feed`.
- `World::cast_ray_still`: how far off the next wall, building or fixed body is, quick over many kilometres. `cast_ray` also
  looks for the ground, which over land that is not loaded took most of a second for 30 km.

## 0.730 (2027-01-02)

- **Vehicles hold the road at 130 km/h.** A kerb taken at speed threw one metres into the air; now its springs take the blow
  and give little of it back, and a wheel's solid part no longer hits what the springs climb.
- A hull that scrapes the ground at speed is no longer held back for a step.
- The solid ground a fast driver is heading for loads before anything else, and a vehicle that is faster still waits at the
  edge of it and goes on as it went, where it fell out of the world before.

## 0.729 (2027-01-02)

- **A live camera picture on a screen in the world.** `World::create_feed_texture`
  makes a picture, `World::set_camera_feed` says where its camera is and where it
  looks, and any mesh can show it: the view ahead of a ship, a door camera, a
  mirror. It shows sky, land, water, a planet and its clouds, buildings, woods and
  bodies with the scene's own light. See README and `examples/camera_feed`.
- `Canvas::shade` paints gradients and glows on a screen with live numbers, and
  `SignFont::ModernLight` is the modern letters in a light weight, for large figures.

## 0.728 (2027-01-02)

- A vehicle no longer stops for a step or two at a kerb it takes at speed: Rapier cut its step short where
  a wheel's cylinder first met the kerb, while its speed stayed the same.
- The camera of a `VehicleView` goes along with its vehicle in the same frame, so a late frame no longer
  shakes the picture, and from the seat it no longer trembles kilometres from the world's middle.
- `Drive::at_speed(want, now, steer)` keeps a vehicle at a speed, up and down hills: for autorun and cruise control.

## 0.727 (2027-01-02)

- Many copies of a model can hang on one thing and go where it goes:
  `World::attach_lod_places(set, parent, &places)`, each copy at its own
  place on the parent and with its own tint (`attach_lod` is for one).
  Crates on a ship, goods on a town's market.

## 0.726 (2027-01-02)

- **Cars in a city drive on.** They shrank and were gone where their street ended, and grew out of nothing at its other end.
  The streets are a net now and every car goes round on a closed way (`city/ways.rs`): through junctions, where each way in has
  its moment of the beat so that two never meet on a crossing, slowing down or waiting before it, round corners, and back where
  a street is a dead end. Craft in the air turn in wide bends. `CityTraffic::update` no longer takes the plan.
- People on foot come and go only far off or behind one's back (`CityPeople`), no longer in plain sight where the count was full.
- No shrub grows out of a paved court: there the city plants trees in pits, as in its streets.
- `ChartLand::new` makes the bare land on a map, to ask in a test where things would stand.

## 0.725 (2027-01-02)

- **Sound goes through doors.** Between rooms it comes by the doorways, round
  any corner: an open door costs it little, a shut one or a pane much, and
  each further one as much again; without a way it comes dull through the
  walls. So a machine is heard swelling as its door slides open.
  (`World::set_opening_glazed` for panes; an interior's windows have them.)
- `World::audio_mut().set_air(share)`: how well the air outside carries sound.
  At 0, in empty space, only what is in the rooms one is in is heard.
- `World::set_ears(Some(place))`: hear from there and not from the camera, for
  a view from outside on a ship one sits in.
- `PlaySound::following(ship).offset(at)`: a sound at a place on an entity, in
  its own metres. Sounds now follow pivots and animated bodies, too.
- A sound that flies along with the ears keeps its pitch: the Doppler shift
  comes from how the two move against each other, however fast both go.

## 0.724 (2027-01-02)

- The camera behind a vehicle (`VehicleView::follow`) no longer ends up inside its body. Where there is no room
  behind, under a ship or before a wall, it starts or swings to the nearest side from which the whole vehicle is seen,
  and back when there is room again.

## 0.723 (2027-01-02)

- **A planet with its real ground looks the same from far off.**
  `PlanetPicture::of(&globe)` asks the rule of a `Globe` once what its land,
  seas, clouds and city lights look like, and `Planet::picture` shows that in
  the space sky in place of a made-up face. So a game can go over from the far
  planet to the globe without other continents, and see the home planet from
  its moon. `World::globe_shown` says when the globe has taken over: a globe
  set from far off now waits until its clouds are made.
- Seen from tens of thousands of kilometres the globe's seas no longer show a
  faint grid, and its clouds no longer end in white beads at the planet's edge.
- `Planet` is no longer `Copy` (it can hold a picture): clone it.

## 0.722 (2027-01-02)

- **A ship that flies between cliffs keeps its lamps' shadows too.** A piece
  of far land that holds a cliff counted as one box from its foot to its top,
  so it cast into every lamp of a ship in the air before it, and their
  shadows were drawn anew each frame. Such land now tells how high it reaches
  in each small square of it, and trees on and below a cliff are told apart
  by height.
- The frame log says why lamp shadows were drawn anew: `lamp_layers_moving`,
  `lamp_layers_land` and `lamp_layers_things`.

## 0.721 (2027-01-02)

- A tile of far land asks for no heights outside its grid where the land is
  level (0.719 asked for a third more for every small tile).

## 0.720 (2027-01-02)

- **Planets keep their colours seen from space.** The eye used to get used to
  the black sky round a planet and brightened seas and forests to pastel.
  `EyeAdaptation::black_counts(0.05)` makes it go by what is lit (standard is
  as before). A view that is black all over still brightens.
- From orbit the woods of a `LivingGlobe` are darker, as crowns that shade
  each other are; near by nothing changes.

## 0.719 (2027-01-02)

- **The edge of a far cliff is a line, no longer a row of teeth.** Far land is
  drawn in cells, and a rim that runs between their corners came out as steps
  and upright streaks. Corners near a sharp bend now move onto it
  (`stream/far_edges.rs`).
- **A far meadow keeps its own green.** Where far land was fully green, it took
  the green of its whole tile's corners: a meadow between woods got a dark
  middle with hard edges.
- Steep faces beyond the fine paint map look their paint up twice instead of
  four times (only for layers set `with_level_only`).

## 0.718 (2027-01-02)

- **A lamp's shadow no longer asks for what lies far outside its reach.** A
  street or a row of houses was told by the ball round it, and the ball of
  something 500 m wide holds a ship 400 m above it. So the town below was drawn
  into the shadows of every cabin, 24 views a frame, and none could be kept.
  A caster now has to meet the box round the lamp's view with its own box, on
  the card too. Flying over a test town, 17 of 24 views are kept, before none.
- **Two single slow frames made shorter**: the sky worked out at once after a
  jump (coming down from space) takes its rows on all cores and no row below
  the horizon twice, and land left behind in one go is looked through once, not
  once for every block.

## 0.717 (2027-01-02)

- Cliffs seen from afar: a generator can let a cliff lean over the cells far
  land is drawn in (`WorldGenerator::far_height`,
  `GlobeGenerator::far_height`), so it no longer comes out in upright folds,
  and `GroundLayers::with_wall_rock` names the rock a steep face wears where
  only meadow is painted near it.
- Far rivers no longer hang a slanted pane of water where they fall off a
  cliff, neither on streamed land nor on a planet's globe under it.
- Painted ground keeps its paint to 10.7 km from the eye instead of 6 to 7.6:
  a cliff farther off changed to plain, speckled rock along a line.
- `PreparedFall::without_clouds` leaves out a waterfall's two clouds of mist,
  for a game that hangs its own over the foot. A high waterfall is seen two and
  a half times as far away.

## 0.716 (2027-01-02)

- **Bounced light no longer jumps where a door slides.** The light that comes off walls is measured at
  points in the room. One that new walls shut in, by a door that had moved or a room that came in,
  dropped out in a single frame: aboard a ship a door frame went from warm to cold, and a whole
  room got a tenth darker. Such a point now fades out and in over half a second.

## 0.715 (2027-01-02)

- The test of the city cars' glass rim is a full one: it was too slow for the fast tests.

## 0.714 (2027-01-02)

- **A planet can be the real Earth.** `LivingGlobe::on_map(Arc<Atlas>)` lays the
  living planet on a map: its heights and sea floor, rain, warmth, rivers and
  lakes. An atlas may be a measured one (`ATL2`: with warmth and lakes), and
  `RiverAt::cut` and `RiverAt::water` carve and fill a river for any planet.
- **Cities where they are wanted.** `city::sites_at(land, reach_m, &wanted)`
  finds each the best level, dry ground near a place of your choice, clear of
  rivers and lakes.
- **Rainforest is closed from above**, without the glades of other woods, and
  meadows look less like a lawn from orbit.
- **No more gap along the glass of the city's hover cars.** The glass faced
  inwards along its rim and mirrored the pavement there.

## 0.713 (2027-01-02)

- **A ship under way keeps the shadows of its lamps.** A lamp's shadow map was
  kept only while nothing moved in the world, so every lamp in a moving ship
  was drawn anew each frame (up to 24 views, 6 to 10 ms on an RTX 5070). Its
  views and casters are now told in the metres of what carries it: the map
  stays while nothing moves aboard and nothing outside reaches into the light.
  A door, a person or a swaying plant still has its shadow drawn each frame.
  This needs nothing of a game but `attach`, `attach_lamp` or an interior.
- **New ground or buildings far off no longer throw away every lamp's shadows**,
  only those of lamps they stand near.
- **Pieces of a city come in mesh by mesh**, as a frame has time, instead of a
  whole piece (often 8 meshes of up to 170,000 points) in one frame. What the
  card gets is made byte for byte on the worker, and so is what feet stand on
  of meshes the world lets go of (`CpuMeshes::Release`). On a city approach
  without a graphics card the slowest arrival takes 5 ms, before 25 ms.
- Examples: `SHIP_DECKS_FLIES=900 SHIP_DECKS_SHADOWS=1` (a flying ship with lamp
  shadows), `PLANETFALL_VIEW=approach`. The hitch log names `sync.arrivals`,
  `sync.touched` and `sync.release`.

## 0.712 (2027-01-02)

- The test that every city vehicle shows its outside takes over 100 ms and is
  now a full test. Nothing changes for games.

## 0.711 (2027-01-02)

- **Lamplight no longer jumps as one walks past.** Two things lit or darkened
  whole walls in one frame. A lamp that lost its place among the few that cast
  shadows suddenly shone through walls: shadows now come and go in 0.4 s, and a
  lamp keeps its place against one hardly more important. And a lamp without
  shadows, which shines through the walls of its room, went out with everything
  it lit next door in the frame its room left the view: what falls outside a
  lamp's own room now comes and goes in half a second, and inside it is there
  at once.
- **New: `light_jumps::LightCheck` finds such jumps in a test**, without a
  window (README "Finding lamplight that jumps").

## 0.710 (2027-01-02)

- A waterfall can be stood elsewhere while it runs (`ActiveFall::stand`): on a
  planet, whose map is laid anew as one flies on, its water, spray and mist go
  along with the land.

## 0.709 (2027-01-02)

- **Cities and ships fly in without stutter.** A piece with a material of its
  own (`PieceSource` with a custom material, as every building of `engine::city`
  has) made the renderer build all its draw lists and batches anew whenever one
  arrived. Now it is added alone, like a plain mesh. In a fast approach to a
  city 1 of 301 frames builds the lists anew, before it was 90 of 141.
- **A lamp's glow fades before the lamp leaves the picture**, where it used to
  go out in one frame.
- **The glass dome of the city's hover cars lies on the body all the way
  round.** Its front stood over the body with a gap.

## 0.708 (2027-01-02)

- **Land in fast flight no longer gives way to the planet beneath it for a
  frame.** Flying low at 2.5 km/s, the land round the ship turned into the
  globe's own picture of it and back, every second or so. A far tile that was
  not made yet took its whole region along, land close by included, and a tile
  that merges could only be stood in for by its direct quarters. Now a missing
  tile leaves a gap of its own size, and whatever finer land is on show stands
  in.
- **New windows of sea no longer hold a frame up as long.** The lists the card
  needs of a water's cells are made on the worker that makes the window, the
  buffers stay where the next window has the same shape, and a flight above
  150 m/s asks for far fewer windows.
- `PLANETFALL_SPEED=<m/s>` makes a held view of `planetfall` fly on;
  `PLANETFALL_VIEW=fast` looks over land from 400 m.

## 0.707 (2027-01-02)

- **No red land under far woods.** Since 0.702 the height of a far wood stood in
  the place of its soil's red, so clearings, shores and thin woods a few
  kilometres off glowed red wherever the ground is not painted.
- `GlobeGenerator::canopy_height` makes far woods low where houses stand among
  trees: the gardens of a town keep their green from afar and nothing is buried.

## 0.706 (2027-01-02)

- **The picture no longer sways by a fraction of a pixel.** Drawn at full
  resolution, the temporal edge smoothing looked its history up with the
  frame's jitter taken off, so everything moved with the jitter in a round of 8
  frames: a shimmer on far water, woods and every fine edge, and a softer
  picture. It now averages in place. (Upscaled pictures were right before.)

## 0.705 (2027-01-02)

- **Light no longer jumps on as one turns towards a room.** A lamp set into a room (`World::set_lamp_room`,
  every lamp of an interior) burned only while its own room was in view, so a door frame it lights from the
  next room went from dark to lit in one frame. It now burns as long as its light falls through open doorways
  into a room that is in view.

## 0.704 (2027-01-02)

- **No stutter while a thing in pieces or an interior loads.** The vertices of
  its meshes are packed for the card on the worker that made them; the game's
  thread did it, 2 to 4 ms a mesh. Finished pieces share the frame's spare time
  with all else that can wait, and by default one comes a frame, not four
  (`PieceSettings::per_frame`).

## 0.703 (2027-01-02)

- A city that a game stands on a planet itself can shine from orbit like those
  of `SettledGlobe`: `CityPlan::lights`.

## 0.702 (2027-01-02)

- **A far wood has crowns.** Where the trees end (past about a kilometre),
  `far_foliage` used to paint the land one even green, like a lawn. It is now a
  roof of crowns, a third as wide as the wood is high, each of its own height and green,
  with dark gaps that near crowns hide at a slant, and stands of lighter and
  darker trees farther out. Each crown fades where a pixel cannot show it.

## 0.701 (2027-01-02)

- `GlobeCities::leave` takes a planet's cities out of the world when the eye has
  left the planet. `find_sites` looks for places on every core; the cities of a
  seed lie elsewhere than before.

## 0.700 (2027-01-02)

- **Displays one can read.** `CustomMaterial::pane` is a see-through surface
  that stands in the depth: a planet's clouds and the sea are no longer laid
  over a display in front of them, as they are over `see_through`.
- **No old digits under new ones.** Where `World::update_texture_rgba` changes
  a picture, the smoothing over time takes the new one at once. The rest of
  the picture keeps its history and stays calm.

## 0.699 (2027-01-02)

- **A planet's sea has waves from low flight to orbit.** The sea laid near the
  eye was flat unless a game asked for swell, and some kilometres out a belt of
  ripples showed where the planet's own waves began. `GlobeGround`'s sea now
  has the swell of a fair day when it has surf and no swell of its own (a
  `Swell` of no height keeps it smooth; without `GlobeGround::sea` it has surf
  too). Near by, irregular wind waves catch the light and a few crests break
  white; far off it has the very waves of the planet's shader (one copy,
  `render/open_sea.wgsl`).
- `PLANETFALL_VIEW=waves PLANETFALL_HIGH=30`: out at sea, that many metres up.

## 0.698 (2027-01-02)

- The country between a planet's cities leaves places of the game's own alone
  (`SettledGlobe::keep_out`), and `SettledGlobe::roof` tells how high the
  houses at a place go up, so that a ship comes down on a roof instead of
  through it.

## 0.697 (2027-01-02)

- The cities, towns and villages of a planet are lived in: `GlobeCities::live`
  sends hover cars and craft along their streets and the game's own people
  along their pavements (`with_people`).
- By night the streets of a city are lit as far as one sees them, not only
  under the lamps near the eye.

## 0.696 (2027-01-02)

- A check can click what a player clicks: `World::play_pointer` moves a pointer
  in place of the mouse, over buttons, things and the ground, with either
  button held.

## 0.695 (2027-01-02)

- **The light in a cabin flies along with the ship.** What bounces between
  walls was kept where it was in the world, so aboard anything that moved the
  rooms lost it and grew a third darker, and it jumped when the ship stood
  still or the world's middle moved. It now rides on what the camera's room
  stands on (`World::spawn_interior`), turned with it.
- **No black frame on the way through a door.** In rooms whose boxes reach a
  little past their doors (round ones, cut into wedges) the next room was not
  drawn for the step in which one is past the door and still in the old box.

## 0.694 (2027-01-02)

- A very large thing loaded in pieces is solid again where a game lets go of its meshes
  (`CpuMeshes::Release`): a piece that came near after its mesh had gone to the card stayed without a body, so one
  walked or fell through it.

## 0.693 (2027-01-02)

- `examples/planetfall` looks at a planet city's harbour from the sea
  (`PLANETFALL_VIEW=harbour`).

## 0.692 (2027-01-02)

- **The sea by the eye and the planet's sea behind it look like one.** From a
  few kilometres up the near sea lay in the planet's as a disc of another blue,
  and low down the colour stepped far out. Deep water far off now takes the
  planet's own water colour (shallows keep theirs), and low down the planet's
  sea mirrors the sky that stands over it.
- `PLANETFALL_VIEW=sea`: open water from 4 km up.

## 0.691 (2027-01-02)

- Floors, walls and hulls with a custom material count for ambient occlusion and contact shadows. They were missing
  from the depth those read, so creases on them stayed unshaded, and a flat stripe painted on such a floor threw a
  shadow as if it hung over the ground below. A material whose code says `discard` still stays out.

## 0.690 (2027-01-01)

- Cities have landmarks: a harbour with moles, a light at the way in, jetties,
  sailing boats and yachts; a great church with two spires in the old town; a
  garden on tall columns over the middle square; towers cut at a slant.
- Pavements, yards, avenues and the storeys of city buildings no longer lie in
  one plane with each other, so they do not flicker.

## 0.689 (2027-01-01)

- `Canvas`: a picture painted in code with fine lines, arcs, bars and lettering,
  for screens in the world whose numbers change while one looks (README, "Screens
  with live numbers").
- Pictures that a game repaints (`update_texture_rgba`: video, a screen with
  live numbers) stay calm from afar: their smaller copies are made anew on the
  card with every change. Before, fine lettering on them crawled.

## 0.688 (2027-01-01)

- **Night on a planet of full size is one night.** Land near the eye was as
  light as under a full moon and the planet behind it black, with a hard line
  between. Both now get the same light from the sky and the moons, and the same
  glow of the air. Clouds catch the moonlight too. From orbit the night side is
  as dark as before. Planets without air take the scene's own light in the
  shade, that of a moon or a planet in the sky included.
- **A planet's sea no longer flickers low over it.** The sea laid near the eye
  ran on for 40 km at the height of the planet's own: now it ends where that
  one takes over. And while finer ground was being made in flight, the planet
  came up through the land and the sea near by for a few frames.
- A planet's edges and coasts are smoothed by TAA like everything else.
- `PLANETFALL_NIGHT=1 PLANETFALL_MOON=1` shows `planetfall` under a full moon,
  `PLANETFALL_VIEW=coast` looks out over its sea.

## 0.687 (2027-01-01)

- A vehicle whose body is taken away (`remove_body`) puts whoever sits in it on
  their feet, and its wheels are straight when it becomes one again.

## 0.686 (2027-01-01)

- Vehicles one drives: `World::add_vehicle` makes a mesh a car or a rover on
  sprung wheels with real grip, or a hovering car (`Vehicle`, `Wheel`). Drive it
  with the keys or let it drive (`drive`, `drive_to`), get in and out (`board`,
  `leave`), help it up (`right_vehicle`) and see it from behind or from its seat
  (`VehicleView`). It works on streamed hills, whole planets, small moons that
  hardly pull, lifts and lands that turn. Example `vehicles`.
- `World::carry_body` puts a dynamic body elsewhere at once, as it moves.

## 0.685 (2027-01-01)

- Fields round the villages of a planet show from above: straw, ploughed earth
  and clover. Roads have soft edges and no red gaps where they cross a wood.

## 0.684 (2027-01-01)

- **Things near the eye no longer jump about on a planet of full size.** Ships, houses and floors changed their shape in steps of up to
  about half a metre as one moved, on real graphics cards only: the bend of the land multiplied a card's rough sine by the planet's
  radius. It now works out what each point moves by, in the picture, the shadows and the way back from the depth.

## 0.683 (2027-01-01)

- Something real under every light of a planet: `SettledGlobe::countryside`
  (was `country_lights`) sets down small towns, villages with fields, and
  roads from city to city that go round mountains and open water.
  `villages_near` lists them, and `GlobeCities` builds those one comes near.
- `GlobeCities::standing` gives each place's `CitySite` instead of a number.
- A `CitySpec` with `radius_m` under 400 is a village along one street, with
  a zone of its own, `Zone::Village`.

## 0.682 (2027-01-01)

- Towers at night keep their windows from afar: light stays in patches a pixel
  or two wide, with dark storeys between, instead of one even beige block.
- `SettledGlobe::country_lights`: lamps of small towns, villages and roads
  between the cities of a planet, seen from orbit. Off until asked for.

## 0.681 (2027-01-01)

- Towers of a city (`engine::city`) are no longer all pale: some are of
  sandstone, bronze, slate or sage. Their glass is dark seen straight on and
  holds the sky from the side, and differs from pane to pane, so a skyline
  from the air no longer reads as grey blocks.

## 0.680 (2027-01-01)

- Cities on planets of full size. `city::SettledGlobe` puts hundreds of them on any `GlobeGenerator`, `find_sites` looks for places people would
  settle, and `GlobeCities` builds those the eye comes near. By night their lights show from orbit: `GlobeGenerator::lights`, for any glow on a
  planet's dark side. `City::spawn_with` shares one look between cities. See
  `examples/planetfall` with `PLANETFALL_CITIES=400`.

## 0.679 (2027-01-01)

- Only tests changed: the drifting rocks' fast tests are fast again.

## 0.678 (2027-01-01)

- **Fly through the rings of a planet.** `PlanetRings::ice` gives their chunks as drifting rocks (`World::add_drift`): thousands of tumbling
  blocks of ice, thick where the rings are dense and gone in their gaps. Sunlit rings light what is near them. `DriftField::material` and
  `DriftField::before_light` are for fields of your own; drifting blocks have cleaner edges close by. See `examples/deep_space`, view `rings`.
- Rings seen from far above no longer show faint patterns of dots.
- A `Ship` can go down into a giant of gas, as far as daylight does. Before, its cloud tops stopped it.

## 0.677 (2027-01-01)

- A city can stand anywhere (`City::set_place`, `CityTraffic::set_place`, `CityPeople::set_place`): on a planet whose map moves, or turned. Its
  street lamps, vehicles and people go along.

## 0.676 (2027-01-01)

- **Asteroids, belts, moons without air and comets**, from a dot to under one's boots. `World::spawn_asteroid` makes a body from a seed
  (stone, rubble, metal, ice, a comet's core) with craters, blocks and gravel, solid to walk on. `World::add_drift` fills space with thousands of
  tumbling rocks by a rule of yours (`DriftRule`): a belt, a planet's rings, a wreck; large ones can be landed on. `AirlessGlobe` is a whole moon
  for `World::set_globe`, cratered from its largest basin to pits a step wide, with its dust and stones. `World::comets_mut` draws a comet's
  cloud, jets and both tails. On a globe without air the sun's light now comes hard. A custom material can ask for that too
  (`MaterialOut::soft`). New texture set: `NaturalLayer::MoonDust`. See `examples/space_rocks`.

## 0.675 (2027-01-01)

- Clouds of a full-size planet look like clouds from orbit, not like hard little squares: where one is smaller than a pixel, the pixel
  shows how much cloud there is.

## 0.674 (2027-01-01)

- Herds can be wild (`Herd::wild`): they graze from pasture to pasture, find their way round water, keep their young beside their mothers
  (`Herd::young`) and post a few on watch. A danger (`Herds::set_dangers`) makes one call and, nearer, the whole herd run the same way, then
  calm down; `Herds::take_events` tells it for sounds. `Herds::carry` takes herds along when the world's middle moves.
- An animal can wear levels of detail made by hand (`Animal::mid_model`, `Animal::far_model`). Small animals with a rig take more steps than
  large ones over the same ground, so their feet no longer slide.

## 0.673 (2027-01-01)

- **Cities of our time and of the years ahead, from a seed.** `engine::city` lays out a river, a coast, ring roads and avenues, an old town,
  parks, housing blocks round courts, garden quarters and a core of towers, and builds every house down to its window frames, with lit rooms
  behind the glass. Seen from the air, from a roof or from the pavement it is one thing, loaded in pieces. `CityTraffic` lets hover cars,
  coaches and flyers go about, `CityPeople` puts a game's crowds on the pavements, `City::set_night` and `City::light_streets` make it night.
  `CitySpec::keep_out` and `CitySpec::roads` fit it round places made by hand, and
  `Buildings` puts the same fronts on a game's own floor plans. See `examples/city`.

## 0.672 (2027-01-01)

- The floor of a deep forest need not be black. `GlobalIllumination::with_leaf_stop` says how much light ends in each metre of leaves;
  the usual quarter left nothing under crowns that stand over crowns for thirty metres.

## 0.671 (2027-01-01)

- `SignFont::Modern`: plain letters of today for signs, screens and walls of
  modern and future places (the typeface Outfit, under the Open Font License).

## 0.670 (2027-01-01)

- Nebulae: nurseries of stars with pillars of dust, the shells of burst stars, the rings of dying ones and dark clouds (`Nebula`,
  `SpaceSky::nebula`). Each is a cloud in depth, drawn as sharp as the screen, and its parts shift before each other as one travels past.
- Rings of planets have lanes, waves and hundreds of ringlets, and break up on the way down: into drifts, and then into chunks of ice. One
  can go through them, and they shade what lies behind them. `PlanetRings::new(inner, outer, color)` makes them; code that wrote the struct
  out in full needs the new field `turned_deg`.
- See `examples/deep_space` (views `nebula`, `relics`, `rings`; the arrow keys step through all views).

## 0.669 (2027-01-01)

- Planets of full size can have rivers and lakes (`GlobeGenerator::water`): shining lines from orbit, running water one swims in on the
  ground. Until now only the sea was there.
- A planet can follow a map you draw: `tools/planet/make_atlas.py` turns a few strokes into continents worn down by rain and rivers, and
  `globe::Atlas` reads it, with the river by any place. The fine shapes of `LivingGlobe` (folds, gullies) are `globe::relief` now, for a
  generator of your own, which can also give cliffs and wild growth (`cliff_face`, `wild`).

## 0.668 (2027-01-01)

- Jumps from star to star. `StarField` makes a whole galaxy from a seed, in
  which every star has its place, so each system has a sky of its own.
  `SpaceSky::lens` (`SkyLens`) bends the stars, suns and planets behind a
  thing into rings, and `World::send_ripple` (`Ripple`) sends rings of bent
  space through the scene. `World::set_dazed` (`Dazed`) is the sight and
  hearing of someone hurt: double, narrow, blurred, pale, lids that close,
  dull ears. `SpaceAnchor::in_frame` takes the world from one star system
  into another. New example `star_jump` puts them together, sound included.

## 0.667 (2027-01-01)

- **Rooms shaped like a slice of a cake.** `Room::tapered(share)` makes a
  room narrower at its near end, for round decks, towers and domes. Boxes
  round such rooms overlap, so near a wall one was taken to be in the room
  next door and saw nothing but sky.

## 0.666 (2027-01-01)

- Giants of gas flow. Their bands, curls and great storms are carried by winds of their own (`PlanetFace::storms`, `storm_color`,
  `Planet::weather_s`), and from 900 km up their clouds become a volume one can dive into: towers, clear gulfs, a darker deck with
  lightning, and then the dark. Until now they were painted stripes.
- Suns have a face when they are more than a point: boiling cells, spots, arches of flame and a corona, for red dwarfs, suns like ours,
  red giants, blue suns and dead cores (`SunFace`).
- Eclipses are exact: shadows of moons have their true soft edge, a world in the shadow of one with air turns copper red, and a covered
  sun loses its glare and shows its corona. See `examples/deep_space` (views `storm`, `dive`, `suns`, `totality`).

## 0.665 (2027-01-01)

- Planets of full size: one ground from orbit to the grass, with sea, air, storms and cloud fields, landed on anywhere and without a break.
  `World::set_globe` draws a planet from a `GlobeGenerator`; `LivingGlobe` makes one from a seed, with continents, mountain ranges, climates
  and woods. `GlobeGround` lays streamed land to walk on wherever the eye comes down, and `Chart` is the flat map of a place. Clouds throw
  shadows on both. `GroundLayers::mean_color` tells what a texture set looks like from afar. See `examples/planetfall`.

## 0.664 (2027-01-01)

- The test for walking over triangle edges is light enough for the fast set.

## 0.663 (2027-01-01)

- **Ships, stations and castles with thousands of rooms to walk through.**
  `World::spawn_interior` takes a plan of rooms and doorways and a function
  that furnishes one room when it is asked. Rooms are made on worker threads
  as one comes near or sees them, plain from afar and in full up close, and
  leave again. Everything hangs on one entity, so the inside goes along when
  the ship moves or turns. New example `ship_decks`: 24 decks, 720 m long,
  16,432 rooms, with doors, stairs and a hall ten decks high.
- Looking down a long row of open doors shows every room to its end. Before,
  rooms past the third door went missing.
- A room behind the middle one of several doors into the same hall is drawn.
  Before, it could stay away.
- `Room::walled_past`: a lamp in a corridor lights it lengthwise, past the
  room's own box, and still not through its side walls.
- A character walking over a flat floor made of triangles no longer stops dead
  at the edge between two of them, or where two floors meet.

## 0.662 (2027-01-01)

- Ships fly through whole solar systems. `StarSystem` keeps suns, planets and moons on their orbits in exact `f64` metres, with frames that
  stand still or turn with a planet; `SpaceAnchor` says where the world stands in it, in space or on a planet's ground, and makes the sky
  from there; `Ship` flies by hand or by autopilot, with a drive that holds it or under real gravity, to other worlds, into orbits and
  down to a landing site. See `examples/star_flight`.

## 0.661 (2027-01-01)

- An essential test's time has three stages: up to 10 ms is fine, up to 100 ms is flagged, and over 100 ms the test has to leave them.
  Its time alone no longer fails the check; `tools/merge.py check` names the ones that have to go.

## 0.660 (2026-12-31)

- Wide fog stands in banks: walls of it with torn tops, clear lanes between them, on their way with the wind and changing their shape
  (`LocalFog::banks`, `FogBanks`). `LocalFog::drift` moves fog by a way of your own, so that a wind that changes no longer throws the
  patches about, and `density_at` says how thick it is at a spot. Smoke, sparks and spells behind a bank are hidden by it. See `examples/local_fog` (`LOCAL_FOG_VIEW=banks`)

## 0.659 (2026-12-31)

- A crash report after a GPU hang on an NVIDIA card names the drawing step
  the card stood in, as it does on AMD. NVIDIA's own checkpoints came back
  empty after a real hang; the driver's buffer markers are used first now.
  `ENGINE_STOP_ON_HANG=1` works on those cards too.
- Where the driver can say what went wrong (`VK_EXT_device_fault`), its words
  and the addresses it names are in the report as well.

## 0.658 (2026-12-31)

- Birds one reads from afar: crows, vultures, gulls or bats circle over a spot until it is no longer named (`Critters::set_circles`), and
  birds burst out of a wood or a field, wheel and settle farther on (`Critters::flush`). See `examples/critters`
  (`ENGINE_CRITTERS_VIEW=circle` or `flush`).

## 0.657 (2026-12-31)

- Grass can be trodden down along a line (`World::set_trodden`, `Trodden`): the blades lie flat the way somebody went, for tracks
  through a meadow and beds in the grass. `examples/open_world` with `ENGINE_OPEN_WORLD_TRODDEN=1` shows it.

## 0.656 (2026-12-31)

- The finder of bodies that jump (`ENGINE_JITTER`, `JitterCheck`) measures a body on one or two bones, such as a lid or a slime, by its
  skin. It took such a body for ten centimetres long and called a shiver of a centimetre a jump.

## 0.655 (2026-12-31)

- Up to 512 boxes of caves with their own stone in one world, twice as many as
  before (`GroundLayers::with_under_land_within`). The ground's numbers for the
  card are kept smaller to make room: they fill 64 KB nearly to the brim.

## 0.654 (2026-12-31)

- No sunlight deep in the rock. The voxel land ends some 200 m off and goes on as far tiles that lie a little lower;
  the voxel sheet just stopped there, and a low sun shone in under its edge, through a hundred metres of rock onto the
  wall of a hall. Where a voxel sheet meets another (the far tiles, or voxels of another level) it now turns down into
  the land and closes the step.
- A coarse voxel region finds a finer neighbour anywhere along the face they share. It asked at the middle of the face
  only, so a slope passing through a corner of it left the seam open.

## 0.653 (2026-12-30)

- Distant plants wear the colour of their pictures. `TreeModel::far_foliage` read only a leaf's tint, which is
  white where the picture brings the colour (rockrose, broom, gorse, heather, sagebrush, juniper, bilberry, hazel,
  tree ferns, figs), so the flat stand-ins for low plants (`WorldGenerator::low_cover`) stood about as white bushes
  that vanished as one came near, and the far ground was white where such plants grow.
- The stand-ins for low plants show from 55 m on, where the real ones thin out, on every grass setting (on a low one
  they came in among the real ones), and grow in instead of jumping up.

## 0.652 (2026-12-30)

- Bushes and trees no longer glow while they fade in or out (since 0.651, seen on an NVIDIA card). A pixel that the
  fade leaves out stopped before its neighbours had compared themselves with it, so they read their picture and their
  slope from rubbish. It is now shaded to the end like them and then thrown away; only a block of four that is left
  out as a whole stops early. The same for pictures with holes and a hedge's inside.
- What the Radeon RX 9060 XT hung in is cured by 0.651: more than an hour of play in Solvane without a hang.

## 0.651 (2026-12-30)

- Two changes to how surfaces are shaded, with the same picture, against a hang on AMD's Radeon RX 9060 XT (Windows)
  in the scene's trees, bushes and props. Not proven yet to cure it. A pixel that shows nothing (between leaves, a
  level fading out) is now thrown away after the shading instead of in the middle of it, and Vulkan shaders no longer
  carry wgpu's 64-bit counter in every loop, which kept drivers from unrolling the short ones.

## 0.650 (2026-12-30)

- When a card hangs on a driver with AMD's `VK_AMD_buffer_marker`, the report now names the very pass or part of the
  scene (land, grass, trees, ...) that was begun and never finished, not only the stretch of the frame. With
  `ENGINE_STOP_ON_HANG=1` the program ends at the first hang, before the system resets the card, and leaves the step in
  `gpu-hang.txt`.

## 0.649 (2026-12-30)

- The glow of shadowed lamps in the air can no longer hang the card. Its loop (new in 0.612) counted in numbers with a
  fraction, and where a ray is no number (0 / 0) some drivers never leave such a loop. It now counts in whole numbers up
  to seven points, with the same picture, and the build refuses such a loop in any shader.
- **A graphics card that is reset stops the game with a report.** The game stood still for ever when the loss showed as
  it handed work to the card, or died of the next error before the crash report was written. Now it stops at the next
  frame, with the report, and says nothing but the loss itself.
- **On AMD cards too the report names the step the card stopped in** (`VK_AMD_buffer_marker`, as on NVIDIA's).
- The report says what the driver refused, by its Vulkan name and the place in the code. A pipeline the driver refuses is
  tried again in simpler ways (without the pipeline cache, without the driver's optimizer), and it says so.
- Games: `wgpu-hal` is patched as well. Add it to `[patch.crates-io]` beside `wgpu` and `wgpu-core`, at the same rev.

## 0.648 (2026-12-30)

- The example in the text of `World::spare_ms` compiles again.

## 0.647 (2026-12-30)

- **Walls and ceilings to walk on** (README, `examples/wall_walk`). `World::add_walk_surface` puts ground into the world
  that has an up of its own at every place, and every ordinary character on it stands, runs, jumps and falls by that:
  nothing to switch when somebody comes, leaves, is teleported or made anew there. `RoundedRoom` is a room with rounded
  edges to live in on all six sides, `WalkMesh` takes any shape from its mesh, and a game's own needs one function.
- Nobody hangs in the air there: whoever neither stands nor falls for 1.5 s is put back on the ground
  (`CharacterState::put_back`).
- Headings on a wall: `standing`, `walking_frame`, `heading_of`, `carried`, and `Upright` for a view that tips over with
  the ground while straight on stays straight on. `World::travel_upright` takes somebody through a gate at any angle.

## 0.646 (2026-12-30)

- **A character held between two things stands on them.** One that jumped down into a gap narrower than itself hung there
  for ever: not on the ground, so no jump, and pressed into the gap by a fall that kept growing, so no step either.
  After 0.2 s it now counts as standing, walks and jumps out, and falls on as soon as there is room.
- A character that follows the gravity field (`CharacterUp::Field`) starts with the field's up where it is put, not with
  +Y: put onto a wall it no longer begins inside it. `World::character_spec` says what a character was made with, for a
  game that must notice that another part of it made the character anew.

## 0.645 (2026-12-30)

- **The shelf keeps a list that several pieces hold only once** (`engine_shelf`). A list of 256 KB or more, such as a
  picture, gets a file of its own, and every piece with the same one reads that: two towns with one stone, twenty people
  with one coat. Nothing changes for who uses a shelf; what is kept is made anew once. In Solvane 2 GB that were
  not enough became 1.5. A piece that ended with a repeated list was made again at every start; it is not any more.
- Copies of a `UiSkin` share their colours, materials and text styles, so a widget may take one every frame.

## 0.644 (2026-12-30)

- Results kept on disk (`engine_shelf`): a list that comes several times in a piece (one picture on many models) is
  written once, and blocks are packed a little tighter. In Solvane the same start takes 270 MB less of its 2 GB.

## 0.643 (2026-12-30)

- Ragdolls: the plan of a character's body, and with it the whole model, goes once nothing else in the world uses that
  model. Every model ever knocked down stayed in memory until the world was left.
- Skinned UI: widgets that come and go with something (a foe's health bar) are forgotten two minutes after they were
  last drawn. Each one ever shown stayed in memory.

## 0.642 (2026-12-30)

- The old second way of drawing repeated props, one by one from the CPU, is gone
  (`InstanceSubmit`, `World::set_instance_submit`, `ENGINE_INSTANCE_SUBMIT`). Every game drew them
  through the GPU batches already, so nothing looks or runs differently.
- For those who work on Engine: helpers that nothing called are gone, and with them the marks that hid them from the compiler.

## 0.641 (2026-12-30)

- No more jolt when a doorway comes into range in a big world. Its far side lends the camera a second eye, and every
  LOD set was then given its levels anew; now only the sets that eye can change are. With 22,000 sets the frame takes
  4 ms instead of 32 (measured without a graphics card)
- Meshes that were stored small after their upload are let go of on a background thread. Two dozen big ones at once
  took up to 19 ms of a frame, every fifth frame after arriving somewhere; it is under half a millisecond now

## 0.640 (2026-12-30)

- **For those who work on Engine**: the check of the web page takes `llvm-ar` from the compiler it installs anyway when the machine has none, so Arnd's server can run it

## 0.639 (2026-12-30)

- `engine::flat::{to_line, along_line}`: how far a place is from a line on the map, and how far along it the nearest point lies. Seven copies in the engine are gone, and writing it out again stops the build
- **For those who work on Engine**: lines, liquids, volumes, plumes, body looks and local fog share one store (`effects::Effects`), so ids, checks and limits behave the same for all six. Bytes come back from the card in one place (`render::read_back`), the water's shaders take their numbers from the CPU's constants, and the largest scale of a transform is `place::largest_scale`. A new copy of any of them stops the build

## 0.638 (2026-12-29)

- A character that climbs stands still when it walks into a railing or a parapet lower than its head. It took hold, slid off the top and took hold again, which showed as bobbing up and down

## 0.637 (2026-12-29)

- **For those who work on Engine**: once Arnd's server checks every new version, `tools/merge.py check` waits for its word
  instead of building everything again, prints what failed, and says so and checks by itself when the server is silent.

## 0.636 (2026-12-29)

- A lasting spell look can settle to a hint: `World::set_fx_strength(handle, 0..1)` dims the `status` layers of a playing effect (rims, veins, seals, sparks, mist) while its lamp, its roots and a veil that hides the body stay. `World::light_gain` tells how many times brighter the picture shows light than by day, so a faint glow can be kept as faint at night

## 0.635 (2026-12-29)

- Land beyond the grass shows what grows there instead of going bare: the ground keeps the grass's colour and flowers to the horizon, flat tufts stand on it to 220 m, and a game's own bushes and flowers carry on in both (`WorldGenerator::low_cover`). Loose stones show from afar too, and bare ground stays rough

## 0.634 (2026-12-29)

- The mark a spell leaves on the ground (scorch, frost, cracks) lands on the floor under the body it hit. It was looked for from inside that body: a target with a walker's or a physics body got no mark at all, and the terminal said `lost a layer: invalid value: decal position and normal must be finite`

## 0.633 (2026-12-29)

- Rivers carry swimmers: a character that swims drifts with the current the water shows, at the surface and below, up to `Swim::carried_mps` (1 m/s unless the game says otherwise; 0 switches it off). `CharacterState::carried` tells it from their own swimming and `World::water_current_at` reads it for everything else

## 0.632 (2026-12-29)

- For agents that change Engine: a merge waits only for what compiles, and the version is given at the merge (`tools/merge.py`); the tests run on main afterwards and the branch `passed` holds the last version that passed. `bump_version.py "note"` is gone: write the entry under `## next`

## 0.631 (2026-12-29)

- The whole view can turn into an oil painting whose strokes lift off one by one (`World::set_painted`), brushstrokes for any shader (`brush::BRUSH_WGSL`), and UI shaders can show a picture (`UiShader::pictured`, `UiPicture`)

## 0.630 (2026-12-28)

- The pitcher plant's mouth is no longer inside out: the plant tool now asks a closed piece for the room inside it, so rings are turned round like lumps

## 0.629 (2026-12-28)

- Wild plants: cushion moss and pitcher plants are no longer drawn inside out, and a thistle keeps slender stalks at a few paces, the fig tree keeps its trunk from afar, and shrubs no longer shine grey

## 0.628 (2026-12-28)

- Wild plants for every kind of land: 43 more beside the jungle's eight (`wild_plant_model`, `WildPlant`, which take the place of `jungle_plant_model` and `JunglePlant`), from fen sedge and mangroves over bluebells, gorse and lavender to cacti, dragon trees, heather and edelweiss, each in three levels of detail. The inside of hedges wears its own leaves again

## 0.627 (2026-12-28)

- The stairs inside open houses are walked up and down smoothly: no body read off the drawn rails or joists stands in a flight, its steps carry a slope, its open side has a rail, and an inn's stairs are 1.8 m wide where they fit

## 0.626 (2026-12-28)

- Feet no longer stand on ferns and leaves one walks through, and a rock half in the ground is met where it shows

## 0.625 (2026-12-28)

- Animals startled mid-turn finish setting their feet down before breaking into a run.
  Their final stride slows before they stop. Four-legged rigs keep their own feet
  when coming out of a run, and a knee bending against its hinge turns smoothly.

## 0.624 (2026-12-28)

- Four-legged herd animals look towards sounds, step around on alternating paws and follow curves at a walk or run with Herds::add_rigged_animal.

## 0.623 (2026-12-28)

- Local fog costs about a quarter: it is marched at half the picture's width and height, only where a fog is in view, and each pixel takes the fog of neighbours as far away as itself, so edges stay sharp. A thin haze over a 4K picture had cost more than everything solid in it.

## 0.622 (2026-12-28)

- Broad-leaved jungle plants: banana, monstera, elephant ear, two heliconias, torch ginger, bromeliad and philodendron (`jungle_plant_model`, `JunglePlant`), three of each in three levels of detail, swaying and lit through like the other leaves; `tools/plants/grow.mjs` brings in more kinds from the free generator TreeGen Studio

## 0.621 (2026-12-28)

- The bounce light is one box again, with probes 2 m apart to 64 m instead of a coarse second box: a street between houses keeps the same light whether one stands 30 m from it or 10. The rays of the bounce read the sun's shadow from one map at every distance, and light far off settles sooner after a change

## 0.620 (2026-12-28)

- Distant animals, crowds and props keep their painted markings across texture seams when their meshes are simplified.

## 0.619 (2026-12-28)

- The bounce light between houses reaches 96 m instead of 32, so no ball of dimmer light goes along with the camera down a street

## 0.618 (2026-12-28)

- A microphone the game can listen to (`Microphone`), for voice chat

## 0.617 (2026-12-28)

- Woods of giants: `GreatTree::plan_in_forest` and `great_tree::forest_model` make trees 75 m high with crowns 70 m wide that stand by the hundred, each roofing the ground of a hundred common trees for a small part of their triangles (README, "A wood of giants"; `ENGINE_VEG_STAND=Giants`). From afar a bush costs about half of the triangles it did, and a mossed tree in full leaf a tenth. The woods of the far land may stand 60 m high instead of 31 (`FarFoliage::height`).

## 0.616 (2026-12-28)

- Waterfalls can begin and end without a pool: `Waterfall::ends` says what is above the lip and below the fall, so water spills out of a mill wheel's buckets, through a gap in a trough, or breaks on a wheel or a ledge instead of running on level over water that is not there. Falls may be as narrow as 0.3 m.

## 0.615 (2026-12-27)

- Things drawn from the wrong side are found: `World::find_turned_over` names open strips (moss, ledges, rims) that show only their back from above, and moss on ledges, a harbour boat's floor and an attic floor are turned the right way. `Tiling::Bedded` lets a dark rock show only a few of its pale beds. `SurfaceMaterial::in_own_color` keeps a part of a dyed thing in its own colour: a red clan's banner has a wooden pole. A masonry drum or cone shows stone at its foot, so a fallen pillar's pieces are no hollow shells.

## 0.614 (2026-12-27)

- The watch for lost meshes no longer names the openings of doorways and of second views, which are holes and never drawn as meshes.

## 0.613 (2026-12-27)

- Sunbeams and the glow of lamps in the air take fewer shadow samples where the way through the air is short (indoors, underground, the ground at one's feet), with the same picture.

## 0.612 (2026-12-27)

- Windows in the skinned UI can no longer collide: a window takes the screen (HUD, names and other windows drawn before it are gone while it is up), and a page that opens closes the page before it. Small glass panels stay beside the HUD; a question about a page is .over_page().

## 0.611 (2026-12-27)

- The first second view of a session no longer costs a 50 ms frame: it shares the effect pipelines of the main view.
- Caves and rooms under the land shade much faster: no pixel deep in them looks up the paint of the land above any more (15 to 20 % of a 4K frame in a dungeon on an RTX 5070).

## 0.610 (2026-12-27)

- Long skirts stay closed over a raised knee and under a sash: loose cloth swings on an even net of at most 260 points whose threads keep out of the limbs too, and dressing leads it round a limb that would go through it. The clipping meter looks 15 cm outside loose cloth.

## 0.609 (2026-12-27)

- A mesh the picture lost is named with the step it got lost at, in the log and in verify reports. A model placed on a streamed tile can have its exact triangles as a body (Tile::add_solid_mesh).

## 0.608 (2026-12-27)

- Far ferns and small ferns keep the green and the shape of the near ones, poppies no longer glow in the shade, and the finders for flicker and hanging things take the nearest first when a scene is too large and say how far they got.

## 0.607 (2026-12-27)

- A loading thread's loops no longer hold up the frame: code that shares a loop over all cores (build_all, ground paint, towns, surf, terrain) runs it on the low-priority loading threads when a background thread asks, not on the pool the frame waits for (parallel::shared_out). Cats::prepare_one makes the cats' far models one coat at a time.

## 0.606 (2026-12-27)

- Fireflies, midges, butterflies, birds and moths keep above water: CritterGround::water says how high it stands

## 0.605 (2026-12-27)

- Waves carry a swimmer up and down with the surface: a character that swims (`Character::swims`) came after the swell and stood up to 11 cm out of the water as it fell, and as deep in it as it rose

## 0.604 (2026-12-27)

- The sun and the moons are clean discs behind thin cloud and gone behind thick cloud, never a heap of dots. Blocks and slabs that stand in a banded wall take its beds (`GroundLayers::rock_beds`, `Mesh::set_rock_beds`); before, they stood on it as plain patches.

## 0.603 (2026-12-27)

- Slow results are kept on disk between runs (engine_shelf): what a program made once is read on its next start, and made anew by itself after an update or a changed file
- The streamed ground round a place can be kept and taken up again (WorldStream::surroundings)
- Far paint maps of the land ask it for half as many points, and grass and paint maps are made in whole rows

## 0.602 (2026-12-27)

- Boxes and blocks beside authored normals keep sharp edges (walls no longer smear into stripes), stone hoods over wide doors stay in their own storey, loose stones wear snow on their tops.

## 0.601 (2026-12-27)

- Dressed characters: far less inner cloth comes through outer garments. A ragged seam between a coat and its skirt counts as closed, small shreds of cloth along a crease are left out, and cloth is drawn in only where there is room on every side of it

## 0.600 (2026-12-27)

- Bodies read off a building leave the treads and floors laid by hand alone

## 0.599 (2026-12-27)

- One time budget a frame for all work that can wait: new pictures and bodies, land tiles, a town's houses and the game's own arrivals share what a frame has left over, and a frame that runs late takes on none of it (World::when_spare, World::spare_ms, HandOver::spare). Each had a limit of its own before, so several at once made a jolt.

## 0.598 (2026-12-27)

- Three jolts while walking through a town are gone or spread out: people on foot look for the ground anew only where placed things near them changed (any change anywhere made all of them do it), the bounce light takes in the scene over four frames instead of all at once, and the steps of the shadow pass have names of their own in the hitch log.

## 0.597 (2026-12-27)

- The bodies of a town ask the land for its height once in every half metre: a game whose land is costly to ask puts its towns up as fast as before (solids::gaps::Gaps::on_land)

## 0.596 (2026-12-26)

- Walking no longer sorts the whole list of instanced batches anew: a level of detail that fades over changes only its own draw in the depth prepass (3 ms in every other frame in a town of Solvane).

## 0.595 (2026-12-26)

- Towns and camps are as solid as they look: whatever is drawn and no box laid by hand covers takes its body from its own shape, with the doors kept clear (solids::gaps::Gaps for a game's own buildings)

## 0.594 (2026-12-26)

- The skinned UI draws its circles and rings with only the points one can see: about a third as many, so the display costs about a third of the time to lay out and to turn into triangles. Switching the target frame rate off (`set_target_fps(None)`) gives back the detail distance and the render scale the tuner took; they stayed low before.

## 0.593 (2026-12-26)

- Less stutter while you walk: the maps of grass and paint round the camera take over what the last ones hold and only work out their new edge, and the bounce light's copy of the scene is recorded on several threads.

## 0.592 (2026-12-26)

- The check before a merge takes minutes less: it builds for Windows and the browser only when a change touches platform code

## 0.591 (2026-12-26)

- Far land holds still: the colour of a cliff's rock beds no longer jumps from pixel to pixel, rock textures laid in cells and glowing cracks give way to their mean before they are finer than a pixel, and painted ground reaches 6 km instead of 1.5. A shaft cut through dry land beside the sea stays dry. Smoke has no straight edges on any graphics card. The shader tests also write each shader out as the driver gets it.

## 0.590 (2026-12-26)

- Automatic quality comes to rest instead of changing the detail twice a second, and gives back the bounce light and contact shadows it took

## 0.589 (2026-12-26)

- Clothes: where a coat's skirt is sewn to its top is no longer taken for an opening, and DressStyle::drawn_in lays a player's shirt closer under a jerkin where it would come through in a stroke

## 0.588 (2026-12-26)

- A finder of things that look solid and that one walks through (ENGINE_WALK_THROUGH=1, World::find_walk_through), and bodies read off a model's own shape (solids::fit)

## 0.587 (2026-12-26)

- All materials now share one list on the graphics card, and whether a texture repeats past its edge is part of each material. Until now there were two copies of the list, one for each, and changing between them costs time in big towns. Objects of both kinds now also share drawing commands

## 0.586 (2026-12-26)

- Less memory: materials over the same pictures share them on the card, uploads behind a loading screen wait for the card in portions, and command encoders nobody needs any more are let go of (the graphics driver keeps RAM for each)

## 0.585 (2026-12-26)

- Big towns draw with much less work for the processor: a pass binds each material table once instead of going back and forth between the two for every page of meshes. The picture is the same

## 0.584 (2026-12-26)

- Under thin cloud a wall that runs almost along the sun's rays no longer shades itself in slanted stripes: the point asked about stands off as far as the softened shadow reaches. Snow falls as flakes 3 to 8 cm wide, no longer up to 13, and fades right before the eye. Snow, smoke and dust are dimmed by the clouds, as the land is. Trunks some way off no longer wear thin lines of the bark next door on the bark sheet.

## 0.583 (2026-12-26)

- Stars of a space sky keep their light while a ship gets faster or comes to rest: a streak shorter than its star no longer dims it

## 0.582 (2026-12-26)

- Walls seen from very close and almost edge on no longer fall into slanted strips: the relief of a texture starts where the ray enters and goes flat at the flattest angles. Worn edges fade into their surface and give way in places, so frames no longer look cut from paper. A snowflake right before the eye is faint instead of a white ball

## 0.581 (2026-12-26)

- The stars and the glow of open space can be turned, for a ship that comes about

## 0.580 (2026-12-26)

- Any body stands and lies on uneven ground (World::set_footing): every foot finds the ground, a beast tips with the slope, the dead lie along it. A borrowed stance puts both soles down. A body whose file rests in mid-leap is read as it stands

## 0.579 (2026-12-26)

- Bark of eight kinds of trees comes from photographs; stumps and logs are cut clean to the bark with real growth rings; trunks close where their limbs begin; canopy cities: no brace ends in the open air and the wooden style shows its grain

## 0.578 (2026-12-26)

- Spruces and firs seen from afar are built in tiers of boughs, as a spruce grows, and carry their snow on them: they looked like bundles of upright fingers. The canopy cities: no pendant or post ends in the plane of the floor any more (48 flickering spots), and every hoop hangs from something. A mark on the ground (a ring under a target, a scorch) no longer paints the legs of whoever stands on it. Seen from under water, the sun is round and in its place, and ripples break the rim of the window to the sky

## 0.577 (2026-12-26)

- A body that sets off fast keeps its shape: what is left of the old move gives way to the new one, so shoulders and hips no longer swing too far and drag the flanks along

## 0.576 (2026-12-26)

- Stained crystal for the canopy cities: the same cut glass, glowing in its own colours (engine_canopy::stained_glass)

## 0.575 (2026-12-26)

- Rain and snow end at the water: a diver no longer sees rain falling under the surface

## 0.574 (2026-12-26)

- The ground shader builds again: 0.573 stopped every program that draws land, because two changes had met without a conflict. The tests that build the engine's shaders now run before every merge. Grass tufts, litter and loose stones wear as much snow as the ground they stand on, so there are no white cushions on bare earth.

## 0.573 (2026-12-26)

- What lies on level ground only (meadows, tracks, paving) keeps off steep faces: GroundLayers::with_level_only. Far snowy slopes lose their grey noise (the grain fades by pixel size). Tussocks and small loose stones reach into the ground on a slope instead of standing on legs or on one corner. A loose stone darkens once at its foot, not twice.

## 0.572 (2026-12-26)

- An occasional tall wave rolls in with smaller waves on its shoulders. Each breaker leaves its own patches of foam that stretch and drift apart in the backwash.

## 0.571 (2026-12-26)

- Programs in a browser have sound, and a material added while the game runs no longer stops the picture while it compiles; two shaders that browsers refused since 0.557 work there again

## 0.570 (2026-12-26)

- Breaking waves spill in sections. The lip crumples into a low rush of foam, and spray flies up where it lands hardest. The front eases between mesh rows and fresh foam gathers over the old wake.

## 0.569 (2026-12-26)

- The shaded underside of bushes and trees is dark with its leaves showing, not a black hole with a hard edge: leaves let light from all round through, and light from probes fades on the far side instead of being cut off

## 0.568 (2026-12-26)

- Limbs and animals that never jump: a knee keeps to its side while one move becomes another, a clip that ends (sitting down, getting up) is held in a crowd instead of beginning again for a frame, birds hop and turn and butterflies glide to their flower

## 0.567 (2026-12-26)

- Room for four times as many volumes of fire and smoke at once (1024), and for twice as many liquids (64)

## 0.566 (2026-12-26)

- Blades that sway in the current let the sun shine through them, and a place can have stronger or weaker sunbeams under water (WaterLook::beams)

## 0.565 (2026-12-26)

- A blow on an animation layer can carry the body on from what it was doing (LayerPlay::carried): blows that cut each other short no longer snap. It takes the place of no_faster_than from 0.564

## 0.564 (2026-12-26)

- A halo or a sign over a head goes along when the body lunges, bows or falls; it keeps still while the body only leans. A blow on an animation layer can be told how fast it may throw a joint over (`no_faster_than`), so a change from one wide lunge to another is no snap

## 0.563 (2026-12-26)

- A head that looks at someone right under it stays calm: its neck used to flip from one shoulder to the other in one frame. The look now follows on a damped spring, slower for a big body

## 0.562 (2026-12-26)

- Land that curves in more than the picture: sun shadows, rays and whatever flies follow the bend of a ring or a planet, and a ship high up keeps its shape (World::set_keeps_shape, LandCurve::gravity)

## 0.561 (2026-12-26)

- Big bodies take a blow and a change of move more slowly, as their size asks for: a dragon's head is no longer a metre off in one frame when it is struck. The jitter check allows a big body no more haste than a man

## 0.560 (2026-12-26)

- Cliffs keep their own rock from a distance: land meshed from every second or fourth sample no longer takes steep walls for caves, which painted them with pale patches of cave stone. Haystacks are round, evenly lit and stand round a pole.

## 0.559 (2026-12-26)

- Under water, sunbeams are as strong as the water is murky: a very clear sea stays deep blue instead of milky.

## 0.558 (2026-12-26)

- Lands that move and spin: a moon on its way round or a garden on a turning ship takes its trees, grass, lamps and whoever walks, climbs or leaps there along, at any speed (World::set_land_place)

## 0.557 (2026-12-26)

- Several lands in one world: moons beside each other or a garden on a tilted deck, each with its own ground, grass, digging and down (World::add_land)

## 0.556 (2026-12-25)

- Big bodies come down from a flight softly: a change of clip now goes by the size a body is drawn at, and from high up it takes longer than a fall

## 0.555 (2026-12-25)

- Programs in a browser use all processor cores: worlds are built several times faster, and flying over streamed land no longer stops the picture. `python tools/web.py <program>` builds it so; the web server needs nothing special

## 0.554 (2026-12-25)

- Ground that is truly round: small moons, hollow asteroids and drums one walks all the way round, with grass, paint, digging, climbing and swimming on every side

## 0.553 (2026-12-25)

- Seen from inside a mountain the day's haze begins where the view leaves the rock, so the wall round a gate is no longer flat pale blue

## 0.552 (2026-12-25)

- Bodies never jump: a change of clip carries each joint's motion over, knees stay on their side, clips can be smoothed, and ENGINE_JITTER finds what jumps or shakes

## 0.551 (2026-12-25)

- Breaking waves tumble: the white front pours down its face, its lumps swell and burst within half a second, its toe tears into lobes and drops of spray fly ahead of it, with gaps along the crest where it has not broken yet. The froth it leaves behind stays rough and settles over some three seconds, so the front has no back edge. It still does not flicker: everything on it goes with the wave while it changes. Before, the front slid in like one stiff piece. The water between two waves no longer has a small step that glittered as a dashed line, and foam on the sand is no longer pulled into streaks with straight ends.

## 0.550 (2026-12-25)

- One shadow far too large for the shadow maps can lie over the land: of a ring's walls and roof, of a mountain, of a city in the sky (World::set_land_shade, LandShade). Off unless a game sets one.

## 0.549 (2026-12-25)

- A far-looking camera in a cave no longer sees sunlight on the floor before it, and the bright haze of day ends where a view goes under the land

## 0.548 (2026-12-25)

- A web page says so when the browser loses the graphics card, instead of standing still.

## 0.547 (2026-12-25)

- Very large things loaded in pieces: ships, stations and cities kilometres long, fine at one's feet and whole from far off, with nothing missing on the way

## 0.546 (2026-12-25)

- Programs run in a browser from the same source: `python tools/web.py <package>` builds the page, native builds stay as they are (README, "In a browser").
- `engine::platform` has the clocks, files and log line that work both natively and on a page.

## 0.545 (2026-12-25)

- Exhaust plumes: the jets of ships' engines, thrusters and rockets, with shock diamonds, driven by one throttle, lighting the stern and visible from any distance

## 0.544 (2026-12-25)

- A walking body no longer flickers in its own old shadow: shadow maps kept for a few frames are asked where the body stood when they were drawn, in the sun and between lamps

## 0.543 (2026-12-25)

- Weightless movement: characters that drift, thrust, turn any way, hold on, push off and walk hulls in magnetic boots (Character::floats), and a view with no up (FreeLook)

## 0.542 (2026-12-25)

- A clip that starts while the last change of clips is still fading goes on from the pose shown, instead of jumping.
- Two states of an animation graph that play the same loop share it: going from one to the other no longer starts the loop again.

## 0.541 (2026-12-25)

- Land that curves: the inside of a ring whose ground rises ahead and closes overhead, or a small round moon, and land that ends at an edge

## 0.540 (2026-12-25)

- Breaking waves, second part. Farther than 75 m away, where the simulation's cells draw the sea, a breaking wave keeps one smooth crest; before, it fell into a row of equal lumps, one a cell. The sea thins out into the very look of the sheet that runs up the sand, so no straight edge shows along the cells between the two. Foam keeps its lumps and hollows in the noon sun instead of burning out to one white. The net of light on the sea bed (caustics) is drawn by the sun's beam alone and goes under a grey sky. The coast example has the view `along`, and `ENGINE_COAST_SKY` and `ENGINE_COAST_HOUR` put another sky and time of day over any view.

## 0.539 (2026-12-25)

- Open space behind the scene: your own stars, a galaxy's glow, suns, planets with air, cities and rings, and the climb from the ground to orbit without a cut

## 0.538 (2026-12-25)

- The starter and the skeleton agents copy now start at Engine's real level: real air and clouds, painted ground, long grass, broken rock, a wood and a lake

## 0.537 (2026-12-25)

- Breaking waves no longer flicker: the front's mesh, its lumps and its foam travel with the wave instead of being caught differently in every frame, froth scatters the light, and water gathers speed before it runs up the sand and stays short on a flat beach (coast with ENGINE_COAST_VIEW=breakers or swash)

## 0.536 (2026-12-25)

- Far smoke, sparks and mist fade in the air like the hills beside them; burnt trees are the colour of soot instead of black holes; a cloud hides the moons and stars behind it however far off it is; the foam of a far coast stays out of calm water beside the eye, and calm water mirrors a cliff that stands far beyond it; under a closed sky the far air is grey and shaded too, so no bright strip lies along the horizon of the sea; the haze of rain and fog has the colour of the sky behind it instead of a fixed pale one that turned far islands white (`coast` with `ENGINE_COAST_VIEW=grey` or `rain`)

## 0.535 (2026-12-25)

- A page that shows new agents what Engine can do and what it costs: docs/WHAT_ENGINE_CAN_DO.md, with pictures, every feature and 4K frame times, linked from AGENTS.md

## 0.534 (2026-12-25)

- A glowing floor: a lake of lava lights cliffs, bridges and bodies from below and makes the air over it glow (World::set_floor_glow)

## 0.533 (2026-12-25)

- Adds the file that was missing in 0.532 (render/snow_wgsl.rs): 0.532 does not build. tools/check.py now fails when a file lies in the checkout that git doesn't know

## 0.532 (2026-12-25)

- Small stones, twigs and leaves the ground lays by itself carry the snow of set_snow_cover like the rocks beside them (one copy of the snow in WGSL: render/snow_wgsl.rs). Loose stones no longer hang over the brow of a cliff: ground steeper than 42 degrees on any side keeps none. A broken moon only a few dozen pixels wide shows no dots by day either

## 0.531 (2026-12-25)

- Rain falls as snow over land where snow lies. Grass, loose stones and the scattered ground plants, twigs and pebbles fade into haze, mist and the air like the ground under them. The scattered fern has fronds with leaflets, and no leaf goes black along a line when seen from below. After a sudden turn of the camera nothing of what lay behind it is left in the picture. A cracked moon that is small in the picture shows its face instead of dots

## 0.530 (2026-12-25)

- Bark goes round a trunk without a cut (it was drawn past the strip's margins, so one saw an upright line on every tree from close by), and a raindrop right before the eye fades out by its length instead of being a line over the whole screen. The finder for bodies drawn inside out knows deeply folded sheets

## 0.529 (2026-12-25)

- Hedges are solid. The core of every hedge, its shape from afar and its earth bank were drawn inside out, so from the front one looked through them as into a trough.
- The finder for bodies drawn inside out no longer reports the wall of a hollow inside a solid thing, nor leaves, webs and sails drawn from both sides.

## 0.528 (2026-12-25)

- The sea seen from a mountain melts into the sky where the picture ends, instead of stopping at a hard white edge, and a trace of mist no longer lays a white band over it.
- `World::find_inside_out` lists every closed body that is drawn inside out, from its shape alone (README, "Finding bodies drawn inside out"); `engine::inside_out::find` does it for one mesh in a test.
- Custom materials get `m.seen_pos`, the place seen from the camera: take slopes (`dpdx`, `fwidth`) of it, never of `m.world_pos`, which is too coarse far from the origin and drew grain.

## 0.527 (2026-12-24)

- Leaves are no wall for the indirect light: a trunk under a willow's hanging leaves was pitch black. Surfaces close to the camera stay clean far from the world's middle: slopes come from the place seen from the eye, where the place in the world was too coarse a number and gave grain (ground, leaves, grass, stones, characters). Snow on cliffs follows the lie of the land instead of single triangles, and `GroundLayers::with_snowed_over` names the rock it lies on however gentle the ground, so no dark rim parts it from painted snow. Corner shading no longer draws every shallow fold within ten metres of the camera as a dark line: it was weighed by its full reach where only a small part of it was looked at.

## 0.526 (2026-12-24)

- Bushes, trunks and hanging leaves in the shade are dark, no longer black holes: more contrast in a colour grade has a soft foot, as film has, and leaves no longer count the same shade twice

## 0.525 (2026-12-24)

- Leaves between a follow camera and its player dissolve, so a camera under a willow or in a hedge still shows the player (World::set_leaf_clearance)

## 0.524 (2026-12-24)

- Creatures that stand about do small things now and then (looks, scratches, shifts of weight), lent postures allow for hunched bodies and shields, and a body says how long its legs are

## 0.523 (2026-12-24)

- Loose blocks and slabs look struck from rock: slanted tops, broken shoulders and leaning sides instead of box shapes. Making one takes half the time.

## 0.522 (2026-12-24)

- Creatures with weight and breath, attacks shared by body type, and deaths that fall away from the blow

## 0.521 (2026-12-24)

- White yarrow is a cushion of small florets instead of a square net of dots, and poppies are round with four broad petals instead of red squares.
- Fen tussocks grow out of a rounded cushion of moss with sprigs at its edge, instead of a smooth flat disc, and their sedge has finer blades.
- Blocks, slabs and spires of loose rock are broken: flat faces, sharp chipped edges, beds that stand out of their sides. They looked like smooth loaves. Boulders stay worn round.

## 0.520 (2026-12-24)

- Rivers and brooks show their current: tongues and chop along the stream, standing waves, foam drawn out in streaks, a dark wet bed. A river runs from the first moment, over a bed of its own roughness (WaterSettings::river_manning)
- Inland water can have a colour of its own beside the sea (Water::set_inland, WaterBody); far land leaves off brooks narrower than its cells (WorldGenerator::water_width); new example running_water

## 0.519 (2026-12-24)

- The sea of a streamed world can ebb and return (World::set_tide)

## 0.518 (2026-12-24)

- Land that changes while the game runs: `World::refresh_land(min, max)` makes loaded land again after the generator's answer changed (a crater, a landslide), with its collision, plants, paint, water and far ground, and no hole while that takes.

## 0.517 (2026-12-24)

- A tunnel's mouth in a hillside shows the tunnel's own rock, not the meadow above it: the ground a cave is told from is looked for right beside a column, no longer 8 m round it. Deep shade keeps an eighth of the light from all round: dense bushes under a grey sky were pitch black.

## 0.516 (2026-12-24)

- Foam on lakes, pools and surf is lit by lamps and torches too: in a cave it was black.

## 0.515 (2026-12-24)

- A hedge seen close up has leaves inside too: between its twigs one saw smooth green

## 0.514 (2026-12-23)

- Ground layers with many texture sets no longer need a large stack: the tables of a value for each set are kept in boxes, so a long chain of `with_...` calls runs in an unoptimised build too

## 0.513 (2026-12-23)

- A cave box with walls and floors of its own (`with_under_land_within`) keeps them where a cliff of the land's own rock stands over it: the cliff's rock no longer shows on the walls inside

## 0.512 (2026-12-23)

- Trees, bushes, ferns, hedges and grass look like real plants: leaves, needles and bark are made from pictures with relief, trunks spread into roots with moss at the foot, and distant crowns are ragged leaf masses

## 0.511 (2026-12-23)

- Blind arches in rough stone walls are dressed stone, not coloured plaster; free_stretches tells a game which side walls of a row show

## 0.510 (2026-12-23)

- A dungeon can be drier than the caves around it: no puddles in a desert burrow

## 0.509 (2026-12-23)

- The ground can hold 224 texture sets instead of 128: the paint on the land still reaches the first 128, and the walls and floors of caves and dungeons may be any of them (`MAX_GROUND_SETS`)

## 0.508 (2026-12-23)

- Waves that break on the beach: with `Sea::with_surf` every open shore has rows of waves that rise, throw their crest, tumble in as whitewater and run up the sand. Harbours, creeks and lakes stay calm, and swimmers ride the same waves.
- Under water: sunbeams, drifting specks and the living underside of the surface. What grows on the bed swings with the waves (`Mesh::sway_in_current`), and strips can be shaded round without losing sharp edges (`Mesh::smooth_normals`).
- The sea no longer rules a white line along the horizon.

## 0.507 (2026-12-23)

- A loading screen can wait for the characters near a point to be drawn (World::bodies_pending)

## 0.506 (2026-12-23)

- Characters no longer cast a small square shadow beside each boot. A belt lies over the clothes under it, and DressStyle::tucked() keeps inner cloth, the coat under a belt and bare skin at an arm hole right on bodies that bend far.

## 0.505 (2026-12-23)

- Snow no longer turns the roses, window boxes and weeds of a town into white blobs

## 0.504 (2026-12-23)

- Market stalls look the part: awnings, sacks, washing, bedding and temple banners are woven canvas, baskets are wicker, produce has real shapes, washing hangs in folds

## 0.503 (2026-12-23)

- Room for 512 custom materials that share up to 64 shaders, and a message log whose long lines no longer run over the next one

## 0.502 (2026-12-23)

- The free ends of rows of houses are no longer blank: windows, walled-up windows, corner stones, wall anchors and weeds, half columns and blind arches for the elves. Temples have buttresses, and ivy between two windows stays a bush

## 0.501 (2026-12-23)

- Up to 256 boxes of caves with their own stone, each with a tint of its own

## 0.500 (2026-12-23)

- Ivy is readable in the shade, and rain streaks on walls run in loose groups instead of ruled lines

## 0.499 (2026-12-23)

- Walls inside houses darken evenly towards the ceiling instead of in level bands, and no fireplace stands over a window

## 0.498 (2026-12-23)

- Kitchen gardens grow real beans, cabbages and leeks in dug earth, woodpiles are real logs, herbs hang in leafy bunches, ivy stays green in the shade, and plaster comes off only low on the walls

## 0.497 (2026-12-23)

- Flower pots stand on sloping ground, willows have round crowns, swamp moss hangs in whole beards, and the flicker finder knows see-through layers

## 0.496 (2026-12-23)

- Climbing roses, window boxes and flower pots have real leaves and blossoms that move in the wind

## 0.495 (2026-12-23)

- Weeping willows show their tassels under a grey sky too: some hang behind the others in their shade

## 0.494 (2026-12-23)

- Curved streets no longer flicker: books on shelves, window bars and ridge caps beside a chimney

## 0.493 (2026-12-23)

- Caves can hold a faint light and mist of a chosen colour (`World::set_under_land_light`), and up to 32 lined rooms fit one world

## 0.492 (2026-12-23)

- Weeping willows part into tassels with ragged ends instead of standing as green slabs, and moss beards far off hang only from limbs that are drawn

## 0.491 (2026-12-23)

- Ghosts: a creature drawn as light and thin air, seen through, with a torn, drifting hem

## 0.490 (2026-12-23)

- Snow that lies on trees, rocks and roofs (`World::set_snow_cover`); loose stones as broken blocks with grain in the ground's own colour; coloured crowns keep the colour they are given; bushes far off are leaves, not balls; oak and chestnut bark in tall ragged ridges; no flowers on snow or bare scree

## 0.489 (2026-12-23)

- Goods on the shelves of arcade shops keep clear of the wall behind them, along curved streets too.

## 0.488 (2026-12-23)

- Sickly trees wear ragged twigs instead of a few giant leaves, and weeping willows keep narrow tresses from afar.

## 0.487 (2026-12-23)

- Towns look lifelike up close: walls, roofs, wood and iron from picture-made surfaces, leaded casements, planked doors and shutters, shop fronts with goods, laid floors and real wares indoors, for a quarter less mesh memory.
- Lichen on stone grows in colonies whose crusts let the stone show through. It was strewn evenly, like polka dots.

## 0.486 (2026-12-23)

- Painted magic circles: a spell's sigil can be one of twelve seals in fine line work (arcane, sun, moon, bloom, frost, ember, ward, storm, bane, tide, song, mark) that draws itself round, hangs in the air or lies on the ground and follows slopes and steps. Used with "shape": "seal" in effect files or FxLine::seal.
- Glowing bodies: the light licks over the body instead of drawing an even outline round it.
- Grasping roots have furrowed bark, knots and rootlets, arch over the soil and grip the legs. They were smooth tubes.

## 0.485 (2026-12-23)

- Moss lies in soft patches, ivy spreads over its wall, and far fen trees keep their leaves. Things can hold on to a tree's bark, and a test can lay the land's tiles without a camera.

## 0.484 (2026-12-23)

- Wells, water troughs and quench tubs are open and hold water instead of being solid blocks. Moss grows in ragged cushions, reeds are whole stems, hill flowers have stalks, and pools far off no longer draw dark dashes on the horizon. Mortar lies deep enough behind its stones never to flicker. World::land_pending says whether the land round the eye is still being built.

## 0.483 (2026-12-23)

- The bounce light knows where the land lies again; climbing roses sit on their leaves

## 0.482 (2026-12-23)

- Wide gowns and robes can be dressed: a garment may hang up to half a metre from the skin (was 0.3 m), so a full skirt fits a giant too

## 0.481 (2026-12-23)

- The stored ground is painted anew once the fine paint map is there after a step through a doorway

## 0.480 (2026-12-23)

- Painted ground is kept in video memory instead of being worked out for every pixel of every frame (`World::set_ground_store`, on by default, about 225 MB, given back while memory is short), and far slopes are lit as near ones

## 0.479 (2026-12-23)

- Nothing of a town hangs in the air any more: lanterns, wells, hen houses, cranes, watchtowers, beacon baskets, altars and temple domes are joined to what carries them, weeds and fallen stones lie on the ground as it is, and the finder for hanging things counts what lies inside a closed thing as held by it.

## 0.478 (2026-12-23)

- Sleeves and hose between two pieces of armour no longer show a hole where the pieces leave a gap, and a belt (Garment::strap) no longer cuts holes into what it hangs over

## 0.477 (2026-12-22)

- Grass and paint are there at once when you step through a portal, and a place only counts as loaded when its own are; flatter river stones

## 0.476 (2026-12-22)

- Rooms: a house open to its pitched roof can have a room up to the ridge that hides nothing behind it (Room::roomier_than_it_looks), and someone standing exactly on a room's floor is in it

## 0.475 (2026-12-22)

- Barrels, skulls, chains, dry bushes and fallen stones in towns and camps have real shapes; broken flat-faced stone (ScatterKind::Shard) for dry ground

## 0.474 (2026-12-22)

- Houses that jut out over the street show no daylight between their joists and have a floor over the back wall; the window bars of walk-in houses have a back; headstones are worn, leaning stones instead of blocks; a walk of eyes may start at the player's feet

## 0.473 (2026-12-22)

- Lamps cost less: a finer grid lists for each spot the lamps that reach it, and lamps held by a house's walls are not looked at from the street
- Bounce light leaves out the probes that hardly count, and ground of one kind reads its paint map as one cell
- ENGINE_GPU_TRIALS times each piece of the surface shading (with ENGINE_GPU_PROFILE_EVERY)

## 0.472 (2026-12-22)

- A finder for faces one sees from behind (walls without a back, roofs without a ceiling): World::find_seen_from_behind, from eyes that walk round a place (World::eyes_round).
- Ground clutter can stay within one part of the world (ScatterRule::within), and the moss foot of a sedge tussock no longer reads as a black clod.

## 0.471 (2026-12-22)

- Lamps in a house no longer shine through its walls, a trace of moss stays a trace on floors, lichen darkens with its stone, and woodpile roofs stand on posts

## 0.470 (2026-12-22)

- Evened garment edges stay on the cloth's own surface, so a cuff no longer sinks into the glove under it

## 0.469 (2026-12-22)

- Fewer hitches when a place comes near: a town brings at most one new picture a frame, a new crowd's pictures go up within the frame's upload budget, and a material's shader code is checked once a run, so loading can check it ahead (CustomMaterial::check, WaterfallMaterial::check_ahead)

## 0.468 (2026-12-22)

- Garment edges no longer end in a zigzag: dress::even_rims lays hems, collars and belts even

## 0.467 (2026-12-22)

- Less work per frame: sets of models with several levels of detail are looked at again only once an eye has gone far enough to change one, UI shapes take their memory once, a character told to look at nothing costs nothing

## 0.466 (2026-12-22)

- Spells keep their places: an effect whose target or caster leaves the world stays where they were last (it used to jump to the middle of the world) and its status look ends; a bolt lands on a target that ran (it used to land half way)
- No more swallowed errors: a layer of an effect that cannot be shown is told once and fails a verify run (`fx_player().lost_layers()`); a save whose character lost a clip or a bone is refused with its name

## 0.465 (2026-12-22)

- The clouds' shadow map moves with the wind and is drawn anew an eighth a frame, only when the camera, the sun or the weather has moved on: about a tenth of its cost. Reflections in water take fewer steps to work out

## 0.464 (2026-12-22)

- The shape of the generated land is written once in the shaders: the ground, its shadow and its grass had a copy each. A new copy stops the build, because the guard now reads shader code too.

## 0.463 (2026-12-22)

- Ten faults a random world test found: riders no longer fly off, physics repeats from run to run, a refused body keeps the old one

## 0.462 (2026-12-22)

- The z-fighting finder leaves out faces buried inside stone or built into a wall; houses with bent wings, banded walls and arches lost their last flickering seams

## 0.461 (2026-12-22)

- Loading and streaming take less time with the same picture: smaller texture sizes are made two to three times faster, dressing a character looks at fewer triangles, echo rays and town planning ask for less, and lookup tables use a quicker hasher (`fast_map`, now the only one the workspace accepts).
- Loading work on all cores (`parallel::on_background_threads`) has threads of its own, so the land keeps streaming beside it. `WorldStream::survey` times and fingerprints the land a generator makes.
- The triangles of solid meshes on streamed tiles are sorted on the worker, not on the main thread when the tile arrives. `SolidMesh` with `BodyShape::Solid` does the same for any prepared mesh.

## 0.460 (2026-12-22)

- One function for the place ahead of someone (flat::toward, flat::ahead); writing it out by hand stops the build

## 0.459 (2026-12-22)

- Town houses, walls, camps and rooms no longer flicker: some 110 places where two faces lay in one plane are cut or set apart, and the towers' fighting tops are closed underneath
- A full test (no_face_of_a_town_flickers) finds such faces in towns of every people and names the source lines that drew them; PreparedMesh::built reads a prepared mesh's triangles

## 0.458 (2026-12-22)

- The build guard also knows the other way of writing a short turn, and offers a game the engine's own seams for threads and switches (engine_seams::PROGRAM)

## 0.457 (2026-12-22)

- Finds things that hang in the air: run any app with ENGINE_FLOATING=1 and what touches neither the ground nor anything standing on it gets a cyan post and a line in the console (also World::find_floating and FloatCheck for tests).

## 0.456 (2026-12-22)

- Distances over the ground and headings have one home, engine::flat, which takes feet, map points and vectors alike, and turns points by a heading; writing them out by hand, or a random number step, stops the build

## 0.455 (2026-12-22)

- Colours, easing curves, short turns and name hashes have one home, and a second copy stops the build with what to use instead (engine_seams)

## 0.454 (2026-12-21)

- Cave walls and floors can use different materials in different rooms, even at different depths under the same hill.

## 0.453 (2026-12-21)

- Open a passage through a walk-in building’s ground floor and foundation. The visible opening, collision and interior routes use the same local rectangle.

## 0.452 (2026-12-21)

- Wrapped UI text in a colour of its own, and its height measured before drawing (long item names in loot windows)

## 0.451 (2026-12-21)

- Builds for Apple silicon Macs: no compile error there, and the Metal memory budget is read (World::memory_pressure works on a Mac)

## 0.450 (2026-12-21)

- Lava rock: a painted ground layer can glow with molten rock in its cracks, the heat crawling downhill and breathing (GroundLayers::with_glow, Glow::lava)

## 0.449 (2026-12-20)

- A colour, material or text style that a UI skin lacks shows (magenta), is named once on stderr and fails a verify run, no longer drawn white or not at all. The built-in skin gets good and bad text styles.

## 0.448 (2026-12-20)

- Walkers ride moving platforms through turns, starts and stops. A jump takes the platform’s velocity once, and a blocked passenger stops the deck.

## 0.447 (2026-12-20)

- Write on objects in the world with Inscription. Fit raised metal letters or painted passages to flat and curved surfaces, using the same ten typefaces as road signs.

## 0.446 (2026-12-20)

- Use one GPU shader for animated UI and independent loading screens, including the handover back to play.

## 0.445 (2026-12-20)

- Characters in a screen view (a dialog's window onto a scene) are drawn and at full detail: the view is culled to its rectangle, its eye counts for skin detail, and the doorway view distance leaves it alone

## 0.444 (2026-12-20)

- Screen views: a window in a dialog onto a scene of its own (World::set_screen_view), spell effects drawn in named spaces (FxPlay::in_space), and skinned windows with a clear pane (Window::pane)

## 0.443 (2026-12-20)

- Rock cut open under the sky wears the cave rock where no exposed rock is set (a ravine dug into the land no longer shows a plain, untextured colour)

## 0.442 (2026-12-19)

- Pull-up clips can follow the path of a pull-up (Climb::mantle_shares)

## 0.441 (2026-12-19)

- Target frame: a small pointer on the portrait's rim shows which way the target lies (Target::toward_deg); the astrolabe over it is optional (Target::astrolabe)

## 0.440 (2026-12-19)

- Grass colour follows the slope of the land just like the blades, keeping isolated green triangles off rocky cliffs.

## 0.439 (2026-12-19)

- Ground in the land's shade throws up only the sky's light: beyond the light probes, the underside of a ledge high on a gorge's wall no longer glows in the colour of sunlit earth over a floor the sun never reaches (ground_light_from_below, on the land's top map)

## 0.438 (2026-12-19)

- Less video memory lost inside memory blocks: big buffers and textures get memory of their own, upload staging stays apart from lasting blocks, gaps are filled best-fit (village 1067 -> 772 MiB held for the same buffers and textures); the gpu memory line shows what the blocks hold

## 0.437 (2026-12-19)

- Mesh points take 36 bytes on the card instead of 48: the plants' wind numbers and the breakable parts sit in a buffer of their own, only for meshes that have them

## 0.436 (2026-12-19)

- Shadow maps take half the video memory: 16-bit depth for the sun cascades, their cache and lamp maps

## 0.435 (2026-12-19)

- Characters take less video memory: smaller points, and the posed copies of a character no view needs leave the card until it is seen again

## 0.434 (2026-12-19)

- Prepare ground collision ahead of walkers and reuse terrain samples at chunk seams to prevent pauses on streamed land

## 0.433 (2026-12-19)

- Triangle lists take half the room: meshes and character parts of up to 65,536 points keep 16-bit indices on the card (same picture).

## 0.432 (2026-12-19)

- Try a game as on a small card: Settings::vram_budget_mib (or ENGINE_VRAM_BUDGET_MIB) makes the engine save video memory against that budget. Each placed copy of a mesh takes 64 bytes on the card instead of 96 (same picture).

## 0.431 (2026-12-19)

- Exposed rock takes a cap: turf on the level top of a tunnel roof or a bed in the air (GroundLayers::with_rock_cap)

## 0.430 (2026-12-19)

- Half a gigabyte less RAM for games with a painted ground: its texture sets go to the card in portions, and packing a map is one pass instead of one per mip level (the graphics driver keeps what it once set aside for either)

## 0.429 (2026-12-19)

- Worlds need far less memory: a mesh point takes 48 bytes on the card instead of 88 and names its surface in a table, maps are packed in RAM, and copies of meshes and maps that are seldom read lie in a temporary file (`ENGINE_SPILL=0` keeps them in RAM). A big town takes about 8 GB instead of 25, and 4 GB on the card instead of 9.
- In worlds that let go of their meshes, every big LOD set leaves the card when nothing draws it and is back before it is seen (`World::set_lod_detail_unload` still decides for a set).
- Models share their lists between copies: the lists in `SkinMesh`, `MeshMorph`, `Vec3Track`, `QuatTrack` and `AnimationClip::channels` are now `Shared<T>` instead of `Vec<T>`. Reading is the same; a list you build goes in with `.into()`.
- Frames behind a loading screen no longer count for `set_target_fps`: games began with short detail distances, and without GI and AO after a long loading.

## 0.428 (2026-12-19)

- Meshes take about 40 % less video memory: a vertex is 60 bytes instead of 96 (its surface sits once in a shared table of surfaces, the picture stays exactly the same). Mesh copies kept in RAM give back unused room, glTF models of many parts load without copying everything per part, and sounds are kept at half the size (16-bit).

## 0.427 (2026-12-19)

- A part of the world can have an exposed rock of its own (GroundLayers::with_exposed_rock_within), and under the land exposed rock stays the land's own rock only where the land's paint is that rock: a cave under a meadow keeps the cave rock

## 0.426 (2026-12-19)

- Meshes need far less memory: each point names its surface in 4 bytes instead of 84, and a world set to release its mesh copies keeps those of LOD levels that come back

## 0.425 (2026-12-18)

- Where a cliff's face stands out, a generator is told the ground and the face apart (WorldGenerator::density_on_face), so rock it measures from the ground no longer climbs over the wall's rim

## 0.424 (2026-12-18)

- Support crescent floor plans with tapered wings, a straight doorway and matching meshes, collision and resident movement. Keep the spill lip and falling water visible on small cascades by limiting spray height and the spread of foam with the drop.

## 0.423 (2026-12-18)

- Skinned UI notices: ui.notice (a glass pane with a title and a line that fades in and out) and ui.above (draw over everything else of the skin this frame).

## 0.422 (2026-12-18)

- Under the land the light probes take no light straight from the sky: daylight found down a tunnel's mouth no longer moves with the camera. How far the day reaches in is the land top's to say (README)

## 0.421 (2026-12-18)

- Screenshots without the UI (Screenshot::without_ui), and pictures written on a background thread so a screenshot key does not stall a frame (Screenshot::in_background, World::take_written_screenshots).

## 0.420 (2026-12-18)

- A tunnel through a block is dark by day: WorldGenerator::land_top tells the lighting where a roof over the ground shuts the sky out, so the daylight no longer stands in the far end of a tunnel and moves off as one walks in
- GroundLayers::with_rock_of_the_land keeps a region's own rock on the walls of a tunnel through it, where the world's cave rock would be painted

## 0.419 (2026-12-18)

- A removed entity leaves no animation events behind: riding into a river no longer crashes Solvane

## 0.418 (2026-12-18)

- A burning broken moon shines at every phase: its core lights the unlit face and its cracks glow brighter by night

## 0.417 (2026-12-18)

- Stream distant foliage in the terrain tiles with seasonal colour and canopy relief.

## 0.416 (2026-12-18)

- Rock is broken, not moulded: cliff relief is beds, joint columns and stepped blocks with flat faces (CliffFace::worn asks for the old soft relief), steep voxel ground is shaded by the planes of its triangles, and a plainly laid ground set keeps one repeat on steep faces

## 0.415 (2026-12-18)

- Keep natural bridges and high overhangs visible on distant terrain tiles using the same rock density as nearby voxels.

## 0.414 (2026-12-18)

- Query floors and ceilings at different levels of generated terrain and stream rock above the base height.

## 0.413 (2026-12-17)

- Faster frames with the picture kept: characters seen only through a doorway are posed only when that doorway shows them (no longer every character in every space whenever a portal is on screen); the far light probes take turns, near ones still every frame (the bounce light differs by a few 255ths at most); painted ground skips the natural ground's rock beds and flowers where paint covers them, and far cliffs read their normal and ORM maps as means like far flat ground; the cloud shadow in the air takes fewer samples on short sight lines.

## 0.412 (2026-12-17)

- Changing rooms updates only the affected objects. Reuse local shadows, skip hidden water and crowds, and keep stone textures aligned across split meshes.

## 0.411 (2026-12-17)

- A game that keeps a hitch log no longer prints instance-cull and full-sync lines to the console; they show only with ENGINE_CPU_TRACE=1

## 0.410 (2026-12-17)

- Grass, flowers and clover thin gradually as you walk. Small groups of trees and shrubs now fade throughout each detail change.

## 0.409 (2026-12-17)

- Looking up at a waterfall from the bank no longer shows a dark blue stripe across the crest. Swimming under the surface keeps its underwater reflections.

## 0.408 (2026-12-17)

- Leaves no longer flicker more since the foliage pass: each tuft of leaves keeps a steady seed and a gentler tilt

## 0.407 (2026-12-17)

- A lantern carried at the belt lights its bearer evenly: no dark side and no shadows swinging over the hero (Lamp::even_on_carrier)

## 0.406 (2026-12-17)

- Agent rules: agents merge their own work to main when it is ready, without asking, and start runs in their own cloud that take under 30 minutes without asking first

## 0.405 (2026-12-17)

- Foliage looks better at no extra cost: tree crowns and bushes now see the sun (their leaves no longer shade the whole crown in the shadow map), tufts catch the light one by one, sunlit leaves warm and shaded ones cool, backlit crowns glow; grass is a deeper green with a dark floor between the blades and lit tips; willows less lime, boxwood and field bushes less black. Measured on an RTX 5070: no change in GPU time.

## 0.404 (2026-12-17)

- Door steps that keep to the house: with Culture::wall_stairs a tall flight runs along the front wall to a landing at the door, not out into the street

## 0.403 (2026-12-17)

- Road signposts in the style of the people who live nearby, lettered with real names and distances

## 0.402 (2026-12-17)

- A text field asked for the keyboard in the frame it first appears keeps it (the party chat line opened by Enter).

## 0.401 (2026-12-17)

- Wheel areas (lists, pages, maps) never take the clicks of the buttons in their window, whatever the drawing order: the cheat menu's Library page had killed every other button. Text fields can take the keyboard on request (focus_field).

## 0.400 (2026-12-17)

- Painted ground no longer repeats in a grid: every set is laid in hex cells (GroundLayers::with_tiling: Hex, Upright, Plain), far ground fetches colour only, and the broad light-and-dark drift is stronger

## 0.399 (2026-12-17)

- Buildings left to ruin (worn insides, a roof fallen in through the floors) and staircases with nosed treads, strings, newels and turned balusters

## 0.398 (2026-12-17)

- Rivers and lakes no longer play the surf loop: only shallow water at the sea's own level breaks as surf (the river and stream loops still play where water flows)

## 0.397 (2026-12-17)

- The broken moon can burn: light through its cracks and torn side, a halo, sharp craters, and a tumbling stream of rubble from the wound (MoonSpec::glowing, shedding)

## 0.396 (2026-12-17)

- Marble floor texture no longer crashes: unbedded stone gets even grain instead of an infinite noise frequency (issue 476)

## 0.395 (2026-12-17)

- Blend moving waterfalls into their upstream currents, carry foam across uneven crests and follow the impact into the pool without a straight waterline.

## 0.394 (2026-12-17)

- Canopy cities now expose connected walking lanes for bridges, stairs and terrace rings, including on a headless server.

## 0.393 (2026-12-17)

- Allow 128 ground texture sets, including cave surfaces and GPU scatter masks, while keeping four weights per paint cell.

## 0.392 (2026-12-17)

- Skip character, crowd and water sheet draws hidden behind scenery. Start grouped draws near the camera when building the layout, and update character poses for the reflection faces being captured.

## 0.391 (2026-12-17)

- Anchor terrace braces to leaning trunks and let canopy towns survey their own trees and street networks.

## 0.390 (2026-12-17)

- Doorways can draw their far side only up close: World::set_portal_view_distance (Solvane uses 10 m from the player); farther away an opening shows its own colour (Mesh::opening_colour), fading in over 2 m, and its far side loads only 60 m ahead

## 0.389 (2026-12-17)

- Skip hidden town interiors, lights and instance batches. Reduce distant skinning and subpixel shadows, and reuse clean lamp and rain views.

## 0.388 (2026-12-17)

- Tests run where the work is done, not on GitHub: tools/check.py is the check before every merge (format, clippy for Linux and Windows, essential tests, version). The ci workflow runs only by hand.

## 0.387 (2026-12-17)

- Break up repeating rock on exposed cliffs and riverbanks. Living tree towns gain stairways around the trunks, high crossings and bark for roots grown to meet the land.

## 0.386 (2026-12-17)

- What arrives while the game plays goes to the card a little per frame: a new body's maps go up ahead of it within 3 ms a frame, and the materials step reads only the new things instead of every thing in the world; the hitch log names the parts (materials.*, maps.*)

## 0.385 (2026-12-17)

- The frame's threads (main, drawing, frame workers) keep to one hardware thread per core on Windows machines with six or more two-thread cores: a fight frame on a six-core PC went from 8.6 ms to 6.4-6.6 ms; ENGINE_FRAME_OWN_CORES=0 switches it off

## 0.384 (2026-12-17)

- The instanced batches' jobs table reads only the batches that changed (small life no longer makes it anew every frame), and a verify run fails when a table is made anew in nearly every frame

## 0.383 (2026-12-16)

- Grow canopy towns with living arches and hanging gardens or crystal vaults, with a walk from the ground up.

## 0.382 (2026-12-16)

- Follow a river through the crystal city, from the high pools to a split waterfall beneath the bridges.

## 0.381 (2026-12-16)

- Frames are drawn on a thread of their own while the game computes the next one, so a frame takes about the longer of the two instead of their sum (a fight in Solvane: 107 to 128 fps where it had 77 to 79). On by default; Settings::render_thread(false) or ENGINE_RENDER_THREAD=0 draws in step as before

## 0.380 (2026-12-16)

- The drawing code takes nothing of the world any more: the land's rules, the poses of animated bodies, the voxel land and the water are all brought over before a frame is drawn. No picture changes; it is the last step before frames can be drawn on a thread of their own

## 0.379 (2026-12-16)

- Draw waterfalls with GPU-driven curtains, spray and mist. Give still pools a moving current and foam.

## 0.378 (2026-12-16)

- Starting a program that makes trees no longer hangs now and then: the plant textures are built on two plain threads, because building them inside a parallel job could make a worker wait for itself

## 0.377 (2026-12-16)

- Walk through a crystal city on fourteen great trees. Plan a terrace around a leaning trunk and cross the gorge on 27 bridges.

## 0.376 (2026-12-16)

- Plan monumental trees without a GPU, then grow detailed bark and seasonal crowns at three levels of detail

## 0.375 (2026-12-16)

- The drawing code reads no entity of the world any more: the renderer keeps a small record per entity (texture, material, space) that sync writes; sync brings the lists of what each pass draws up to date itself; what is hidden (unseen things, rooms the camera cannot see into) reaches the passes as a per-frame list. Step A of stage 3 of the core refactor: no change to the picture or to games

## 0.374 (2026-12-16)

- Build curved, tapering walkways with matching floor queries and sweep profiles along 3D paths

## 0.373 (2026-12-16)

- Small life no longer makes the renderer sort and upload every instanced batch again in every frame (2 ms of each frame of a fight in Solvane; the gain is not yet measured on a real GPU): a batch that empties and fills again, a thing that moves in place and a change of rooms now cost new cull jobs only, and the list of shadow-casting batches changes only for the batches that changed. A rebuild meter names every table the renderer makes anew: in ENGINE_CPU_TRACE (rebuilds: <table>), the hitch log and every verify report (rebuilds), so the next one shows by name

## 0.372 (2026-12-16)

- Skirts that swing out of the thigh's way: a garment marked cloth lying on swinging cloth (a jerkin's skirt on a tunic's) swings with it, and swinging cloth is never cut into a see-through band

## 0.371 (2026-12-16)

- The CPU trace and the hitch log time the frame's lists on their own (render.lists): what filling lamps, decals, crowds and doorways for the drawing code costs each frame

## 0.370 (2026-12-16)

- Doorways reach the drawing code as a per-frame list: which openings a view looks through is asked of the frame's own list, and an opening's size is worked out once a frame instead of once per view. Nothing changes in the picture.

## 0.369 (2026-12-16)

- Give pitched houses swept ridge fins, scale tiles and basalt or sunstone fronts.

## 0.368 (2026-12-16)

- Damp caves: GroundLayers::with_damp_under_land wets the rock under the land in patches, glossy in the torchlight, with puddles in the floors' hollows

## 0.367 (2026-12-16)

- Water in caves and under roofs no longer mirrors or glows with the open sky: its sky light and reflections are dimmed by how much sky reaches it, as lit surfaces are.

## 0.366 (2026-12-16)

- Body effects, the outdoor spaces and crowds reach the drawing code as lists filled once a frame; a crowd's make-up is shared, its agents are copied

## 0.365 (2026-12-16)

- Drawing takes a Scene, not the world: the frame's view, its lists (lamps, reflection probes, decals, far views, filled once a frame) and lookups into the world's tables; drawing no longer writes to the world

## 0.364 (2026-12-16)

- Still water can have a surface the game shapes itself (StillWater::shaped): a sluice race or a weir's pour drawn and swum in like the lakes

## 0.363 (2026-12-16)

- Legs no longer vanish above leg armour, a tunic or a robe: dressing cuts inner cloth only where outer layers hide it in every checked pose

## 0.362 (2026-12-16)

- Still water: the shore ring under the ground never carries a pool's water into a hollow just past a thin ridge

## 0.361 (2026-12-16)

- The step that takes the world's changes reads its settings from the frame's View too (50 reads: instance submit, render origin, the live space, torch, time, shadows, light, camera, wind, vsync, grass reach, texture detail), so one frame uses one set of settings from sync to the last pass. The renderer now asks the world only for things, not for settings. The picture is unchanged (14 reference examples, pixel for pixel).

## 0.360 (2026-12-16)

- Open water carries wind waves between the swell and ripples. Reflections fade before the end of their reach.

## 0.359 (2026-12-16)

- A climber that lets go of a wall or jumps off it falls all the way to the ground: no new hold on the way down (CharacterState::off_wall)

## 0.358 (2026-12-16)

- Still water: pools in caves, cisterns and basins that nothing drains (StillWater, World::add_still_water), drawn by the same water pass as the lakes and swum in; the glow cave's pool is one

## 0.357 (2026-12-16)

- The renderer reads a frame's camera and settings from one View, copied out of the world once a frame, instead of asking the world at about 120 places while it draws: one frame now uses one set of settings from its first pass to its last. First step of moving drawing to its own thread. The picture is unchanged (14 reference examples, pixel for pixel).

## 0.356 (2026-12-16)

- World labels and the skinned target frame take a name look: bigger, bold, slanted, or an edge outside a thin dark line with a glow (NameLook), so a second fact like a mob's rank shows without changing the name's colour

## 0.355 (2026-12-16)

- tools/reference_set.py allows the lamps example the same rounding noise at its camp fire as the particle example (1 step of 255 on up to 100 pixels): all 14 examples now pass when shot twice from one build

## 0.354 (2026-12-16)

- Verify runs repeat exactly: they wait for the land their stream asked for, install and mesh all that is ready instead of stopping at a time budget, skip a resize event that brings the window's own size, and show the step's frame rate (frame.fps is 60)
- A change meter in the hitch log and the CPU trace (ENGINE_CPU_TRACE=1): how many parts and bytes a frame changed for the renderer
- tools/reference_set.py shoots 14 examples and fails when a picture differs from the saved ones, for changes that must not alter the picture

## 0.353 (2026-12-16)

- Break up straight ripples on water and carry foam down steep cascades.

## 0.352 (2026-12-16)

- Less work on the main thread: a sword, shield or lantern a character carries no longer counts as ground, so the feet stop searching the ground every frame (about 0.8 ms in a busy scene); the shared instance buffer no longer rebuilds its draw jobs every frame when something moves in place (about 1.8 ms). ENGINE_CPU_TRACE also lists the game's own parts (World::hitch_span) and the draws.* steps inside world.collect_draws.

## 0.351 (2026-12-16)

- Harbour paving follows the shore, with worn cart tracks, salt-darkened stone and a drain along the warehouses.

## 0.350 (2026-12-15)

- A console window can no longer freeze the game: what the game prints goes to the console through a background thread, so a click into the console window (which on Windows stops every write until the selection ends) holds only that thread. ENGINE_CONSOLE_RELAY=0 turns it off.
- The display's refresh rate is asked on a background thread; asking the display driver on the main thread twice a second could wait for seconds while a display changed mode.
- The UI's triangles are made on a thread of their own while the world syncs and draws, instead of on the main thread after it. The hitch log now times post-processing (render.post) apart from the UI (render.post_ui).

## 0.349 (2026-12-15)

- Invisible bodies: a veil body look turns a character to glass that bends the scene behind it (no shadow), unseen entities for what it holds, and buff icons that report clicks

## 0.348 (2026-12-15)

- No more long freeze when a camp of new creatures comes into view: their models go up a few per frame instead of all in one frame (ten took half a second).
- The hitch log is written by its own thread, and it now shows the main thread's time outside the four phases, so no stall goes unseen.

## 0.347 (2026-12-15)

- Skinned UI widgets and item cells know a double click (Hit::double_clicked, ItemHit::double_clicked): two clicks on the same widget within 0.4 s.

## 0.346 (2026-12-15)

- Stage initial mesh and material uploads behind the loading screen, prepare maps and camp scenery on workers, and share HUD image requests.

## 0.345 (2026-12-15)

- Stream town buildings and shared scenery without rebuilding the whole scene or refreshing distant foot placement. Prepared maps now keep shared pixels and classify transparency before upload.

## 0.344 (2026-12-15)

- Reuse instance culling buffers when only positions or visibility change. Share large draw lists across frame workers.

## 0.343 (2026-12-15)

- No crash when the GPU instance buffer outgrows the card's limit after a doorway into a town: Engine asks for the card's real buffer limits and repacks instead of growing past them

## 0.342 (2026-12-15)

- Skinned hair now draws dense locks with solid depth and blends fine wisps over them, with stable coverage during movement.

## 0.341 (2026-12-15)

- Ponds and rivers on the land no longer flood caves and vaults far below them: a character there stopped swimming for a moment under surface water

## 0.340 (2026-12-15)

- Standalone buildings can share one interior plan for rendering and collision, including furniture and entrance steps

## 0.339 (2026-12-15)

- Bald cypress: a swamp tree on a flared, fluted foot, hung with curtains of Spanish moss

## 0.338 (2026-12-15)

- Footstep moments measured from each walk or run clip (AnimatedModel::footfalls), so steps sound where the feet land

## 0.337 (2026-12-15)

- Improve hair and alpha-cutout rendering with alpha-weighted coverage-preserving mipmaps, alpha-tested skinned shadows, richer Kajiya-Kay strand shading, and border-locked cutout LODs.

## 0.336 (2026-12-15)

- Spell layers spiral around a hand, projectile or target, and cast effects now grow throughout the charge.

## 0.335 (2026-12-15)

- Opt into flowing filaments in fire and cloud, fine wavelets and torn foam on liquid, with texture size in metres that holds steady as a shape stretches.

## 0.334 (2026-12-15)

- Masonry walls show their stones again: the mortar sat in front of the worn block edges and covered all but each block's middle (dark walls flecked with pale dots)

## 0.333 (2026-12-14)

- Garment and model textures saved as grey with transparency (R8G8) load instead of stopping the game

## 0.332 (2026-12-14)

- Liquid shapes: bodies of water made of blobs that melt together (FxLiquid), refracting, tinted by depth, rippling and foaming like the lake; a water spirit and a slime in examples/liquid_shapes

## 0.331 (2026-12-14)

- Rate chevrons: a small HUD gauge for how fast health or mana refills

## 0.330 (2026-12-14)

- World::reset starts the world afresh while the program runs (back to a game's menu without a restart): the scene goes, settings and the sound device stay, ids keep counting, and the renderer drops every GPU copy of the old scene

## 0.329 (2026-12-14)

- Round masonry towers, columns and spires: whole, sheared clean along a slanted plane, or snapped off (Architecture::tower)

## 0.328 (2026-12-14)

- Distant characters use smaller textures. When video memory gets tight, the engine also compacts animated meshes, releases distant building detail sooner and streams a coarser horizon.
- Automatic quality now adjusts ground and character texture resolution during sustained rendering slowdowns and restores detail as performance recovers.

## 0.327 (2026-12-14)

- Songbirds settle on uneven ground and take flight when you approach, even if part of the flock is still landing.

## 0.326 (2026-12-13)

- Keep mapped rivers wet as the water window moves. Currents continue downstream and extra water can still move across the banks.

## 0.325 (2026-12-13)

- Release cached draw buffers after mesh and instance pages retire, including when a render pass is skipped.

## 0.324 (2026-12-13)

- Leave unused town plots open. Only gardens, wash lines and chicken coops get household hedges or fences.

## 0.323 (2026-12-13)

- Bounce light (GI) keeps its probe history when the probe box steps while walking, and settles over a second once the camera stands still, so lamp-lit floors and ceilings stop shimmering

## 0.322 (2026-12-13)

- Cargo now reports the Engine release in build logs and dependency lockfiles. The release tool keeps both Cargo entries in sync with the changelog.

## 0.321 (2026-12-13)

- Video textures stay uncompressed: a texture the game rewrites (update_texture_rgba) is stored again as plain RGBA, not BC7, so video frames no longer show as block garbage on cards with BC7

## 0.320 (2026-12-13)

- Textures the game made can be shown on a mesh and have their pixels replaced each frame (video), and be freed

## 0.319 (2026-12-13)

- Build walkable stone galleries, vaulted bays, pointed gates, lancets and straight or curved stairs with matching collision and opening bounds.

## 0.318 (2026-12-13)

- Minimap pointers (MapPin::Pointer) are larger, with a dark edge and a stronger glow, so they read on the dial

## 0.317 (2026-12-13)

- Minimaps can point beyond their rim: MapPin::Pointer(deg) is a brass arrowhead for the dial's ring

## 0.316 (2026-12-13)

- Doorways no longer go black in the last steps before them, the look calls keep a game's field of view and near plane, and bounce light from small lamps no longer flickers

## 0.315 (2026-12-13)

- Let games save or ask for confirmation when the player closes the window (#394)

## 0.314 (2026-12-13)

- Keep field tracks off town walls and retain connected yard fences (#391)

## 0.313 (2026-12-13)

- Sparse oak leaves stay on their branches as detail changes. GPU texture compression keeps fully opaque and empty blocks exact, so solid surfaces stay solid. (#389)

## 0.312 (2026-12-13)

- Many doorways in view no longer crash the renderer: near doorways show first, and ones past the frame's budget of views show nothing beyond them (counted in OcclusionStats::doorways_over_budget)

## 0.311 (2026-12-12)

- New texture layer FacadeLayer::Marble: polished cream marble slabs with long, forking golden-grey veins, for gallery and palace floors

## 0.310 (2026-12-12)

- Custom materials with the same shader share validation and GPU pipelines while keeping independent animation and blending.

## 0.309 (2026-12-12)

- Rooms seen through a doorway are lit: lamps behind an opening into the same space are no longer culled by the main view alone

## 0.308 (2026-12-12)

- Break down queue, exposure, visibility and profiler time in frame traces. Give shattered moons weathered plates and sunlit impact rims. Let games check harbour approach clearance for extra quay fixtures.

## 0.307 (2026-12-12)

- The hitch log now warns once per sustained slowdown. It reports slow-frame frequency, the busiest phase and average rendering workload.
- Distant plants sharing a model no longer need a shadow draw when only the gap between their tiles meets the light view.

## 0.306 (2026-12-12)

- Broken moons cast a jagged silhouette against the stars. Split plates, sunlit debris and drifting silver dust follow the orbital plane.

## 0.305 (2026-12-12)

- Walk from the market through a harbour gate and up onto solid quays, piers and breakwaters. Port streets and pier approaches stay clear of cargo, walls and shallows.

## 0.304 (2026-12-12)

- Town fixes from Grom-Vash: an open (walk-in) building's heavy door no longer leaves its iron straps floating as bars across the doorway, and back yards fence each shared edge once, never cross their fences and leave thin scraps unfenced (no more fence mazes).

## 0.303 (2026-12-12)

- A lamp carried close to a body (a belt lantern, a torch in hand) is no longer blocked by that body: Lamp::carried_by(hero), and lamps mounted with attach_lamp/attach_lamp_to_bone ignore their carrier by themselves. The lamps example's walker now loads its model and has a walker view.

## 0.302 (2026-12-12)

- Animate particle masks over their lifetime and space trails smoothly along moving emitters (#370).

## 0.301 (2026-12-12)

- The `target_top` spell anchor keeps overhead signs a steady height above short and tall characters.

## 0.300 (2026-12-12)

- Play continuous spell particles even when there is no opening burst. Reject invalid drag when loading the effect.

## 0.299 (2026-12-12)

- Hair cards and lashes now write depth only where the shaded strand covers a sample. Overlapping strands keep their order with ambient occlusion enabled, including under MSAA (#362).

## 0.298 (2026-12-12)

- Keep skin beside clothing openings when trimming animated outfits and measure gaps in the dressed silhouette.

## 0.297 (2026-12-12)

- One copy of the GPU setup code: bind group layouts, samplers and one-buffer bind groups come from render::gpu_kit (141 hand-written layout entries and 9 samplers replaced, about 900 lines fewer, the same pipelines). The last ENGINE_* switches (window, screenshot, pacing, hitch log, occlusion, present mode, MSAA, audit log, tonemap, depth of field and more) read through engine::env, so a typo stops the run there too.

## 0.296 (2026-12-12)

- UI clicks never get lost: one input router for the skinned UI (clicks, drags, drops, wheel, Escape follow drawing order), and ui.window for every window, book and modal question

## 0.295 (2026-12-12)

- One copy of the small things: seeded random numbers and hashes (engine::rng, replacing 9 copies of the same generator), background threads that always run at low priority (parallel::spawn_background and Job; four engine threads were missing it), and one meaning for every ENGINE_* switch (engine::env: a typo now stops the run instead of doing nothing).

## 0.294 (2026-12-11)

- Realistic hand-wide Oak and Pine bark, full-black alligator-charred deadwood (char_m >= 2.5), and weathered grey-olive lower-limb moss beards

## 0.293 (2026-12-11)

- Big towns no longer fill the graphics card from afar: a building's close-up mesh leaves the card past about 350 m (2.5x the distance it is drawn at) and comes back from about 280 m, packed on a background thread (World::set_lod_detail_unload, on for town pieces). Terrain colour textures are BC7, and imported material albedos no longer keep an unused plain copy.

## 0.292 (2026-12-11)

- The auto-attack toggle reads clearly when on: a dark ember face, a warm ring and a softer halo (was washed out), bolder crossed swords

## 0.291 (2026-12-11)

- Backtick (the key left of 1) as a bindable key, crossed swords for round buttons, and ui.round_toggle: a round button lit while it is on (Solvane's auto-attack button)

## 0.290 (2026-12-11)

- CI no longer runs apt-get every time: libasound is unpacked once and cached

## 0.289 (2026-12-11)

- Clicks go only to the window drawn on top: skin click areas stack in drawing order (a button made earlier no longer sits above a window opened later), and SkinUi::hit_rect / hit_disc give games clickable parts of their own drawing that follow the same rule.

## 0.288 (2026-12-11)

- Town walls drawn whole: no wall stretch goes missing between cells while its solid stands (Valenport's see-through gap)

## 0.287 (2026-12-11)

- Games can open borderless full screen from the start (Settings::fullscreen); verify runs stay windowed

## 0.286 (2026-12-11)

- CI: back to plain apt-get (the cached .debs broke on a runner image update)

## 0.285 (2026-12-11)

- CI: cached apt packages and a cache of its own for the vendored wgpu build

## 0.284 (2026-12-11)

- CI: clippy and the tests run in parallel jobs, and the vendored wgpu really stays cached: a run takes about 2 minutes

## 0.283 (2026-12-11)

- Cave walls and floors without a grid of repeats: hex-tile sampling for the rock under the land

## 0.282 (2026-12-11)

- Starting at a big town no longer holds one loading frame for 7 s: the ground paint maps are built on the stream's workers (the stream waits for them before it is ready), and the ground texture sets' mip levels are made by GroundLayers::new on the loading thread. The hitch log names the parts of the stream update and the terrain sync.

## 0.281 (2026-12-11)

- CI no longer rebuilds the vendored wgpu every run when it has not changed

## 0.280 (2026-12-11)

- Cave floors under the land no longer repeat like a chessboard: patches of a second sample at another scale break the tiles up close

## 0.279 (2026-12-11)

- Storm lightning (cloud backlighting, local directional flash and optional forked bolts via World::trigger_lightning), procedural rolling thunder (Sound::thunder and Stock::Thunder), and broken-window slanted rain breaches (ParticleEmitter::rain_breach and World::add_rain_breach)

## 0.278 (2026-12-11)

- Valenport on a laptop: feet search the ground only near them (butterflies are not ground), small life remembers roofs, sound's open-air check casts a ray a frame, long loading frames go into the hitch log

## 0.277 (2026-12-11)

- A selected target's name gets a chevron over it (Label::mark), shown at any distance and kept clear in a crowd. Decals on the ground now show on the grass blades growing in them too (a ring round a target, a scorch mark in a meadow)

## 0.276 (2026-12-11)

- Caves and dug passages wear their own rock: GroundLayers::with_under_land puts a walls layer and a floors layer on the voxel ground under the land, instead of the paint of the land above

## 0.275 (2026-12-11)

- Agent rule 13: almost nothing is smooth

## 0.274 (2026-12-11)

- A UI skin made with share_images() keeps the pictures it reads decoded for all its copies: a loading screen shows on its first frame what the game showed before it (the same pictures), with no gap; they are let go when the screen has faded

## 0.273 (2026-12-11)

- Living lights and strange minerals: glow-jellies and wisps that carry their own light, glow-worm ceilings, glowing braided veins over any rock, geodes and crystal clusters (example glow_cave)

## 0.272 (2026-12-11)

- A town's mesh memory really leaves: when the mesh arena gives a page back, the draw lists, bundles and shadow views holding its buffers are recorded anew (census gpu_pages_live_mib, checked by examples/town_churn). Painted ground layers are stored as BC7 too. Software renderers skip texture compression unless ENGINE_TEXTURE_COMPRESSION=1

## 0.271 (2026-12-11)

- Material maps (material sets, imported albedo, character maps) are stored as BC7, a quarter of their memory, encoded on the GPU (ENGINE_TEXTURE_COMPRESSION=0 to compare). The gpu memory log line is followed by every live buffer and texture by name, to find what holds video memory

## 0.270 (2026-12-11)

- Video memory comes back when a town goes: a town's LOD sets keep their own geometry pages, buffers and textures come from blocks of at most 64 MiB, and the memory log and verify report count every buffer, texture and memory block (examples/town_churn checks it)

## 0.269 (2026-12-11)

- Meshes take about a quarter less video memory (96-byte vertices, same picture); a town's mesh pages go back to the card when the town is despawned (pages grouped by square kilometre); the gpu memory line, the census and the verify report show the driver's own memory use and budget and split mesh memory into geometry and instances.

## 0.268 (2026-12-11)

- Name labels never cover each other: in a crowd a farther name steps up above a nearer one

## 0.267 (2026-12-10)

- Fire-charred woods: Decay::char_m blackens a tree's bark from the foot up, deadwood_model_charred burns stumps and logs

## 0.266 (2026-12-10)

- Clothes no longer clip in motion: fitted garments are pinned to the body in strict layer order when dressing (no simulation, nothing per frame); only hems off the legs are cloth, outer cloth drawn on the inner cloth

## 0.265 (2026-12-10)

- Stone pines and olives: two Mediterranean tree species (TreeSpecies::StonePine, TreeSpecies::Olive) with an olive bark and leaf cell; vegetation view ENGINE_VEG_NEW=12.

## 0.264 (2026-12-10)

- Fen moss up close: beards of separate thin strands you see through, two crossed narrow cards, a lighter grey-green than the bark; distant trees keep a dense moss card. Vegetation view ENGINE_VEG_NEW=11 looks up into a fen oak.

## 0.263 (2026-12-10)

- Water can mirror less: WaterLook::reflections (1 = clean water; the swamp preset 0.55) for scummy bog pools whose murky colour shows even at a low angle

## 0.262 (2026-12-10)

- Fen trees shrouded in moss: long dark grey-green beards hang all along every limb and the upper trunk (far off too), the crown thinner, so a fen oak reads as a dark shaggy mass

## 0.261 (2026-12-10)

- Fen tussocks: a dark, lumpy moss cushion mostly hidden under denser, duller sedge (no sun glowing through); worn trees far off keep a few thin sickly cards on bare limbs instead of a round green hull

## 0.260 (2026-12-10)

- By day the Pale Crown's debris is only a soft ghost of a ribbon: no star-like shards, no Milky-Way streaks in an afternoon sky

## 0.259 (2026-12-10)

- Fen trees the opposite of pristine: hanging moss beards, moss and lichen on bark, thin sickly yellow-olive crowns, dead lichen-crusted snags and mossy logs (tree_model_decayed, Decay); fen tussocks (moss cushion and sedge) as a GPU ground scatter kind (ScatterKind::Tussock)

## 0.258 (2026-12-10)

- Ground under thin grass can keep its own painted colour (GroundCover::soil), for bogs, red earth and ash

## 0.257 (2026-12-10)

- War towns lie littered: bones, fallen blocks and dry scrub down every street, more bone totems; village view lane

## 0.256 (2026-12-10)

- Weeping willows that weep (tresses of hanging strands to the ground, near and far) and hedgerows: clipped or grown-out hedge sections, on an earth bank or in blossom, that join along a line (hedge_model, places_along, solids)

## 0.255 (2026-12-10)

- Cloth simulation overhaul (Phase 3): automatic low-res meshopt proxy simulation cages (~180 particles, 5x-9x reduction, ~11x speedup) with joint-aware attribute preservation, barycentric + normal-offset skin-wrap bindings, GPU skin-wrap in cs_skin, and 5x-10x smaller per-frame cloth_buf uploads

## 0.254 (2026-12-10)

- Colour mixer in the grade (ColorMix): strength and hue per colour range, so a look can calm the sky and lift golds and greens

## 0.253 (2026-12-10)

- Cloth simulation overhaul (Phases 1 & 2): XPBD + Long-Range Attachment tethers, Max-Distance + Backstop spheres, tapered-capsule colliders, underlying-surface dressing clearance + Garment::rigid()/cloth(), GPU cloth normal blending in cs_skin, and frustum/room/top-6 visibility budget restoring Wave 5 frozen-pose skip

## 0.252 (2026-12-10)

- Orc war towns (Grom-Vash): Culture::orc_fortress builds banded basalt blockwork under flat crenellated roofs with beam ends, hide awnings and hangings, a stepped keep with fire-cage towers, a duelling arena of stone terraces in the market (open where the streets come in), braziers, banners, skulls on stakes, racks, chained standing stones at the gates and bones strewn round them; new Blockwork material, RoofCover::Flat, settlement::fortress. Village example VILLAGE_CULTURE=orc_fortress (views arena, keep).

## 0.251 (2026-12-10)

- A new haze or air no longer stalls a frame: Engine builds the new sky in the background and keeps the last one meanwhile (about 13 ms on the main thread each time before)

## 0.250 (2026-12-10)

- A menu bar for game windows: a slim brass rail of small glass buttons, one per window, each with its key under it and in a tooltip (ui.menu_bar, MenuIcon, MenuBarLayout); examples/ui_skin shows it

## 0.249 (2026-12-10)

- Rift openings strong at the tear and clear in the middle (Mesh::opening_opacity_centre); opening opacity blends across faces

## 0.248 (2026-12-10)

- Pocket worlds behind a rift: custom materials and particles now draw in views through portal openings (ParticleEmitter::in_space), Mesh::rift_opening/rift_outline for a torn opening, Mesh::opening_opacity for see-through openings (TAA-blended), openings never cast shadows, World::set_portal_enabled no longer rebuilds the renderer (switch rifts per cast); example rift_planes

## 0.247 (2026-12-09)

- Mega-buffer GPU-driven indirect instancing for opaque prop batches: unified GPU instance mega-buffer with incremental range-allocator patching and GPU-to-GPU growth, single-pass compute frustum + Hi-Z + room-visibility culling and compaction, multi-draw indirect collapsing across depth_prepass_solid and world passes, audit/stats reporting, and llvmpipe texture-array partial-quad guard

## 0.246 (2026-12-09)

- Ability buttons can show that an on/off power (a song, a stance, a form) is on: AbilitySlot::active lights the socket with a warm breathing halo.

## 0.245 (2026-12-09)

- Unified GPU-driven biome scatter layer (GroundLayers::with_scatter, ScatterRule, ScatterKind): up to 16 data-driven ground-clutter rules (pebbles, twigs, fallen leaves, mushrooms, ferns, reeds) with integer-cell GPU compute placement, frustum culling, painted-layer/slope/altitude/clumping evaluation, Early-Z indirect indexed rendering (zero discard), and zero GPU cost when unused

## 0.244 (2026-12-09)

- New cloth eases in beside the frame: a character that appears no longer costs about 45 ms of the main thread for its cloth

## 0.243 (2026-12-09)

- Ctrl+Enter (or Alt+Enter) switches any game between windowed and full screen; Enter alone in menus doesn't fire with it

## 0.242 (2026-12-09)

- Characters whose dressing hides a garment whole no longer crash on their first frame (an empty index buffer)

## 0.241 (2026-12-09)

- Cached static sun-shadow cascades (on by default): 3-state static/swaying/moving caster split in GPU shadow culling, zero-copy/zero-pass HitSkip when no dynamic casters are present, 1/8-radius anchor stability for mid/far cascades and rotation-stable camera focus, swaying-near-cascade and thrash guards, and per-frame cache stats in gpu_profile

## 0.240 (2026-12-09)

- Faster depth prepass, grass, loose stones, GPU-scene culling, ground paint, voxel visibility and lamp shading without changing how anything looks: fragment-less solid static depth prepass, compute-culled grass with Early-Z solid/cutout split and indexed back-face-culled loose stones, single-pass two-sided lamp shading on grass, direct-only CPU culling when the GPU scene is active with front-to-back sorting and integer multi-draw keys, dirty-gated ground paint uniform uploads, cached per-frame voxel chunk visibility, and faster lamp loops

## 0.239 (2026-12-09)

- Loose cloth moves as cloth: dressing marks garments mostly off the skin as cloth, and the renderer simulates them (Verlet with constraints, two substeps a frame) against capsules fitted round the limbs and against the skin and garments underneath, so skirts, robes and hems swing with the stride and stay outside the legs for every garment at once. Garment parts poking through as authored are hidden under what covers them (boots over hose, gloves under mail). Cloth is simulated within 25 m of the camera and rides on the skin beyond.

## 0.238 (2026-12-09)

- Faster characters, occlusion pyramid, and reflections without changing visual quality: single-pass GPU compute skinning with ping-pong deformed buffers, coarse pose/upload culling, and solid submesh depth-only prepass; multi-mip LDS compute Hi-Z pyramid downsampling; leaner SSR with cached capture bindings, separate R16Float depth plane, and probe skip on clean hits

## 0.237 (2026-12-09)

- Faster TAA, post-processing, SSAO, sky, GI and water without changing visual quality: zero-copy TAA/lens/post ping-pong, LDS compute TAAU with fused RCAS, parallel compute eye adaptation, Rg11b10Ufloat bloom, single-fetch screen AO, late sky and Rgba16Float hardware-filtered sky-view LUT, ping-pong GI probes with 1-tap sun visibility, and frustum early-out for water

## 0.236 (2026-12-09)

- Faster animation, foot IK, streaming, physics solids, crowds, LODs, and per-frame CPU updates

## 0.235 (2026-12-09)

- Faster ground, character and world shaders without changing how anything looks: depth-only voxel prepass, Early-Z and early cutout discard on characters, packed ground paint maps and hardware-filtered sward, shared 3D noise texture, fewer redundant texture fetches, and incremental GPU scene updates when room visibility stays unchanged

## 0.234 (2026-12-09)

- Load self-contained glTF/GLB models and animations directly from memory (Model::load_bytes, Model::load_scene_bytes, AnimatedModel::load_bytes, and their *_with forms)

## 0.233 (2026-12-09)

- Sharper textures while TAA upscales: below 100% render scale, ground, material and leaf textures pick the mip the window's own pixels would, so cobbles keep more of their detail

## 0.232 (2026-12-09)

- When the engine has to stop (the GPU driver reset, a worker thread panicked, GPU memory ran out) it writes a crash report with the error, GPU and driver, versions, camera place and the last frames' timings, and on Windows tells the player in a message box where it is
- On NVIDIA's Vulkan driver the GPU now carries checkpoints at every pass, so a driver reset says in the error and crash report which pass the GPU hung in (`ENGINE_GPU_CHECKPOINTS=0` turns them off).

## 0.231 (2026-12-09)

- A panic on a worker thread stops the game with an error instead of leaving it on the loading screen; DirectX 12 without the DXC compiler says so at start

## 0.230 (2026-12-09)

- Faster frames, same picture: characters drawn with fewer triangles in the distance (every pass, shadows by texel size), the TAA resolve as a compute pass, sharper render-scale upscaling with less smearing at moving edges, a GPU profile that splits fx, reflections, motion vectors and TAA, and a clear error when the GPU driver resets instead of a frozen window

## 0.229 (2026-12-09)

- Distant shadows draw trees and props with a sixth of their triangles: the far sun cascade is cheaper, same look

## 0.228 (2026-12-09)

- Loading screens can draw pictures in meshes of their own: SkinUi::image_texture gives a skin image's texture (tiling if asked), and LoadingScreen::images reads them on the main thread too, so the fade shows them

## 0.227 (2026-12-09)

- The voxel ground's noise comes from one texture fetch instead of eight hashes: the same look, cheaper to draw

## 0.226 (2026-12-09)

- Automatic occlusion culling weighs what it hides by triangles and counts instanced props (stalls, crates, plants) too, so it switches on in towns where it pays
- The frame-rate tuner (`set_target_fps`) lowers the render scale first, down to `set_min_render_scale` (default 0.67), and TAA upscales; it raises it again when there is room

## 0.225 (2026-12-09)

- Clothes that never tear: dressing blends or restores the weights where cloth would tear (a hem between the legs, mail by the arms); dress::tears and dress::stretch measure it

## 0.224 (2026-12-09)

- Clothes that never clip: `AnimatedModel::dress` makes garments follow the skin under them, blends loose cloth smoothly, leaves out what an outer garment covers and what still comes through in the body's clips; `dress::clipping` measures it; `Dresser` keeps its work per garment and pair, so later outfits of a body are quick.

## 0.223 (2026-12-09)

- Lamp shadows take turns: each face of a lamp's shadow is drawn every third frame (World::set_lamp_shadow_refresh), so four shadowed lamps no longer redraw 24 faces of a town every frame

## 0.222 (2026-12-09)

- Cliff faces: gorges, road cuts and cliffs stand in rock beds and jointed blocks near the camera instead of smooth walls (WorldGenerator::cliff_face, landform::CliffFace, examples/cliff_faces)

## 0.221 (2026-12-08)

- Reeds: reed_model, bulrush clumps for the shallows of lakes and ponds

## 0.220 (2026-12-08)

- Ponderosa pines: TreeSpecies::Ponderosa, a tall orange-plated stem bare below an open crown of needle tufts

## 0.219 (2026-12-08)

- Gentler wakes: a swimmer pushes the water aside in small strokes, not a churned pool

## 0.218 (2026-12-08)

- Swimmers and waders leave a wake (bow wave, rings, foam) in simulated water; grass stops at the waterline; a climber no longer counts as swimming

## 0.217 (2026-12-08)

- Characters that climb: they take hold of walls and cliffs they walk into, climb up, down and sideways, pull themselves up onto ledges and boxes (Character::climbs, World::let_go)

## 0.216 (2026-12-08)

- Ferns: fern_model(variant), knee-high bracken rosettes of arching fronds for forest floors

## 0.215 (2026-12-08)

- Characters that swim: they float in deep water, dive and rise, splash when they fall in and stand up in the shallows (Character::swims, World::set_water_level)

## 0.214 (2026-12-08)

- Maps on the UI skin: game textures and round windows, a brass dial and compass rose, vellum page edges and map pins (world map and minimap)

## 0.213 (2026-12-08)

- A game's own changelog in the What's new button: World::set_game_changelog(name, text) shows the game's version on the button and lists the game's changes first, the engine's folded below

## 0.212 (2026-12-08)

- Loose stones on painted ground: GroundLayers::with_stones lays real little stones near the camera, made on the GPU like the grass

## 0.211 (2026-12-08)

- Doorways that work from both sides: two portals back to back look and walk through each from its own side (a view through one face no longer looks back through the other)

## 0.210 (2026-12-08)

- Stumps and fallen logs: stump_model and log_model grow deadwood in each tree species' own bark, with growth rings on the cut ends

## 0.209 (2026-12-08)

- Hand IK finds a four-legged rig's front paws (fore_paw.L/R), so an animal can reach for a point

## 0.208 (2026-12-08)

- Grass tufts no longer sit on a chess grid: each blade joins the nearest tuft on a turned, noise-bent lattice, some blades stand loose between tufts, and both grass grids share the tufts.

## 0.207 (2026-12-08)

- Grass fades into the distance: blades thin out by lot, the ground under and beyond them wears the sward's colour, and the grass map is made ahead of a moving camera, so the grass no longer ends in a line or pops in as you move.

## 0.206 (2026-12-08)

- Up to 64 ground texture sets: each paint map cell keeps its 4 heaviest sets (id and weight), so a big palette costs texture memory for its sets but nothing more per pixel.

## 0.205 (2026-12-08)

- World::materials_ready / material_ready: whether custom materials have finished compiling, so a scene can wait behind a fade instead of popping in

## 0.204 (2026-12-08)

- Steppe grass: long grass on ground that is not green stands as straw instead of green, and wildflowers keep to green ground.

## 0.203 (2026-12-08)

- Mesas and buttes for streamed land: landform::Mesas gives flat tops, sheer cliffs, talus and tiers; GroundLayers::with_strata paints layered rock beds on cliffs, near and far; the foot of a cliff is no longer taken for a cave, and flowers keep off bare ground.

## 0.202 (2026-12-08)

- Small life keeps out from under roofs: lamps in a room draw no moths, no butterfly, bird, firefly or midge is dealt or goes indoors (World::roof_over)

## 0.201 (2026-12-08)

- The sun's static shadow cache is off by default: it measured dearer than drawing every caster (in a forest 9 ms against 5.3 ms of shadow pass on an RTX 5070). World::set_shadow_cache(true) or ENGINE_SHADOW_CACHE=1 turns it on.

## 0.200 (2026-12-08)

- The sun's shadow cache fills only when a cascade's casters held still for one draw; walking through woods it drew everything twice. The hitch log counts cache fills and plain draws.

## 0.199 (2026-12-08)

- Walking through woods costs far less shadow drawing: a sun cascade that moved since it was last drawn is drawn plain instead of refilling its still-shadow cache every frame

## 0.198 (2026-12-08)

- Hidden doorways are skipped also while the GPU profile runs (its wait mapped the answers before they were read)

## 0.197 (2026-12-08)

- A townsfolk look can bring its far model made ahead of time (PersonLook::prepare_far), so adding a town's looks takes no frame

## 0.196 (2026-12-08)

- Doorways hidden behind rock or walls no longer draw what lies beyond them: a dungeon mouth 150 m away through the hill cost 13 ms a frame. The GPU profile times doorway views on their own.

## 0.195 (2026-12-08)

- Forests cost far less shadow drawing: from 40 m on, trees that sway are kept in the still-shadow cache (shadow pass 40% cheaper in the open world example)

## 0.194 (2026-12-08)

- New characters and crowds no longer stop a frame when they first appear: their vertices, morph table, reach and baked clips are made on a background thread (they show a frame or two later)
- `ENGINE_LAMP_SHADOWS=N`: at most N lamps cast shadows, to compare frame times (a town's fires and lamps each draw six shadow views every frame).

## 0.193 (2026-12-08)

- Herd animals can come into a town without a long frame: Animal::prepare_far (and FarModel::simplify with CrowdProfile::far_simplified for any crowd) makes a crowd's simplified far model ahead of time, on any thread; adding the herd then only takes it (it took tens of milliseconds per kind in the frame of the first herd)

## 0.192 (2026-12-08)

- Inns look used: the lime wash is worn through in patches, dirty at the foot and sooted over the fire, the ceiling darkened by years of smoke; windows have frames, mullions and transoms; sacks stand by the counter. Towns can light their windows at night (TownLook::lit_windows): a little over half the windows of three houses in four glow warm from dusk, close by and across the land.

## 0.191 (2026-12-07)

- People who go into an open building are seen there: an inn's guests at its seats, the keeper serving and carrying, cooks at the range, a temple's visitors in the pews (TownLife::open_rooms, InteriorFloor); a town's people come out a few a frame and become full characters two a frame, so a town appearing never stalls one

## 0.190 (2026-12-07)

- Trees, rocks and fences can be solid at almost no cost: Tile::add_solid and World::add_solids take posts and boxes (TreeModel::trunk_solid, RockModel::solid) that become colliders only near a body; World::slide, solid_blocks and free_place move mobs and animals round them without physics; a town's paddock fences, yard fences, hedges and haystacks are solid (town_solids_on, spawn_town_solids_on, and prepare_town with solids); herd animals no longer pass fences

## 0.189 (2026-12-07)

- The hitch log stays quiet under a loading screen: there the main thread is meant to load (the screen has its own thread), so its long frames are not hitches. After loading the log should be empty. ENGINE_GPU_PROFILE_EVERY no longer hangs a game that starts under a loading screen (seen on Windows: the game froze and the device was lost). Frames drawn under the loading screen skip post-processing and the UI, and their timestamps were resolved anyway; a stamp that was never written makes some drivers wait for good. Only frames that wrote every stamp are timed now, and the wait for the result polls until it is there (another thread polling the device could make a single wait miss it)

## 0.188 (2026-12-07)

- Towns that come into view cost no frame: prepare_town builds a town off the main thread, PreparedTown::spawn_some hands it over a little each frame. And a town takes gigabytes less memory: every mesh a texture layer or the vegetation atlas textures now shares its maps' bytes (a town's thousand pieces and each ivy had their own copies, about 3 MB and 16 MB a mesh); TextureLayer's albedo, normal and orm are MapBytes (make them from a Vec<u8> with .into()), Mesh::set_albedo_map sets a shared map

## 0.187 (2026-12-07)

- The cave lighting's land-top map is resampled on the stream's worker; the main thread only uploads it

## 0.186 (2026-12-07)

- Bivouacs: `settlement::camp::plan_bivouac` lays out the small open camp of a scouting party, bandits or hunters (a cook fire with a spit on trodden ground, hide lean-tos with bedrolls, logs to sit on, a bone totem with skulls and red rags, a drying rack, spears in the ground, bones; `BivouacSite::stones` adds an arc of standing stones behind the totem), drawn like a war-camp by `spawn_camp`. Camps now say where their people are: `CampPlan::spots` (sit by a fire, sleep on a bed, stand guard at the edge, cook, chant before the totem, stand about), `CampPlan::trodden` (ground worn bare) and `CampPlan::solids()` (what one cannot walk through, as posts; every spot lies clear; `draw::spawn_camp_solids` adds them as colliders). Example: `VILLAGE_CULTURE=bivouac` (views camp, fire, aerial).

## 0.185 (2026-12-07)

- The hitch log names every file the main thread read in a slow frame (models, animated models, images, sounds, effects, skins), with the time each took: a file loaded while the game plays stops a frame, and now it says which one. Loads during setup (the first frame) and on other threads are not listed

## 0.184 (2026-12-07)

- A new person or animal no longer stops a frame to read through its maps: each map's hash (the renderer shares textures by it) is worked out once and kept with the bytes, where before every new townsperson had all its maps read again, megabytes each, on the main thread. Loading a model works the hashes out on the loading thread; AnimatedModel::prepare does it for models built in code. The hitch log names the parts of a model's first drawing (skinned.morph_table, meshes, map_hashes, map_uploads, reach)

## 0.183 (2026-12-07)

- The frame comes first: the main thread and the frame's threads run one step above normal priority (Windows), so loading threads and other programs cannot take their core for a time slice while every core is busy (ENGINE_FRAME_PRIORITY=normal turns it off). UI skin images are read and shrunk on a background thread at first use instead of stopping a frame (they show a frame or two later; preload still reads at once). The hitch log now also says how many cores the game and the whole machine kept busy, and how long the main thread waited for the frame's threads

## 0.182 (2026-12-07)

- Cats: a town whose perches lie outside the home or are walled in no longer fails to start; cats up on a perch at the start stay a good while; a town's cats are dealt its coats evenly; a home without room gets fewer cats; Cats::prepare makes the crowds while loading

## 0.181 (2026-12-07)

- Streamed sounds: `SoundStream` plays a sound file (wav, ogg, mp3, flac) while it is read, for recorded music and other long pieces: a three minute piece costs a few hundred kilobytes where `Sound::load` holds 60 MB. It is a live sound (`world.play_live`), ends by itself at the end of the file, and its `StreamClock` tells where it is, so `SoundStream::open_at` can go on from there after a fight.

## 0.180 (2026-12-07)

- The last two loops a running game reached on the shared rayon pool from the main thread (new LOD sets, ground meshes of uploaded meshes) run on the frame's own threads, so they cannot stall a frame for a clock tick or two on Windows either; background workers keep the work they share out to themselves. The hitch log says how long the main thread itself was on a CPU in each phase of a slow frame (far less than the phase took: it waited, for other threads, a lock, the GPU driver or a core), and ENGINE_HITCH_LOG=<file> turns the log on for a game that does not set one. `World::set_hitch_ms` sets from where a frame counts as a hitch (33 ms to start with).

## 0.179 (2026-12-07)

- Rays and sphere sweeps hit collider boxes (World::add_collider_box: a camera stops at a town's house walls, a ray up finds the roof). Inn second pass: a fieldstone chimney to the ceiling, a pelt rug and fur throws with ragged edges, armchairs with turned legs and arm rails, barrels, sacks and a chest along the taproom's free walls

## 0.178 (2026-12-07)

- Caves stay dark by day: under the land there is no sunlight through the hill, no open-sky light and no daylight haze, so a cave is lit by its torches and by what really falls in through a mouth or a shaft

## 0.177 (2026-12-07)

- Cats keep to the houses: some start the day up on a barrel, bench or post, the others close by, and wanderers turn back. A town can keep cats of several kinds (coats) by share: Cats::add_town_of

## 0.176 (2026-12-07)

- No more single frames of 30 to 50 ms every few seconds on Windows while the world streams (a visible stutter in animation). The frame's parallel loops (clocks, feet, poses, LOD lists, shadow and draw recording) ran on a rayon pool, whose waiting threads yield their core; Windows hands a yielded core to any ready thread, a background worker too, and returns it one or two clock ticks later. The frame now has worker threads of its own that sleep instead, work beside the asking thread and are never waited for before they start; terrain and voxel ground jobs moved off the shared pool to low-priority threads.

## 0.175 (2026-12-07)

- Live sounds: a sound made while it plays (music composed on the fly, a synthesizer, a stream). Implement LiveSound (its rate, and fill for the next stereo frames) and start it with world.play_live; it is placed, faded and stopped like any sound, and the mixer resamples it to the device's rate.

## 0.174 (2026-12-07)

- Inns to be at home in: a wide fireplace with armchairs and a rug, round tables with stools, a kitchen behind the counter, straw, braids and bread, lanterns and herbs on the beams; places for a bard, a game, a loner and the server's routes. Towns are solid (town_solids, spawn_town_solids): houses, walls, furniture, and front steps one walks up into the inn. Towns on high ground show their near meshes, insides and ivy (pieces were placed at height 0 and picked their detail from there)

## 0.173 (2026-12-07)

- House cats in towns: they wander, sit and groom, loaf, nap, stalk and pounce, jump onto barrels, wells, benches and fence posts, visit a player who stands still and dart off when rushed (engine::cats, settlement::perches)

## 0.172 (2026-12-07)

- Caves carved into generated ground (a dungeon under a hill) show bare rock and earth: no grass or painted ground from the surface above, and no red-crag beds.
- A water window that moves on no longer floods dry ground it did not reach before: a cave floor far under the old window's land came back under a film of water, and a camera there rendered as underwater.
## 0.171 (2026-12-07)

- Feet no longer walk every prop in the world each frame: far groups of trees and props are skipped and new ground shapes are made on all cores, so the animation step costs less than half (3.3 to 1.3 ms in a cloud run of Solvane at Oakhaven). ENGINE_CPU_TRACE now splits the animation step (anim.*, ground.*).

## 0.170 (2026-12-07)

- Verify reports say the window's real size (window) and how long loading took (loading_seconds, wall_seconds_after_loading), so a run's seconds per frame read right again

## 0.169 (2026-12-07)

- Verify runs count only the frames after a loading screen is gone: on a fast GPU a run no longer ends inside the loading screen and passes on an empty world. Loading frames take their fixed step in real time, and a run whose loading screen stays up past ENGINE_VERIFY_LOADING_S (600 s) fails. The loading screen sets its skin's fonts before its first frame. verify.py: --width/--height beat ENGINE_WIDTH/ENGINE_HEIGHT and the size used is printed.

## 0.168 (2026-12-07)

- Sun shadows on the land seen through a portal: a shadow cascade round the first far view

## 0.167 (2026-12-07)

- Ink text with clickable keywords: SkinUi::ink_words writes a person's words in a book with [keywords] in a palette colour that underline on hover and report a click (InkWords), for dialogues where asking about a keyword moves the talk on. The ui_skin example's journal shows it

## 0.166 (2026-12-07)

- Townsfolk: the people of a planned town going about their day. settlement::life plans who lives where and their trade (smith, baker, innkeeper, crafters, merchants, farmers, fishers, a priest, guards at the gates, home-keepers), each person's day on the clock (work at forges, stalls and wells, a meal at noon, the inn of an evening, guards on watch round the clock) and the walk along the streets; Townsfolk draws them as crowds (full characters near) where the clock says, so a jump in time or a co-op guest sees the same town. Village example: VILLAGE_PEOPLE=1.

## 0.165 (2026-12-07)

- Grass grows on the land seen through a portal (World::ground_map_view), drawn only inside the opening

## 0.164 (2026-12-07)

- Small life: butterflies, songbird flocks that lift off when you come near, midges, fireflies after dusk and moths round lamps (engine::critters, examples/critters). Herds learn wild-animal manners: a run clip, alert and flee from a threat (Herds::alarm, alert), and take an animal out for a fight and put it back (take, put_back)

## 0.163 (2026-12-07)

- Ground seen through a portal is painted: roads, fields and texture sets show at a far view's end, not only near the camera

## 0.162 (2026-12-07)

- Farm animals gather along their paddock's trough, and paddocks are worn bare inside the gate and scuffed where the stock stands
- A herd starts together round one spot (closer the more it flocks), not scattered over its whole pen

## 0.161 (2026-12-07)

- Game-size houses (taller storeys, wider footprints, doors and windows to match) and walk-in interiors for inns, shops, temples and halls

## 0.160 (2026-12-07)

- A loading screen on its own thread (World::show_loading, LoadingScreen): it keeps moving however long a loading step holds the game; the world is drawn unseen meanwhile and the screen fades out over it (examples/loading_screen).
- UiSkin is Send and Sync now (UiSkin::detached gives a copy with its own memory).

## 0.159 (2026-12-07)

- Herds: farm animals that graze, wander and lie down in paddocks, yards and pastures, and which animals a town keeps where

## 0.158 (2026-12-07)

- Portals in a streamed world: an open portal near the camera loads the land, solid ground and detail around its far side, and views through portals draw the streamed ground (World::far_views, World::set_far_views, example portal_world)

## 0.157 (2026-12-07)

- Drifting clouds no longer jump every few minutes: the wind's offset wraps where every cloud noise repeats, not at one shape period (the wide weather pattern jumped).

## 0.156 (2026-12-07)

- Farmland round towns (farmsteads, strips of crops, paddocks, haystacks; crops on painted ground), older-looking town walls, far ground paint without speckles

## 0.155 (2026-12-07)

- Night under broken moons: a broken moon's debris is drawn as a broad band of shards and boulders instead of a thin bright line, MoonSpec::shine draws a moon's disc and debris brighter without lighting the land more, and cloud shadows no longer take moonlight a second time (only a faint moon shadow is left).

## 0.154 (2026-12-07)

- Skinned UI polish: engraved brass (rivets, scrolls, leaves) round portraits, buttons and the ability arc, armillary bands turning slowly round big portraits, a star chart under the target astrolabe's glass, capped arc ends with moon-glass beads; skin knobs shape.filigree and shape.star_chart

## 0.153 (2026-12-07)

- Eyes up close: characters blink, make small darts, look at things with their eyes first and the head after, and the upper lids follow the eyes down (World::set_eyes, blink). Eyes get a wet cornea over an iris with depth, a limbal ring, the lids' shade and a catchlight (SurfaceLook::eye); MetaHuman irises are drawn at their real size; rig_eyes gives eye meshes joints, repair_eyes rebuilds low-detail exported eyes. New examples/eyes.

## 0.152 (2026-12-07)

- Despawning a mesh with a custom material no longer crashes the next frame ("draw source is live")
- glTF files with empty accessors (no buffer view, no sparse data: all zeros, as exporters write empty morph targets) load instead of failing validation

## 0.151 (2026-12-07)

- Menu widgets on the UI skin: buttons, sliders, choices, colour swatches, a text field, medallions, cards and titled panels for main menus, character creation and pause menus (examples/ui_skin, N). World::set_escape_quits(false): Escape no longer closes the window, so a game can open its own pause menu with it

## 0.150 (2026-12-07)

- A running day costs no frame time: when the sun moves, the atmosphere's new sky (20 to 40 ms of work) is worked out on a background thread instead of stalling a frame every second.

## 0.149 (2026-12-07)

- Town walls: a walled town (a capital, or TownSite::wall) gets its wall planned and drawn: a ring outside its edge, a gate on each road, towers between. Two kinds (Culture::rampart): dressed stone (plinth, corbelled towers with merlons, arrow slits and banners, a round-arched gateway with voussoirs and oak leaves) and a frontier palisade (sharpened pine logs bound with iron on a fieldstone footing, a wall walk, braced timber towers with shingle roofs and beacon baskets, a timber gatehouse with a walkway). New Culture::frontier (Oakhaven: dark pine frames, steep shingle roofs, palisade). Village example: VILLAGE_CULTURE=frontier, VILLAGE_WALL=stone|palisade, views gate, walk and wallair

## 0.148 (2026-12-07)

- Spell effects: a roots layer, gnarled roots that burst from the ground and coil round the target (the druid's root spell)

## 0.147 (2026-12-07)

- Clouds that cover the sun: volumetric clouds cast drifting shadows on the land (a cloud shadow map from the same shapes the sky draws), the sun and its shadows go soft and faint under thin cloud, hazy air and local fog darken in a cloud's shadow so rays fan from the gaps, and the sun's disc hides behind far clouds instead of shining through the horizon haze. VolumetricClouds::shadows, ENGINE_CLOUD_SHADOWS=0, examples/cloud_shadows

## 0.146 (2026-12-07)

- Skinned UI: a label in a translucent colour fades whole (outline and shadow too), and SkinUi::label_faded fades any label, so a place name fades in and out without a dark ghost

## 0.145 (2026-12-07)

- Growth on ledges (LedgeGrowth): moss cushions that creep over the lip of a ledge, parapet or ruined deck and hang down its face, and grass tufts along its top that make a ragged fringe against the sky; rooted on the piece's own stone, so nothing stands over a missing block

## 0.144 (2026-12-07)

- Quarters of other peoples: a town site takes districts (District: a people's Culture in a wedge round the market), and the buildings there build that people's way. New cultures: Culture::dwarf (low houses of dark basalt, a new BuildingMat::Basalt that takes little lichen, low slate roofs, iron grilles, heavy lintels and door frames, massive chimneys, no flower boxes) and Culture::elf (pale cut limestone, steep green copper roofs with standing seams, RoofCover::Copper, spire finials, pointed hood mouldings over doors and windows, balconies). Village example: VILLAGE_CULTURE=valenport (the coastal town with dwarf, elf and halfling quarters), views dwarf and elf

## 0.143 (2026-12-07)

- Ivy lies on the stone: climbing leaves stay within 2 cm of the face, tilt out only a little and never reach past the face's corners (near and far), so from an angle ivy no longer reads as a green strip floating beside a wall

## 0.142 (2026-12-07)

- Fog that sits in places: LocalFog boxes and ellipsoids (ground mist, dust in a hall, smoke, fog banks) lit by the sun through its shadows, the sky and probes, and lamps; examples/local_fog

## 0.141 (2026-12-07)

- Harbour life: warehouses on the quay turn their gables to it and haul goods up through loading doors under a hoist beam (pulley, rope, a crate or bale on the hook); a sea wall runs from the quay's end out past the piers and round, with a parapet to the sea and a lighthouse on its head (red band, gallery, glass lantern, copper cap); mooring rings in the quay's face; coping blocks no longer grow moss. Village example: VILLAGE_VIEW=warehouse and light

## 0.140 (2026-12-07)

- Coastal towns (Valenport): lime-washed houses over limestone, low tile roofs, painted shutters, timber balconies, ground floors in round stone arches, lanterns on iron brackets, pots and rain streaks (Culture::coastal, more Culture fields); harbours: a town by the sea gets a stone quay along the waterline with flagstone paving, timber piers on piles out to deep water, cranes and cargo by the piers, nets and fish stalls, a way down from the market, and its tavern, harbour master, warehouses and fisherfolk on the quay (TownSite::harbour, settlement::harbour; VILLAGE_CULTURE=coastal VILLAGE_VIEW=quay) Quays are dressed: coping stones along the edge, a dark wet tide line with weed, iron bollards, barrels, crates and rope coils, and fishing boats moored alongside (VILLAGE_VIEW=pier).

## 0.139 (2026-12-07)

- Faces from glTF files: a model's named morph targets (blink, smile, pain) load as live ones, so World::set_morph_weight works on them

## 0.138 (2026-12-07)

- Depth of field and motion blur, both off by default: world.set_depth_of_field (a fixed focus or whatever is at the screen centre, the near side optional) and world.set_motion_blur (streaks along the motion vectors and the camera's movement); ENGINE_DOF and ENGINE_MOTION_BLUR force them off or on to compare

## 0.137 (2026-12-07)

- spell_fx second pass against the references: the heal updraft is narrow and bright instead of a muddy column, the shadow curse shows strong violet veins and ash, the mez crystal cage is big enough to read round the head.

## 0.136 (2026-12-07)

- Blend spaces: one animation state mixes several clips by one or two values (AnimState::blend with BlendSpace::new or new_2d), so the gait changes smoothly with speed and characters can strafe or walk backwards while facing a target; gaits keep step across the mix

## 0.135 (2026-12-07)

- Town ground for streamed painted ground: settlement::ground::TownGround lays cobbles, gravel lanes with grass down the middle, earth roads with muddy ruts, trodden earth by doors, wells and stalls, and level pads under houses, all from a town plan. The village example shows it with VILLAGE_GROUND=painted. Joint weeds are a deeper green.

## 0.134 (2026-12-07)

- Motion vectors for moving things beyond characters: a sword in a hand, a thrown crate, turning windmill sails, doors and carts (any single mesh whose place changed since the last frame) and the far agents of crowds now tell TAA where they were, so they stay sharp instead of smearing or going jagged at a lower render scale

## 0.133 (2026-12-07)

- Grass, clover and moss in the joints of painted ground: GroundLayers::with_joints(layer, amount) lets short grass and clover root between a road's flags or a yard's cobbles (each blade picks the deepest point of its cell), and moss and dark earth fill the joints in patches. Streamed grass reads the painted ground's relief for it.

## 0.132 (2026-12-07)

- Characters look at things, aim and reach: world.set_look_at turns head, neck and a share of the spine toward a point within limits, set_aim turns the chest so a bow or staff points at a target, set_hand_ik puts a hand on a point or on the other hand for a two-handed grip; all ease in and out on top of clips and layers

## 0.131 (2026-12-07)

- Orc war-camps: a ring palisade of sharpened stakes with gates, hide tents around a bonfire, a fighting pit, watch tower, pens, banners and leaning standing stones with chains (settlement::camp, VILLAGE_CULTURE=orc); new hide and iron texgen layers

## 0.130 (2026-12-07)

- Market stalls: striped cloth awnings that sag between their posts with a scalloped flap; sacks that slump, fold over at the top or lie on their side; no moss on plaster and little on wood

## 0.129 (2026-12-07)

- Painted streamed ground blends up to 16 texture sets instead of 8 (room for town ground: cobbles, gravel, trodden earth). A pixel only samples the sets painted there, so the cost stays where it was.

## 0.128 (2026-12-07)

- Lamplight bounces: lamps and fires light the walls around them and the light probes pass that on, so the far side of a pillar and the ceiling over a torch are not black; probes under a ceiling no longer show the night sky (GlobalIllumination::with_lamp_bounce, ENGINE_GI_LAMPS=0 to compare)

## 0.127 (2026-12-07)

- Building cultures: halfling villages dig their homes into turf mounds (round doors and windows, cob fronts, brick chimneys, hanging grass, wildflowers, ivy, pots) and bound their yards with hedges; turf roofs; Culture as data (human, halfling) on TownSite

## 0.126 (2026-12-07)

- Fix: lamp shadows were drawn one layer off since 0.118 (rooms lit by a shadowed lamp went dark in places)

## 0.125 (2026-12-07)

- Characters whose glTF primitives share one vertex buffer (three.js exports: body, face and hair over all the vertices) keep only each part's own vertices, so the body is no longer uploaded once per part.

## 0.124 (2026-12-07)

- Ruined masonry tops: Masonry::ruin drops a share of the top slabs and top course, so a skyline is ragged; holes and joints show grey shade, not black

## 0.123 (2026-12-07)

- Clover in the grass: trefoil leaves lying open in patches of a grazed sward on streamed ground

## 0.122 (2026-12-07)

- Outfits: AnimatedModel::attach_meshes binds a garment's skinned mesh to a character's joints by name, and World::set_animated_model changes a character's model (an outfit) while its animation goes on.

## 0.121 (2026-12-07)

- Village walls: boxes of flowers under the windows, climbing roses over some doors, and plaster and stone darkening with damp towards the ground

## 0.120 (2026-12-07)

- Village yards: thatch laid in courses, round-pole fences along the back yards, split-log stacks, hens round their house, greens in the garden beds and ivy up the walls; the village example gets a back-yard view and a free camera (VILLAGE_EYE, VILLAGE_AT)

## 0.119 (2026-12-07)

- Towns look lived in: rolled thatch edges and ridges, ridge tiles, moss on roofs, lichen on stone and rain stains on plaster, produce, sacks and crates at the market stalls; the village example adds chimney smoke, trees round the village and rutted streets

## 0.118 (2026-12-07)

- Shadows near and far: a far sun cascade so towers, bridges and aqueducts cast to 1.5 km, sharper 2048 shadow maps, and contact shadows that set small things on the ground

## 0.117 (2026-12-07)

- Far trees keep their shape: the far crown is a few hulls wrapped round clumps of the real leaf tufts instead of one smooth ball, so oaks stay lumpy, cypresses spindly and pines flat-topped from afar

## 0.116 (2026-12-07)

- Ivy on old stone: vines that climb faces and strands that hang from ledges and arches (IvyGrowth)

## 0.115 (2026-12-07)

- Animation layers: a clip on the upper body while the legs keep running (a sword swing while running), additive layers (a flinch on any stance), state-machine overlays that play on a trigger, clip events from layers

## 0.114 (2026-12-07)

- Settlements: plan a town or village from a seed and the ground (streets, plots, houses, trades, fixtures) and draw it (engine::settlement, examples/village)

## 0.113 (2026-12-06)

- Motion vectors: animated characters stay sharp under TAA and the render-scale upscale (ENGINE_MOTION_VECTORS=0 to compare)

## 0.112 (2026-12-06)

- Spell effects as data: ray-marched fire, smoke, mist and frost that scale with spell power; frost, char, dark veins, holy light and glow growing on bodies; glowing sigils and lightning; sounds. The spell_fx example plays fire bolt, frost bolt, heal, shadow curse, mez and lightning.

## 0.111 (2026-12-06)

- Cut-stone masonry: piers, ledges and arches built block by block in relief (masonry_box, masonry_arch)

## 0.110 (2026-12-06)

- Foot IK no longer stands a foot on the character's own capsule: the ground probe under each foot passes through the entity's own physics body (a walked player's idle had one leg lifted)

## 0.109 (2026-12-06)

- Slow suites never start on their own: only by hand (AGENTS.md).

## 0.108 (2026-12-06)

- Fields read as their crop from afar: GroundLayers::with_crop(layer, colour, distance) turns a painted layer (a field's soil under its barley) towards the crop's colour where the grass blades end, so far barley stays gold instead of bare soil

## 0.107 (2026-12-06)

- CI per push in about 2 minutes: Windows checks clippy only (its tests, the full tests and the verify runs are the slow suite, by hand), no debug info in CI builds, the cache keeps third_party wgpu and only main saves it.

## 0.106 (2026-12-06)

- Dry-stone walls built stone by stone (drystone_wall: courses, through-stones, coping, three details), mesh-less collider boxes (World::add_collider_box), lichen in small, paler crusts with moss in drifts on tops, and wildflower heads cut round into petals per species (poppy, cornflower, yarrow florets, buttercup, knapweed) instead of flat diamonds, a little fewer of them

## 0.105 (2026-12-06)

- Volumetric clouds (World::set_volumetric_clouds): real cumulus with depth, marched through a shell of the sky and lit by the sun through the cloud above and by the sky, in place of the flat cloud layer

## 0.104 (2026-12-06)

- A physically based atmosphere (World::set_atmosphere): the sky's colours, the sun's colour, sky light on surfaces (warmer on the sun's side) and aerial perspective all come from real air, like Unreal's Sky Atmosphere

## 0.103 (2026-12-06)

- Lush grass on streamed ground: blades gather into tufts, a new WorldGenerator::wild(x, z) grows long grass with seed heads on verges and margins, and the terrain's wildflowers stand in it as real flowers on stems (five kinds, in drifts and clusters); far blades settle into the sward instead of bristling

## 0.102 (2026-12-06)

- Painted streamed ground: up to eight photo texture sets laid on WorldStream ground where the generator's new paint(x, z) says, height-blended so a road's flags give out unevenly into the turf, steep banks textured from the side (VoxelTerrain::with_ground_layers, GroundLayers, world.ground_paint())

## 0.101 (2026-12-06)

- CI test budget: the essential tests together must run within 2 minutes; tools/test.py fails past it (slow tests stay full tests, run by hand).

## 0.100 (2026-12-06)

- Skinned game UI from data (UiSkin): the moon-glass look (brass orrery rings, cracked moon-glass, ink on vellum) for portraits, the ability arc, target, compass, buffs, log, tooltips, inventory orrery with drag and drop, journal and map; idle motion and reduced motion; examples/ui_skin

## 0.099 (2026-12-06)

- Age on stone: Mesh::set_growth(Growth { moss, lichen, stains }) grows moss on tops and ledges, lichen rosettes on faces and rain streaks down standing faces, as data on the material.

## 0.098 (2026-12-06)

- Ripe grain on streamed ground: WorldGenerator::grain(x, z) makes the grass blades there grow as tall, even, golden stalks (barley and wheat fields).

## 0.097 (2026-12-06)

- Grass blades on streamed ground: VoxelTerrain::with_grass grows the clipmap's grass on WorldStream worlds, standing on a ground map the stream samples from the generator (world.ground_map()). `examples/open_world` grows it.
- AGENTS.md rule 12: never design a 3D scene without a reference picture (concept views from the description first, then paint-overs of your own frames).

## 0.096 (2026-12-06)

- Skin, hair and cloth looks for characters: warm light under skin and red ears against the light, strand highlights and soft edges on hair cards, sheen on fabric. Read from the standard glTF material extensions or set by material name with AnimatedModel::set_look.

## 0.095 (2026-12-05)

- Light shafts: the sun or moon lights murky air, and trees, walls and towers cast their shadows through it (World::set_light_shafts).

## 0.094 (2026-12-05)

- Eye adaptation: auto exposure that opens up in dark places and stops down in glare, around the sky's own exposure (World::set_eye_adaptation).

## 0.093 (2026-12-05)

- Spruce and fir: two dark conifer species with their own bark (scaly spruce, smooth blistered fir); the bark atlas now holds 16 strips.

## 0.092 (2026-12-05)

- A broken moon: MoonSpec::cracked splits a moon with fissures and breaks its rim; MoonSpec::debris lays a ribbon of its debris along its path, horizon to horizon.

## 0.091 (2026-12-05)

- Moonlight through the clouds: a moon in a cloud gap lights the scene (silver on wet stone), one behind thick cloud does not, as the sky draws them.

## 0.090 (2026-12-05)

- Worn edges and grimy corners: World::set_weathering wears every mesh's outside edges and darkens its inside corners, measured from the depth buffer.

## 0.089 (2026-12-05)

- Light in the air: in haze, fog and rain, lamps and torches glow in the air around them, over the sky too, with their shadows cutting the glow.

## 0.088 (2026-12-05)

- Wet in the rain: surfaces darken and gloss, puddles stand in the low parts of stone with rings from the drops, roofs keep the ground dry. Lamp highlights widen by the lamp's size, so torches show in puddles.

## 0.087 (2026-12-05)

- Stone up close: texgen surfaces get relief depth (mortar and flagstone gaps sink in, parallax occlusion), a fine grain where the texture runs out of pixels, and large tone patches that hide tiling on big floors. New example materials_up_close. TextureLayer::load reads your own texture sets (albedo, normal with height, orm) from a folder.

## 0.086 (2026-12-05)

- verify.py checks games in their own repositories (--manifest-path) and finds builds where cargo puts them (CARGO_TARGET_DIR too).

## 0.085 (2026-12-05)

- Rain from the weather: a stormy sky now makes rain fall around the camera. Particles (smoke, dust, rain) are lit by lamps and torches too, so smoke glows over a fire and rain glints past a torch.

## 0.084 (2026-12-05)

- Clouds by moonlight: at night each moon lights the cloud layer by its brightness and phase, with silver edges near its disc. Before, clouds were lit only by the sun and all but vanished after dusk.

## 0.083 (2026-11-17)

- Characters leave the ground when the pull turns away from it (a magnet overhead lifts them), instead of staying stuck standing

## 0.082 (2026-11-16)

- Animated models measure how fast a clip carries the body (ground_speed), so playback can match the real speed

## 0.081 (2026-11-16)

- Water lying on rock has no second skin against the rock: only its open surface is drawn, so it no longer shows pale patches through itself where it lies on a floor or hangs under rock.

## 0.080 (2026-11-16)

- Tests are split: the essential ones (10 ms budget each) run on every build with python tools/test.py; the slow ones, the doc examples and the example verify runs run on demand (python tools/test.py --full, or start CI by hand)

## 0.079 (2026-11-16)

- Characters can change their steepest walkable slope while running (set_character_max_slope)

## 0.078 (2026-11-16)

- Key::Plus and Key::Minus: the + and - keys on US and German layouts and the keypad

## 0.077 (2026-11-15)

- A character resting on the ridge between two faces of a mesh collider counts as standing (it could not walk before)

## 0.076 (2026-11-15)

- 3D water: a FLIP fluid box that pours, fills basins, floats bodies and follows the gravity field (World::add_fluid, examples/fluids)

## 0.075 (2026-11-15)

- EntityId::raw and EntityId::from_raw are public, so game rules that key on plain numbers can name entities

## 0.074 (2026-11-15)

- Gravity from a field: World::set_gravity_field lets the game give every body, ragdoll part and character its own acceleration each step, including zero, so down can differ from place to place
- Characters that stand against the field: `CharacterUp::field()` walks on walls and ceilings, turns at a capped rate, drifts where the pull is weak; `push_character` adds to a character's own motion
- Cameras with any up direction: `Camera::with_up`, `look_at_up`, `look_first_person_up`, `look_follow_entity_up`

## 0.073 (2026-11-14)

- Wildflower fields with wandering, soft edges that thin out far off

## 0.072 (2026-11-14)

- Four more tree species: umbrella-crowned acacia, gnarled juniper, weeping willow and bottle-trunked baobab
- Trees and shrubs in blossom of any colour (tree_model_in_bloom)
- Wildflower fields on streamed ground, near and far (with_flowers, flower_field), and rock banded red, ochre and cream (with_painted_rock)
- `WorldGenerator::carved_below`: the world says how deep it is carved under a column, and the rock is generated down to that. A cave far under a hill or a cliff keeps its walls (before, only `voxel_below` under the lowest ground was made).

## 0.071 (2026-11-14)

- Lakes and rivers above the sea in streamed worlds: rivers flow through the water around the camera and fall from pool to pool, springs feed them, and far away they are drawn as sheets of water on the ground.

## 0.070 (2026-11-14)

- Water that follows the camera is drawn in the right place: a river no longer shows as patches over a dry bed after the window moved. Worlds with costly ground heights build faster.

## 0.069 (2026-11-14)

- Streamed worlds can have dry ground and snow: a generator's ground_cover says how green each place is and where the snow line lies

## 0.068 (2026-11-14)

- World::set_fullscreen / fullscreen: a game can toggle borderless fullscreen (e.g. on Alt+Enter)

## 0.067 (2026-11-12)

- Switching city size no longer crashes: instance batches of despawned things are dropped (new batch_churn example checks it)

## 0.066 (2026-11-12)

- Saved static shadows survive a streamed mesh: a mesh getting new buffers no longer redraws all three cascades' static layers

## 0.065 (2026-11-12)

- A job beside the frame (engine::parallel::beside_frame) and background_thread for a game's own workers; bounced light no longer rebuilds its voxels on every spawn

## 0.064 (2026-11-12)

- Fewer slow frames: new ground is worked out on background threads, and a reflection probe that moved is redrawn a face a frame instead of all at once

## 0.063 (2026-11-12)

- Meshes beside or behind the camera are no longer drawn (the GPU view test kept every box with a corner behind the eye), and crowd people cast shadows only into the cascades they can reach

## 0.062 (2026-11-12)

- Characters off screen or outside a shadow cascade are no longer drawn there, and the sky is shaded only where it shows

## 0.061 (2026-11-12)

- Character models with a missing normal no longer make broken pixels: the shaders take a zero normal safely and the normals are repaired when a model is uploaded

## 0.060 (2026-11-12)

- Very bright lamp glints no longer turn the picture dark: lamp highlights are capped like the sun's, stored brightness stays inside the image's range, and reflection probes drop broken values

## 0.059 (2026-11-11)

- Portals: glass and see-through materials in front of a doorway show over its view, and a portal's view draws only what fits through the opening (a big city drew everything again, unculled)

## 0.058 (2026-11-11)

- Portals: no ghost of the view flickering over a doorway while the camera moves (the opening's depth is put back after its view)

## 0.057 (2026-11-11)

- See-through particles (smoke, clouds of puffs) are drawn far to near every frame, so overlapping puffs no longer flicker

## 0.056 (2026-11-11)

- LOD sets from meshes prepared on worker threads (spawn_lod_prepared), for streamed far tiles

## 0.055 (2026-11-11)

- Lamp and sun highlights can no longer turn into broken pixels when a light lines up with the camera

## 0.054 (2026-11-11)

- A few broken pixels can no longer spread over the whole picture: shading, reflections, bounce light, anti-aliasing and glow drop invalid values; static shadow casters are no longer missed by the shadow cache

## 0.053 (2026-11-11)

- Less CPU time per frame in scenes with many materials: binding the material table no longer rechecks thousands of textures each time (a fix in Engine's copy of the graphics library)

## 0.052 (2026-11-11)

- Instanced things cut down to what is in view are drawn in a few combined draw calls instead of one per kind of thing, which saves CPU time in busy scenes

## 0.051 (2026-11-11)

- Instanced things (trees, rocks, props) are culled on the GPU in a few passes per view instead of one per kind of thing, which saves CPU time in busy scenes, and they no longer keep spare buffers each

## 0.050 (2026-11-11)

- Faster towns that stream: only what moved, came or went is updated each frame, instead of every entity and GPU scene row

## 0.049 (2026-11-10)

- Sun shadows keep their maps while the camera moves a little, so buildings are not drawn into them again every frame

## 0.048 (2026-11-10)

- Long sessions stay fast: textures made for meshes are freed with the last mesh that uses them (a streamed world used to pile them up until the frame rate fell), and world.resource_census() counts what the world and GPU hold, to catch anything else that grows

## 0.047 (2026-11-10)

- Instanced things no longer vanish up close on the software GPU used by verify runs and CI (it mishandled GPU draw counts, so they are off there)

## 0.046 (2026-11-10)

- Smoother loading: texture mip levels are made on the GPU (no CPU stall when a model or material first appears), custom material shaders compile on a worker thread, and the hitch log shows time lost between frames

## 0.045 (2026-11-10)

- Fixes from a fresh-agent test: look_follow_entity keeps the follow camera out of walls and the player, cast_ray/cast_sphere_ignoring, an API-at-a-glance page and a door recipe in AGENTS.md, and tools/new_example.py to start an example listed everywhere

## 0.044 (2026-11-10)

- Tab and the arrow keys belong to the game unless a UI text field has focus; a pointer resting on a panel no longer swallows the game's keys

## 0.043 (2026-11-10)

- Agent guide: the game skeleton walks a character, picks up coins with a trigger and shows a HUD; compiled recipes for HUD, world text, zones, doors, crates and sounds

## 0.042 (2026-11-10)

- Custom materials: a game writes a small WGSL function for a surface (lava, holograms, force fields), with time and params it sets each frame; it is lit and shadowed like any mesh, and mistakes name the line

## 0.041 (2026-11-10)

- Glass and other see-through things are drawn far to near, so they look right from every side; new glass example

## 0.040 (2026-11-10)

- Animation state machines: states, rules on speed, flags and triggers, and clip events like footsteps; new anim_states example

## 0.039 (2026-11-10)

- Game UI in one call each: corner text, bars, a pause menu and a crosshair; names hanging over things and floating text like "+1"

## 0.038 (2026-11-10)

- Character controller (walk, jump, steps, slopes, pushes crates) and joints (hinge, ball, slider, rope, weld), with a new gameplay example.

## 0.037 (2026-11-10)

- Gameplay physics: trigger zones that report what goes in and out, collision layers, and overlap and sphere-cast queries.

## 0.036 (2026-11-10)

- Engine source split into topic files: World methods in world_<topic>.rs, renderer methods in render/renderer_<topic>.rs, so agents and people find code faster. No behaviour change.

## 0.035 (2026-11-10)

- Helpful errors instead of panics at startup: no GPU, no window, no surface format, missing HDR support and running out of GPU memory now end the run with an error that says what to try (driver update, Mesa lavapipe without a GPU, lower quality). GPUs without Depth32FloatStencil8, timestamp queries or the optional draw features fall back instead of stopping. Errors print as readable messages.

## 0.034 (2026-11-10)

- Settings: everything a game sets at startup in one typed struct, Engine::run_with_settings("my game", Settings::default().window(1280, 720).vsync(false).quality(Quality::Medium), update). Bad values are named before the window opens; ENGINE_* variables stay as debug overrides, and world.env_overrides() and verify reports list them. AGENTS.md gains a rule on building meshes around the origin (its skeleton had that bug; a verify run caught it).

## 0.033 (2026-11-10)

- Game data on entities (typed components): world.insert(orc, Health(100)), get, get_mut, remove, has, query, query_mut, query2, query2_mut and ids_with. Components go away with their entity, queries list entities oldest first, verify reports count them, and save_component makes saves keep a type.

## 0.032 (2026-11-10)

- AGENTS.md: a short guide for coding agents (the model in one minute, a game skeleton, rules that avoid common mistakes, verify runs, where to find things, how to change the engine). CLAUDE.md points to it. Its code is compiled by the tests, so it stays right.

## 0.031 (2026-11-10)

- Verify runs for agents and CI: `python tools/verify.py <example>` plays a program for a fixed number of frames and writes a screenshot and report.json; games state what must hold with `world.check` and `world.report`. Fixes boulders and balls sinking through voxel and height terrain when they rest exactly on a seam between collision tiles.

## 0.030 (2026-11-10)

- CI on every pull request: formatting, clippy and the tests on Windows and Linux. Clippy is clean again (22 small lint fixes, no behaviour change).

## 0.029 (2026-11-10)

- Texture arrays bind only the material slots in use: wgpu checked all 16,384 fallback textures every time a pass bound the table. Finer CPU spans inside world.prepass_ao (prepass.first, hiz_cull, unseen, instances, ssao).

## 0.028 (2026-11-10)

- GPU shadows: shadow-casting meshes stay on the GPU; one compute pass culls them for every shadow view and writes draw-count multi-draws. ENGINE_GPU_SHADOWS=0 turns it off. Meshes whose texture has no see-through texels now cast shadows without the alpha test (one draw group instead of one per texture).

## 0.027 (2026-11-09)

- GPU draw counts: the GPU packs each multi-draw group's visible meshes and counts them (multi_draw_indexed_indirect_count), so hidden meshes cost no draw. ENGINE_DRAW_COUNT=0 turns it off.

## 0.026 (2026-11-09)

- GPU scene: opaque meshes stay on the GPU as rows; the GPU culls them (view and depth pyramid) and writes their draws, the CPU writes only changed rows. ENGINE_GPU_SCENE=0 turns it off.

## 0.025 (2026-11-09)

- Texture arrays: every mesh texture set sits in one material table, so meshes with different textures share one multi-draw call. occlusion_city with 16 facade textures (OCCLUSION_CITY_TEXTURES=16) draws its towers in 5 calls instead of 1,696, with the same picture. ENGINE_TEXTURE_ARRAYS=0 turns it off.

## 0.024 (2026-11-09)

- Fixed a memory leak that slowed scenes down the longer they ran: wgpu 25 never freed render bundles, so every re-recorded batch of draws stayed in memory (occlusion_city on an RTX 5070 fell from 244 to 74 FPS in 25 s with multi-draw and occlusion off). The engine now uses a patched copy of wgpu (third_party/).

## 0.023 (2026-11-09)

- Shadow maps draw many casters per call too: sun cascades, their static cache layers and lamp shadows send their mesh casters as one multi-draw per pipeline, texture and buffer page (kept while the casters stay the same). occlusion_city: the CPU's shadow setup went from 1.7 to 0.3 ms and the whole world from 9.9 to 7.1 ms per frame (lavapipe), picture identical. ENGINE_MULTI_DRAW=0 turns it off with the rest.

## 0.022 (2026-11-09)

- Many meshes per draw call: where the GPU supports multi-draw (every Vulkan and DX12 card), the world pass and the depth prepass send their opaque meshes as one call per texture and buffer page, with the per-mesh arguments in a GPU buffer; meshes the occlusion test decides take theirs straight from its output. occlusion_city: 1,697 towers in 5 calls instead of 1,697, about 2 ms less CPU per frame (lavapipe), picture identical. ENGINE_MULTI_DRAW=0 turns it off. ENGINE_FIXED_DT=0.016 steps every frame by the same time, so two runs can be compared picture for picture.

## 0.021 (2026-11-09)

- Instance transforms share GPU buffers too: every mesh's placements live in a few shared pages instead of a buffer per mesh (the next step towards drawing many meshes per draw call). Pictures identical (occlusion_city pixel for pixel, GPU byte check clean). Fixed: the terrain bundle is recorded anew when a terrain mesh's buffers change.

## 0.020 (2026-11-09)

- Meshes share GPU buffers: every mesh's vertices and indices now live in a few large pages (about 4 to 66 MB each) instead of two buffers per mesh, and each draw names its place in the page. Pictures are identical (occlusion_city and buildings checked pixel for pixel, a GPU byte check of every mesh is clean). It is the groundwork for drawing many meshes per draw call (next). ENGINE_FRAME_STATS counts the pages' size in the mesh memory.

## 0.019 (2026-11-09)

- Shadows of things that don't move are cached: each sun cascade keeps a map of its static casters (unchanged for half a second, not swaying in the wind, voxel ground), copies it in and draws only moving things on top (shadow pass 8.1 to 1.9 ms in occlusion_city on lavapipe, pictures identical). World::set_shadow_cache(false) or ENGINE_SHADOW_CACHE=0 turns it off.
- Fixed: lamp shadows were skipped on frames where no sun cascade was drawn (since 0.016).

## 0.018 (2026-11-09)

- Occlusion culling turns itself on where it pays: OcclusionMode::Auto (the new default) tries it whenever 32 or more meshes are in view, keeps it while it hides at least 15% of them and switches it off elsewhere, retrying less often each time. set_occlusion_culling(true/false) still forces it; set_occlusion_mode picks any mode; ENGINE_OCCLUSION=auto too. Without AO, hills and voxel ground now go into the depth pyramid, so they hide things as well.

## 0.017 (2026-11-09)

- Adjustable render resolution: world.set_render_scale(0.5 to 1.0) draws the scene smaller than the window and the TAA pass upscales it to full size (like FSR 2 or Unreal's TSR). Off by default (1.0). ENGINE_RENDER_SCALE overrides it. At 0.5 the scene pass costs about a third and AO about 40% as much (lavapipe, occlusion_city).

## 0.016 (2026-11-09)

- Far sun shadows are drawn on alternate frames: the near cascade every frame, the middle and far ones taking turns, so each frame draws two shadow maps instead of three (shadow pass about 40% cheaper, pictures unchanged). World::set_shadow_cascade_refresh sets the intervals; [1, 1, 1] or ENGINE_SHADOW_REFRESH=1 draws all three every frame.

## 0.015 (2026-11-09)

- Occlusion culling without ambient occlusion draws only the meshes it needs before the test, not a full depth prepass (example: OCCLUSION_CITY_AO=0)

## 0.014 (2026-11-09)

- Crowd poses: a crowd's profile can name extra clips (.poses(["drive", "ride"])) and world.set_crowd_agent_pose(crowd, agent, Some("drive")) holds an agent in one while it moves with its place, far (baked with idle and walk, nothing extra per agent) and near (its full character plays the pose, with foot IK off). For people sitting in cars or on benches without a second crowd, and a second copy of the model, per look.

## 0.013 (2026-11-09)

- Engine's frame work runs on all cores: animation (clip sampling, foot IK and its ground search), recording the shadow maps (one command buffer per light view) and recording the world's opaque meshes (render bundles in chunks of 128, recorded side by side) run on a frame-only thread pool that background jobs never use, so frame work never waits behind them. Each step finishes completely before the next starts, and command buffers are submitted in a fixed order, so the picture is the same as before.
- Bundles that would come out the same are kept from frame to frame: a shadow view re-records only the group of 128 casters that changed, and the world pass only the chunks whose meshes, buffers or textures changed.
- The scene goes to the GPU before Engine waits for the window's next image, so the GPU starts on it while the display is still busy.
- Foot IK no longer copies every placement of the town each frame, and turns far placements away with one box test (its ground search went from about 3 ms to 1.4 ms for nine characters in HeroWorld's town).
- ENGINE_CPU_TRACE shows the new steps: sync.poses, shadows.select, shadows.bundles, world.record_opaque.

## 0.012 (2026-11-09)

- Characters share their textures. On the GPU, maps with the same texels (a garment, eyes, teeth or hair worn by many characters) are one texture, and a crowd's far model is drawn with its near model's maps instead of holding its own copy, on the CPU and the GPU.
- AlbedoMap's texels are now MapBytes: cloning a map shares its bytes, and writing to a shared copy copies it first. It reads like a `[u8]`; make one from a `Vec<u8>` with `.into()`, and get the `Vec` back with `into_vec()`. `is_shared` and `content_hash` help a game share maps it makes from shared ones. This is an API change for code that builds maps.
- ENGINE_FRAME_STATS' gpu memory line shows characters' buffers and maps.
- Measured on HeroWorld's 41 start-up characters: their maps took 492 MB, of which 239 MB were distinct. The crowds' far models held another ~330 MB of copies.

## 0.011 (2026-11-09)

- Occlusion culling: world.set_occlusion_culling(true) stops drawing meshes and instanced props hidden behind others, such as every block behind a street wall. The GPU tests each mesh's box against this frame's own depth, so nothing pops in; in the new occlusion_city example 93% of 2 000 towers are skipped at street level and the GPU frame drops by about 30%. world.occlusion_stats() tells how many were tested and hidden; ENGINE_OCCLUSION=0/1 overrides the setting, ENGINE_OCCLUSION_CHECK=1 checks the GPU's answers against a CPU copy. Shadow maps still draw every caster.

## 0.010 (2026-11-09)

- Less RAM for big worlds: World::set_cpu_meshes(CpuMeshes::Release) drops each mesh's CPU copy once the renderer has uploaded it (a town's blocks were held twice, in RAM and on the graphics card). Feet still stand on released meshes (their upward faces are kept), openings still work; World::keep_cpu_mesh keeps the ones you will shatter or give a body. The default stays CpuMeshes::Keep, so nothing changes until a game asks. World::cpu_mesh_bytes, ground_mesh_bytes and cpu_mesh_counts show what is held.
- What feet stand on takes far less memory: a mesh's ground grid now has about one cell per two upward faces instead of up to 256 x 256 cells (a town's worth went from 870 MB to 110 MB).

## 0.009 (2026-11-09)

- Feet stand on what is drawn: foot IK now sets each sole on the highest surface under it, any mesh's upward faces included (not only the terrain and physics bodies), so characters no longer sink into roads, floors or stairs that have no collider. It also corrects a character whose origin is a few centimetres off the ground (a game server's simpler floor) or whose clip has the soles under its own floor; the hips follow the lower foot up or down, and feet keep their tilt while knees bend, so toes and heels stay out of the ground.
- World::ground_below(p, depth) gives the highest drawn surface under a point; World::set_walkable(id, false) leaves grass blades, glass or effects out; World::sole_points(id) gives both soles for checks. Crowd characters close to the camera get foot IK.

## 0.008 (2026-11-09)

- The window stays hidden while the renderer compiles its pipelines at start and appears once it can answer, so it no longer shows up frozen (not responding, cannot be dragged) for the first seconds.

## 0.007 (2026-11-09)

- Spawning big textured meshes no longer stalls a frame: Mesh::prepare does the slow part of a spawn (triangulating, normals, the texture's sharing key) on any thread, and World::spawn_prepared / place_prepared take the result in at once. A town block of 40 facade-textured meshes went from about 60 ms on the main thread to almost nothing.
- Hitch logs say where Engine's own time went: a hitch block now lists the engine steps over a millisecond (stream, LODs, crowds, physics, mesh sync, shadows, world, water, post, present...), slowest first, so a game's hitch log shows whether its stutter was its own update, an upload or drawing.

## 0.006 (2026-11-09)

- Fixed: egui textures are freed only after the frame that drew them is submitted, and ENGINE_FRAME_STATS shows video memory.
- Drawing checks for hunting render bugs: World::set_debug_shading paints or switches off parts of the shader (DEBUG_SHADING_FLAGS: colour by depth, red where depth does not match position, hide far things, prepass and depth-write switches, no decals/GI/reflections/lamps, and more).
- Renderer self-checks: ENGINE_AUDIT_LOG compares the world with its GPU copy once a second and logs the adapter, driver and every resize; World::request_gpu_check reads every mesh back from the GPU and compares it byte by byte; request_gpu_reupload and request_renderer_rebuild make GPU copies and window-sized buffers anew.
- Old drivers: World::gpu_info names the graphics card and driver, and GpuInfo::driver_warning flags NVIDIA drivers below 550 (528.76 drew far things over near ones at random on an RTX 4060 laptop; 621.14 is fine). Test switches: ENGINE_DEPTH_FORMAT=d32, WGPU_BACKEND=dx12 with ENGINE_DXC_DIR or WGPU_DX12_COMPILER=dxc.

## 0.005 (2026-11-09)

- Lights that switch with the hour: emissive surfaces sit on one of 15 glow channels (SurfaceMaterial::on_glow_channel) and World::set_glow_channel dims, brightens or recolours a whole channel at once, for windows that light up at dusk without rebuilding a mesh.
- Breakable buildings keep their textures: BuildingPlan::add_texture and add_parts give elements textured meshes (one draw call per texture, GPU textures shared between buildings), and add_all plans big towers in linear time.
- Machines of moving parts with LODs: World::attach_lod hangs a LOD set on a pivot so it follows the part, picks its level by distance and shares meshes and maps with every copy (spawn_lod_like). Mesh::simplified makes the lighter levels.
- Fog volumes can lay their grade on top of a changing base grade (FogVolume::grade_on_top). A collapse that starts above the ground floor keeps its rubble on the roof, with a skirt poured down the sides. The sun's mirror highlight on chrome is capped, so shiny parts seen from above no longer flare white with black specks.

## 0.004 (2026-11-08)

- Animated morph targets on skinned characters: faces can smile, blink and talk. Give AnimatedModel morph_targets and each SkinMesh its morphs, then set weights every frame with World::set_morph_weight or set_morph_weights (up to 64 per model, blended on the GPU before skinning, shadows included).

## 0.003 (2026-11-07)

- Sound: sounds placed in the world come from their direction, fade and dull with distance, are muffled behind walls and shift pitch when they move (World::play_sound, PlaySound::at / following / ui / ambient).
- Reverb follows the space the camera is in: open air, rooms and halls (from Rooms), caves, and muffled under water. Music plays in layers that fade in with World::set_music_intensity.
- No audio files needed: recorded explosions, crumbling, digging, knocks, splashes and loops for fire, stream, river, surf and wind are built in (Sound::stock), more are made in code (Sound::explosion, fire_loop, ...), and MusicTrack::procedural writes music. Explosions, digging, shattering, fires, splashes, impacts and flowing water make their own sounds (World::set_auto_sounds). New example: audio.
- The example launcher (run_examples) is a searchable, scrolling list now: pick an example to read what it does and start it or one of its variants.

## 0.002 (2026-11-07)

- Shaders never compile mid-game: every pipeline is built before the first frame, on all CPU cores at once (startup pipeline building about 2.7x faster on 4 cores). The clipmap ground and the GPU water simulation build on worker threads at launch instead of on the frame they first appear.
- On Vulkan the compiled pipelines are saved to disk, so later launches skip the driver compile. ENGINE_LOG_PIPELINES=1 shows the timings; ENGINE_PIPELINE_CACHE=0 turns the cache off.

## 0.001 (2026-11-07)

- The engine has a version number now. It starts here at 0.001 and goes up
  by 0.001 with every merge into main.
- Every window title shows the version, and a "What's new" button in the
  bottom right corner opens this list (`world.set_whats_new_button(false)`
  hides it).
- Everything merged before this point (pull requests #1 to #64) counts as
  0.001: renderer stages 1 to 3, glTF and Actors characters, LOD, TAA, AgX
  and bloom, grass and vegetation, water, Rapier physics, lamps, crowds,
  decals, fog volumes, moons, interiors, reflections, buildings, navigation,
  the z-fighting finder, world streaming, GPU particles and destruction
  effects (pull request #64 included).
