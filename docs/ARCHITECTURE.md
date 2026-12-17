# Engine architecture

## Canonical Spine

| Task | Use | Guard |
| --- | --- | --- |
| Register a shader program | World::add_material | Exact source, valid code and finite values |
| Animate a material | World::set_material_param | Independent revisions |
| Assign a surface | World::set_entity_material via World::set_custom_material | Reject unknown IDs |
| Prepare GPU bindings | render::custom::Materials::sync | Four variants per source and separate bindings |
| Check readiness | World::material_ready | Per-ID readiness after worker completion |
| Find floors and ceilings in generated land | `WorldGenerator::height_with` and `TerrainColumn::surfaces` | `old_generators_and_callers_keep_their_height`, `bridge_floor_and_roof_share_one_column_with_water` |
| Build stone rooms and stairs | Architecture constructors | arch_sight_and_motion_share_the_cut and private solids doctest |

## Terrain columns

One generator owns the base height and the density of rock. Old generators
supply only `height(x, z)`. The default density is the base minus y. An
overhang or cave composes a new density with that value. Keep the base
independent of the volume so a query never calls itself. The default
`HeightQuery::Base` delegates to this existing input. A finite base can
lie inside solid rock or above an opening.

| Need | Use |
| --- | --- |
| Uncut ground for old callers and distant tiles | `height(x, z)` |
| Highest upward crossing of solid into air between two elevations | `height_with(x, z, Topmost { min, max })` |
| Floor or ceiling on one side of an elevation | `FloorBelow { y, reach }` or `CeilingAbove { y, reach }` |
| Nearest upward-facing boundary for placement | `ClosestFloor { y, reach }` |
| All boundaries bottom to top | `TerrainColumn::new(gen, x, z).surfaces(min, max, step)` |
| Support on the live scene including placed meshes and voxel edits | `World::ground_below` |

Queries describe the generated field before cliff displacement and edits.
A floor query searches for a boundary. Check the starting density if
the search must begin in air, then check slope and clearance separately.
Water and surface queries share the sign change and linear interpolation
in `stream::column`. Only water closes an open span at its simulation
bottom. Exact endpoints count. Default spacing is half a metre. Features
narrower than a step may disappear between samples. A column caches the
base once. Use a short reach for individual probes and run surveys on workers.

`carved_below` and `solid_above` give conservative absolute elevations
over each requested rectangle. They expand near voxel generation up to
2 km either side of the base. Returning None keeps the ordinary margin.
A formation needs a bound even if its highest point stands between base
height samples. Far tiles still use the base height. Keeping a distant
opening visible will require a representation that preserves the opening
through the transition to distant tiles. A topmost query alone fills it in.

## Structural masonry

Build the rendered piece, colliders and opening together with Architecture.
The private builder cuts the same profile for the ring, vault and blockers.
Solids are read-only and the optional culling quad encloses the arch.

## Custom materials

The world assigns sequential IDs to at most 64 materials. Registration
resolves the first successful identical source once. The renderer owns the
device, layouts, HDR format and pipeline states. One world token scopes its
pending jobs and finished bindings. A new world invalidates both, even if it
reuses IDs. Each material has its own uniform buffer and bind group.

If a future setting changes pipeline state or layouts per material, include
it in program identity before sharing. If IDs become removable, replace the
append-only owner rule and the count check together.
