# Custom materials

## Canonical Spine

| Task | Use | Guard |
| --- | --- | --- |
| Register a shader program | World::add_material | Exact source, valid code and finite values |
| Animate a material | World::set_material_param | Independent revisions |
| Assign a surface | World::set_entity_material via World::set_custom_material | Reject unknown IDs |
| Prepare GPU bindings | render::custom::Materials::sync | Four variants per source and separate bindings |
| Check readiness | World::material_ready | Per-ID readiness after worker completion |

The world assigns sequential IDs to at most 64 materials. Registration
resolves the first successful identical source once. The renderer owns the
device, layouts, HDR format and pipeline states. One world token scopes its
pending jobs and finished bindings. A new world invalidates both, even if it
reuses IDs. Each material has its own uniform buffer and bind group.

If a future setting changes pipeline state or layouts per material, include
it in program identity before sharing. If IDs become removable, replace the
append-only owner rule and the count check together.
