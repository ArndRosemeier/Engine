# Pictures the starter was built against

AGENTS.md rule 12: no scene without a reference. These are the ones of
`examples/starter`, kept as an example of the way there. All were drawn by
`meta/muse-image-2` on 2026-12-25.

**Concepts**, drawn from a description before any code (`concept-*.jpg`): a
track through an upland meadow, a rocky slope over a lake, a path in a wood.
What they taught:

- One line leads the eye (the track), a dark mass stands on one side of it and
  the land opens on the other.
- Something broken stands in the meadow: rock, stones, logs. Nothing is even.
- Three depths: grass and stones at the feet, a wood behind, hills in blue air.

**Targets** (`target-*.jpg`): the scene's own third set of frames, painted over
with "Repaint this same game frame: same camera, same composition, keep every
large shape ... how this frame should look in a very good modern game". They
asked for denser grass, rock in layers, brown litter and a brighter day. Compare
them with

    python tools/verify.py starter --frames 120 --shots 29,59,89   # STARTER_VIEW=all
