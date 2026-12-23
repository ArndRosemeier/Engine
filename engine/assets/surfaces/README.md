# Surface sets

What towns, dungeons and their furniture are built of: plaster, dressed stone, rubble, oak, thatch,
tiles, brick, iron, canvas, wicker. Each folder is one tiling set of 512 px maps that `texgen` layers read
(`picture!` in `engine/src/texgen/mod.rs`): `albedo.jpg` (sRGB colour), `normal.jpg` (+y up) and
`detail.jpg` (occlusion, roughness, relief height).

All sets were made for this project with image models: fal.ai Patina (`fal-ai/patina/material`, or
Patina maps read from a photo-like picture by Meta Muse), then `tools/surface_set.py`, which evens out
the light, moves the mean colour to the one the building tints expect and packs the maps. The prompt,
seed and model of each are in `made.json`.

To replace one: make new tiling maps, run `python tools/surface_set.py <maps dir> <name> --mean r,g,b
--rough mean,spread` with the mean of the old set, and compare pictures before and after.

`leaf/sheet.webp` is no tiling set but one sheet with alpha: a rose shoot, rose blossoms, geranium leaves
and geranium flowers for climbing roses, window boxes and pots; runner beans, a cabbage leaf and a leek for
kitchen gardens; a bunch of herbs for kitchens. Its eight pictures were cut out and packed by
`tools/leaf_sheet.py`. The blossoms are pale: the houses' tints colour them.
