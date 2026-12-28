# Leaves and bark

What every tree, bush, fern, hedge and ivy wears (`engine/src/vegetation/atlas.rs` puts the sheets into one
atlas). Colour is sRGB, relief a normal map (+y up).

- `twigs.webp`, `twigs_relief.webp`: 512 px cells, four to a row, each a leafy twig with its stem at the
  bottom centre (willow and moss strands stand on their heads: a card's foot is where it holds on). Oak,
  birch and maple have two. The last row holds whole masses of foliage in grey, for the crowns of
  distant trees, which bring their own colour.
- `barks.webp`, `barks_relief.webp`: strips of 256 x 1024 px, each 0.55 m round a trunk and 2.2 m up it.

The pictures were made for this project with Meta Muse, the twigs on a flat blue ground, their relief read from
them with fal.ai Patina. The barks are photographs from Muse too, made to tile by `tools/bark_tile.py`, but for
birch, plane, palm, fir and the charred one: those come from Patina's material model, which is good at smooth
bark and turns furrowed bark into a heap of sticks. The prompts are in `made.json`.
The last strip holds four photographs of sawn trunks, one above the other: the cut ends of stumps and logs.

The atlas has three more rows between the two, the skins and sprigs of the wild plants (`engine/assets/plants`).

To replace one: put its picture and maps beside the others and run `python tools/twig_sheet.py <folder>` or
`python tools/bark_sheet.py <folder>`. Both keep each cell's mean colour, which the species' tints,
autumn colours and distant crowns were chosen for. Few, big leaves with gaps between them read far
better on a tree than a botanically right twig with a hundred: from ten metres on, that is a flat plate.
