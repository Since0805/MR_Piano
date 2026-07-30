# Tonality wheel rebuild

Regenerates the Partimento tonality wheel and re-composites it into the scroll UI
concept art.

## Inputs

Place these three source images next to the scripts:

| file | what it is |
| --- | --- |
| `img1.png` | 2048×2048 circle-of-fifths wheel, glossy cream paper, black/gold centre badge |
| `img2.png` | 440×440 close-up of the bronze lyre medallion on aged parchment |
| `img3.png` | 1672×941 full scroll UI concept (`PARTIMENTO — COTUMACCI NO.1`) |

## Run

```sh
pip install pillow numpy scipy
python wheel.py     # -> wheel_new.png, wheel_parchment_2048.png
python compose.py   # -> ui_final.png
python palette.py   # -> ui_final_v2.png   (needs schema_src.jpeg, mark_src.jpeg)
python page.py      # -> rot_aged.png, schema_ui_aged.png
```

`palette.py` additionally needs:

| file | what it is |
| --- | --- |
| `schema_src.jpeg` | the 3 × 6 "Schema & Cadence Palette" design |
| `mark_src.jpeg` | the coloured solmisation / roman-numeral / scale-degree buttons |

`page.py` needs:

| file | what it is |
| --- | --- |
| `rot.png` | the Rule of the Octave screen (white score sheet) |
| `schema_ui.png` | the Schema Recognition screen (white score sheet) |

## What each step does

`wheel.py`

1. Clears the old centre badge (r < 305 px) and rebuilds that area from the
   ink-free paper field, then redraws the twelve radial sector lines so they
   converge under the new medallion.
2. Splits the sheet into paper field × local reflectance, replaces the smooth
   glossy paper with a procedural aged-parchment field (fine mottling, fibre
   streaks, faint foxing, grain) and re-inks with a sepia bias so the lettering
   reads as faded iron-gall ink. The sheet is deliberately kept flat — no
   vignette or edge staining — to match the scroll UI's own parchment.
3. Tarnishes the outer gold band to antique gold with wear.
4. Cuts the medallion out of `img2.png` (fitted circle: centre 218.1/221.0,
   r 130.1), rescales it to the wheel's badge radius and seats it with a
   contact shadow. Output is 1400×1400.

`compose.py`

1. Wipes the old wheel's outer ring inside the panel, keeping the panel frame
   and the "Tonality Wheel" / "Schema Palette" captions untouched.
2. Tone-matches the new wheel to the scene and pastes it at centre
   (263, 372), r 221.5, with a contact shadow.
3. Completes the three bass staves: every treble bar line is copied as a
   multiplicative ink ratio (background-normalised, so the parchment texture and
   the engraving halo survive), rescaled to the bass staff height, and the
   common-time sign is copied from the treble staff of system 1.

`palette.py`

1. Rebuilds the left panel's palette as a 3 × 6 "Schema & Cadence Palette".
   Button plates are not pasted from the design mock-up — at the panel's size
   its text would be ~6 px tall — they are regenerated from the UI's own button
   profiles (a separable vertical/horizontal bevel model sampled from the
   original Slur button, times the panel's damask), so fill, border, bevel,
   drop shadow and texture match the scroll exactly. Labels are set in a
   condensed bold serif at the same cap height as the rest of the UI, and the
   slur curve and phrase bracket are lifted out of the old buttons as ink-alpha
   patches and kept.
2. Swaps the solmisation / roman-numeral / scale-degree rows for the coloured
   buttons. Each source button's text is masked out, the bare plate is 9-slice
   fitted to the destination cell, and the text is pasted back at uniform scale
   so it is never stretched. Row bands are cleared with the grid's own
   parchment first, and every plate gets a contact shadow.

`page.py`

Turns the white score sheets on the other two screens into aged book pages.
The paper texture is lifted from the scroll UI's own score sheet (the largest
notation-free window it can find) and retiled at the target screen's scale, so
the tone (235, 216, 188) matches by construction rather than by eye. The
printed notation is re-inked in the same warm sepia as the scroll's staves,
and each page gets faint edge shading plus a soft contact shadow so it sits on
the parchment instead of being cut out of it.
