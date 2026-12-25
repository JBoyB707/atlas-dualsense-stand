# Kneeling Atlas: a stand for the PS5 DualSense controller

![Atlas holding the controller](images/three_quarter.png)

A 3D-printable display stand, modelled after the Farnese Atlas, the ancient marble statue in Naples. Instead of the globe, Atlas carries your controller on his back and holds its grips with both hands.

> **Not yet printed or tested with a real controller.** Everything below was calculated and simulated on the 3D model. The controller shape can be off by about 1.5 mm in places.

## Files

| File | What it is |
| --- | --- |
| [`print/P1S_Atlas_best-quality_0.12mm.gcode.3mf`](print/P1S_Atlas_best-quality_0.12mm.gcode.3mf) | Ready-to-print file for the **Bambu Lab P1S only** (0.4 mm nozzle, 0.12 mm layers) |
| [`print/A1_Atlas_best-quality_0.12mm.gcode.3mf`](print/A1_Atlas_best-quality_0.12mm.gcode.3mf) | Ready-to-print file for the **Bambu Lab A1 only** (not the A1 mini), 0.12 mm layers, about 33 hours, 483 g |
| [`print/A1_Atlas_standard_0.20mm.gcode.3mf`](print/A1_Atlas_standard_0.20mm.gcode.3mf) | The same for the **A1**, 0.20 mm layers, about 24 hours, 526 g |
| [`print/A1_fit-test_print-first.gcode.3mf`](print/A1_fit-test_print-first.gcode.3mf) | Small test piece for the **A1**, about 2 hours, 31 g. Checks how the left grip fits before the full print |
| [`print/START-HERE_print-guide.pdf`](print/START-HERE_print-guide.pdf) | Print guide for the P1S, in Hebrew |
| [`model/Atlas_full_model.stl`](model/Atlas_full_model.stl) | The model, for slicing on any other printer |
| [`Atlas_3D_viewer.html`](Atlas_3D_viewer.html) | 3D viewer: download it and open it in a browser |
| [`source/`](source) | The Python and Blender scripts that shaped the figure |

To download everything, choose **Code > Download ZIP**.

## Printing

- Size: 196 x 170 x 234 mm, in one piece, standing upright on its flat base.
- P1S file: about 27 hours and 483 g of PLA, supports included (slicer estimate).
- On another printer, slice the STL yourself with tree supports. Never send a ready-to-print file to a different printer model.
- The A1 files are untested too: neither they nor the P1S file have been printed yet.
- PLA softens at about 60 °C, so keep the stand out of hot cars and off radiators.

## Using it

- The controller rests at an 18 degree tilt on 7 contact areas. No button, stick or trigger is blocked, and the USB-C port stays open.
- Pegs on the back guide the charging cable (up to 5 mm thick). Wrap it round the two posts in the base.
- In simulation, a 10 N pull on the cable moved the stand, and a sideways push of about 1.8 N made it start to slide. Stick rubber feet under the base, and unplug the cable before lifting the controller.

| Back, with the cable | Contact areas |
| --- | --- |
| ![Back view](images/back.png) | ![Contact areas in colour](images/contacts.png) |

## About the source

The scripts are shared for reference and are not a one-click build: they expect the MakeHuman base mesh and work files that are not included here. The size and fit settings are in [`source/config.json`](source/config.json).

## Credits

- Body base mesh: [MakeHuman](https://github.com/makehumancommunity/makehuman), assets released under CC0 1.0.
- 3D viewer: uses [three.js](https://threejs.org), MIT License ([text](third_party/threejs-notice.txt)).
- Inspired by the Farnese Atlas, National Archaeological Museum, Naples.
- Made with Claude Code.

This is an unofficial fan project, not affiliated with or endorsed by Sony. PlayStation, PS5 and DualSense are trademarks of Sony Interactive Entertainment.
