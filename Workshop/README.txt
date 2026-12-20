UNDERSTUDY  /  NIGHT SCHOOL  /  WORKSHOP

Extract the entire ZIP anywhere on your Windows PC. Keep the files together.
Double-click Biggie Only.cmd to try the newest 00_biggie stencil.
Double-click Start Workshop.cmd to process the newest stencil_*.png in
each subject folder. Or drag one or more existing stencils onto it.
Run Tests.cmd is optional. No terminal commands or server needed.

Default folders under your Windows account in Documents\coding_projects
  Input    ComfyUI_windows_portable\ComfyUI\output\night_school\batch
  Results  night_school\outputs\workshop\<timestamp>\index.html
Each numbered folder contains PNGs and comparison.json. The gallery opens
locally in your browser. Keep index.html beside the numbered folders.
Each run uses a fresh directory. Old runs can be removed when you choose.

Requires Python with Pillow. Launchers check night_school\.venv first
and then ComfyUI_windows_portable\python_embeded. If you moved these
folders, edit HOME in workshop.py and the PY path in the .cmd files.

00 is a grayscale preview with transparency flattened on white.
01 to 03 use fixed cutoffs. Higher values generally put down more ink.
04 chooses a global cutoff from the image histogram (Otsu).
05 to 07 compare each pixel with its neighborhood.
08 to 11 independently adjust 04. Check thin lines carefully.
A black and white image can still have a poor likeness. Compare by eye.
This standalone pass does not call FLUX, train a model, or change Dean
reports. No file is uploaded. Use existing stencil outputs as input.
