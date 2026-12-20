NIGHT SCHOOL  /  PORTRAIT LAB

Extract PortraitLab directly inside night_school. Uses the existing Pillow
and NumPy packages. No ComfyUI server or model downloads required.

From night_school with your virtual environment active
  python PortraitLab/run.py 00_biggie
  python PortraitLab/run.py --all
  python PortraitLab/run.py "C:/path to a/grayscale stencil.png"

The default source is the newest stencil_*.png from the named subject
under ../ComfyUI_windows_portable/ComfyUI/output/night_school/batch.
Results go in outputs/portraits, in a new dated folder on each run.
Open its index.html locally. Saved custom crops of the effect go to the
browser download folder. The exported canvas remains full size.

Jaw and Jaw outer use a fixed lower-center region tuned for Biggie.
Clean rim cuts into gray. Outer rim cuts into black. For other poses or
two faces use either rim and drag a rectangle on the right image.
Separation includes smaller details. Soft features retains lighter marks.
Contours traces gray levels and may add extra texture. Deep ink preserves
only very dark marks. Baseline is the original fixed threshold of 128.

Use the original grayscale generation. A flattened binary stencil cannot
supply lost shading. Always check for invented edges and lost fine detail.
The change report counts pixels only. No facial recognition, retraining,
or changes to the Dean or FLUX. The example was made from the chat WebP
and may differ slightly from your local PNG.
