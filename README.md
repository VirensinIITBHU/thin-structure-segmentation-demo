# Does image resolution matter for thin structures?

Demo for a study of solar filament segmentation: the same ResNet34-UNet trained on native 2048 px crops
and on images downsampled to 512 px, with a comparison across seven model setups and a second dataset
(FIVES retinal vessels). **Results are preliminary (one training seed).**

A static site: 8 test images with precomputed predictions, ground-truth comparison, zoom, results and
architecture diagrams. It does not run the models, so there is no image upload.

    python -m http.server -d public

`tools/build_site.py` regenerates `public/` from the local research assets.

## Data and credit

Images and annotations in `public/img/` come from MAGFiLO (Ahmadzadeh et al.,
<https://doi.org/10.7910/DVN/J6JNVK>), licensed [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/),
and are shared here for non-commercial use under the same terms. The underlying observations are from
NSO's Global Oscillation Network Group (GONG).
