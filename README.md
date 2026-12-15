# Does image resolution matter for thin structures?

Demo for a study of solar filament segmentation: the same ResNet34-UNet trained on native 2048 px crops
and on images downsampled to 512 px, with a comparison across seven model setups and a second dataset
(FIVES retinal vessels). **Results are preliminary (one training seed).**

**Live demo:** https://thin-structure-segmentation-demo.vercel.app

## Use the trained models

Download the weights from the [v1.0 release](https://github.com/VirensinIITBHU/thin-structure-segmentation-demo/releases/tag/v1.0) (about 98 MB each), then:

    cd model
    pip install -r requirements.txt
    curl -L -O https://github.com/VirensinIITBHU/thin-structure-segmentation-demo/releases/download/v1.0/resnet34_unet_native2048.pt
    python predict.py --weights resnet34_unet_native2048.pt sun.jpg

For the 512 px model use `resnet34_unet_resized512.pt` and add `--input-size 512`. The input is a full-disk
H-alpha image; the output is `<name>_mask.png` at 2048 px. Weights are CC BY-NC 4.0: for non-commercial research and education only,
as the Solar Filament Segmentation Challenge 2026 data rules require.

## The website

A static site: 8 test images with precomputed predictions, ground-truth comparison, zoom, results and
architecture diagrams. It does not run the models, so there is no image upload;
use `model/predict.py` for your own images.

    python -m http.server -d public

`tools/build_site.py` regenerates `public/` from the local research assets.

## Data and credit

Images and annotations in `public/img/` come from MAGFiLO (Ahmadzadeh et al.,
<https://doi.org/10.7910/DVN/J6JNVK>), licensed [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/),
and are shared here for non-commercial use under the same terms. The underlying observations are from
NSO's Global Oscillation Network Group (GONG).
