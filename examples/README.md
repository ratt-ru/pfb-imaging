Example augmenting recipes
~~~~~~~~~~~~~~~~~~~~~~~~~~
This folder contains config files that augment the imaging recipes contained in the `recipes` module.
The `recipes` module contains generic API style recipes with some sensible defaults.
These can be augmented with config files similar to the ones contained in this folder to:

* Set project level parameters to significantly shorten your terminal command.
* Overwrite defaults in the API recipe.
* Set any additonal options (e.g. backend options) that have intentially been left unset in the API recipe.

These config files can be used as examples for your own fields.
Please consider submitting your recipe for inclusion if you've managed to successfully use `pfb-imaging` for your own projects.
Some attempt will be mode to keep these recipes up to date as parameters change in the underlying API.
Recipes, like cabs, link to the default container associated with the package and therefore should be fully reproducible with a specific version of `pfb-imaging`.

Galactic Center
---------------
[SGRA_L1.yml](SGRA_L1.yml) and [SGRA_L21.yml](SGRA_L21.yml) configure the packaged `spotless` recipe for three Galactic center pointings at UHF band (data available on request), `SGRA_L1.yml` with the `ista` minor cycle and forward-backward backend, `SGRA_L21.yml` with the recipe defaults (`sara`, primal-dual). Edit the `ms` and `transfer-model-from` paths for your data, then run e.g.

```bash
stimela run pfb_imaging.recipes::spotless.yml SGRA_L1.yml gospotless obs=<obs> base-dir=output image-name=<name>
```
where `<obs>` is one of `sgra`, `gcx17` or `gcx30`.

Other examples
--------------
* [dirty_via_imager.yml](dirty_via_imager.yml): a dirty image with `pfb imager`.
* [transient_astrometry_repro.yml](transient_astrometry_repro.yml): `pfb hci` with an injected transient, to check its astrometry.
