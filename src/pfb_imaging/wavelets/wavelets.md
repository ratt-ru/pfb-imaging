# Wavelet coefficient layouts

The dictionaries in [operators/psi.py](../operators/psi.py) share filter banks
and per-level sizes. Each band reuses its own scratch buffers across bases.
The two implementations in [wavelets.py](wavelets.py) differ in how they
process the first image axis.

| Dictionary | Analysis | Coefficient axes relative to the input |
| --- | --- | --- |
| `Psi` | `dwt2d` transposes the intermediate buffer with `copyt` so both convolutions run along rows. | Reversed |
| `PsiNocopyt` | `dwt2d_nocopyt` uses a polyphase convolution along axis 0 and passes the approximation to the next level as a view. | Preserved |

Allocate coefficient cubes in `(nband, nbasis, psi.nymax, psi.nxmax)` order
for both dictionaries. The operator supplies the dimensions for its layout.
Synthesis sums the reconstructions, one per basis. The in-place variant
`PsiBandNocopyt.hdot_inplace` consumes the coefficient buffer, saving one
working copy per band.

[Wavelet tests](../../../tests/test_wavelets.py) check the entire packed
array, including padding between detail coefficients, against PyWavelets.
[Dictionary tests](../../../tests/test_psi_operator.py) cover multiple bases
and bands, coefficient shrinkage and in-place synthesis.
