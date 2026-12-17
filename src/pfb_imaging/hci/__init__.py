"""High-cadence imaging of measurement sets into time and frequency cubes.

The :func:`~pfb_imaging.core.hci.hci` driver plans images on the shared
:mod:`~pfb_imaging.hci.cube` grid. The :mod:`~pfb_imaging.hci.actors`
module schedules reads and serialises slab writes. For a single image,
see :func:`~pfb_imaging.hci.stokes2im.image_item`.
"""
