"""Bindings from a host framework's objects to the native pipelines.

The native frontends and pipelines do not know about hosts. What a host adds
to a model's frontend (its own tokenisation and image preparation, outputs left
on the device, a calibration it saves and loads, a frontend per prompt layout,
...) is a mixin under ``hosts/``, put in front of the native class the hardware
resolves to (``host_frontend_class`` in each host's ``_<model>_frontend.py``).
A mixin may read the native frontend's internals; when they change, the host
follows (its tests and bit-for-bit checks against the native frontend say
where). A capability a host needs that the native frontend lacks goes to the
native frontend as a change of its own, useful without any host.

``_native`` resolves ``flash_rt.flash_rt_kernels`` and ``flash_rt.flash_rt_fa2``
from the Kernel Hub where there is no native build.
"""
