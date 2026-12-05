"""Compatibility alias for the shared Gated Delta Network kernels."""

import sys

from fast_shared import gdn_kernels

# Both paths must see the same kernel caches and patched codec/host probes.
sys.modules[__name__] = gdn_kernels
