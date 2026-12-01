"""SaphNet native model export (``.saphnet`` format).

PyTorch is the training environment; ``.saphnet`` is the portable
deployment artifact consumed by the native inference runtime. See
``FORMAT_SPEC.md`` for the binary specification and ``export.py`` for the
command-line exporter.
"""

from SaphNet.export.format import (
    ARCH_VERSION,
    FORMAT_VERSION,
    SaphnetFile,
    SaphnetFormatError,
    load_state_dict,
    read_saphnet,
    write_saphnet,
)

__all__ = [
    "ARCH_VERSION", "FORMAT_VERSION", "SaphnetFile", "SaphnetFormatError",
    "load_state_dict", "read_saphnet", "write_saphnet",
]