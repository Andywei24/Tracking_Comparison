from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Iterator

import torch


@contextmanager
def legacy_torch_load_for_trusted_checkpoints() -> Iterator[None]:
    original_torch_load = torch.load

    def torch_load_with_legacy_default(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_torch_load(*args, **kwargs)

    torch.load = torch_load_with_legacy_default
    try:
        yield
    finally:
        torch.load = original_torch_load
