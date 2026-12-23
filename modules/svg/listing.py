"""modules/svg/listing.py - static asset listing for VTracer CPU vectorization."""
from __future__ import annotations

from typing import Any

def models(ctx: Any = None) -> list[dict[str, Any]]:
    return [
        {
            "name": "vtracer",
            "label": "VTracer (multi-color & binary SVG vectorizer, CPU)",
            "size": 15_000_000,
            "format": "rust_wheel",
            "capabilities": ["image_to_svg"],
            "facts": {"capabilities": ["image_to_svg"], "fit_ram_gb": 0.3},
            "backend": "vtracer"
        }
    ]
