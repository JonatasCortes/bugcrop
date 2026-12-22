from __future__ import annotations

import json

import pytest

from _helpers import jpeg, make_zip


@pytest.fixture
def pitfall_zip() -> bytes:
    coco = {
        "images": [
            {"id": 1, "file_name": "a.jpg"},
            {"id": 2, "file_name": "b.jpg"},
            {"id": 3, "file_name": "c.jpg"},
        ],
        "annotations": [{"image_id": 1}] * 2 + [{"image_id": 2}] * 40,
    }
    return make_zip(
        {
            "pit/instances_default.json": json.dumps(coco),
            "pit/a.jpg": jpeg(),
            "pit/b.jpg": jpeg(),
            "pit/c.jpg": jpeg(),
        }
    )
