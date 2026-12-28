import base64
import io

import numpy as np
from PIL import Image
import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(exported):
    import os
    os.environ["MODEL"] = str(exported[2])
    from service.app import app
    with TestClient(app) as c:
        yield c


def file(h=256, w=256, seed=0, kind="PNG"):
    img = np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)
    buf = io.BytesIO(); Image.fromarray(img).save(buf, kind)
    return img, buf.getvalue()


def ask(client, a, b, **form):
    return client.post("/predict", files=dict(before=("a.png", a), after=("b.png", b)), data=form)


def test_served_mask_is_the_offline_mask(client, exported):
    (ia, a), (ib, b) = file(300, 400, 1), file(300, 400, 2)
    r = ask(client, a, b)
    assert r.status_code == 200
    got = np.array(Image.open(io.BytesIO(base64.b64decode(r.json()["mask_png"])))) > 127
    mask, numbers = exported[1].report(ia, ib)
    assert (got == mask).all() and r.json()["changed_ha"] == numbers["changed_ha"]
    assert np.isclose(numbers["image_ha"], 300 * 400 * 1.44 / 10_000, atol=1e-3)


def test_bad_input_is_refused_with_a_reason(client):
    good, small = file()[1], file(200, 256)[1]
    assert ask(client, good, small).status_code == 422
    assert ask(client, good, b"not an image").status_code == 400
    assert ask(client, good, good, metres_per_pixel=0).status_code == 422
    assert ask(client, *[file(32, 32)[1]] * 2).status_code == 422
    assert client.post("/predict", files=dict(before=("a.png", good))).status_code == 422


def test_page_and_health(client):
    assert "What changed" in client.get("/").text
    assert client.get("/health").json()["model"]["threshold"] == 0.5
