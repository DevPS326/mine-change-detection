"""Validate the trained-model CPU demo on real, fixed validation examples, not training or testing."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from service.app import app, state
from minecd.serve import Detector

def main():
    model = Path(os.environ.get("MODEL", ROOT / "artifacts/model.onnx"))
    assert model.is_file(), "Place the trained model at artifacts/model.onnx"
    samples_dir = ROOT / "service/samples"
    samples = json.loads((samples_dir/"index.json").read_text())
    records = []
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["ok"] and health["model"]["threshold"] == .38
        page = client.get("/")
        assert page.status_code == 200 and "What changed at this mine?" in page.text
        assert client.get("/samples/index.json").status_code == 200
        detector = state["detector"]
        for sample in samples:
            folder = samples_dir/sample["id"]
            a, b, y = [np.array(Image.open(folder/f).convert(mode)) for f,mode in [("before.png","RGB"),("after.png","RGB"),("label.png","L")]]
            y = y > 127
            # User-facing upload route, including file read/decode and serialization.
            response = client.post("/predict", files={"before":("older.png",(folder/"before.png").read_bytes(),"image/png"),"after":("newer.png",(folder/"after.png").read_bytes(),"image/png")}, data={"metres_per_pixel":1.2})
            assert response.status_code == 200, response.text
            j=response.json()
            p=np.array(Image.open(io.BytesIO(base64.b64decode(j["mask_png"]))))>127
            assert p.shape==y.shape
            ab=detector.score(a,b);ba=detector.score(b,a);aa=detector.score(a,a);bb=detector.score(b,b)
            t=detector.card["threshold"]
            q=ba>=t
            assert np.array_equal(p,ab>=t)
            assert j["changed_pixels"]==int(p.sum())
            f1_denom=int(p.sum()+y.sum())
            observed_f1=round(2*int((p&y).sum())/f1_denom,4) if f1_denom else None
            assert observed_f1==sample.get("sample_f1"), (sample["id"], observed_f1)
            assert abs(j["changed_ha"]-int(p.sum())*1.2**2/10000)<.00051
            tp=int((p&y).sum());fp=int((p&~y).sum());fn=int((~p&y).sum())
            intersection=int((p&q).sum());union=int((p|q).sum())
            records.append({"id":sample["id"], "mine":sample["domain"],"val_row":sample["row"],
               "label_changed_percent":round(100*y.mean(),4),"predicted_changed_percent":round(100*p.mean(),4),
               "estimated_ha":j["changed_ha"],"sample_f1":round(2*tp/(2*tp+fp+fn),4) if 2*tp+fp+fn else None,
               "swap_mask_iou":round(intersection/union,4) if union else None,"swap_disagreement_percent":round(100*(p!=q).mean(),4),
               "swap_mean_abs_probability_difference":round(float(np.abs(ab-ba).mean()),6),
               "same_before_positive_percent":round(float(100*(aa>=t).mean()),4),
               "same_after_positive_percent":round(float(100*(bb>=t).mean()),4),
               "forward_api_ms":j["milliseconds"]})
        file=(samples_dir/"unchanged/before.png").read_bytes()
        assert client.post("/predict",files={"before":("a.png",b"not an image"),"after":("b.png",file)}).status_code==400
        buf=io.BytesIO();Image.new("RGB",(128,64)).save(buf,format="PNG")
        assert client.post("/predict",files={"before":("a.png",file),"after":("b.png",buf.getvalue())}).status_code==422
        assert client.post("/predict",files={"before":("a.png",file),"after":("b.png",file)},data={"metres_per_pixel":0}).status_code==422
    report={"status":"PASS","scope":"Six illustrative validation rows from three mines: four original label-fraction cases and two deliberately selected high-F1 cases. No training, test labels or aggregate accuracy/invariance claims.",
       "model_sha256":hashlib.sha256(model.read_bytes()).hexdigest(),"threshold":.38,"checks":["health","HTML","sample assets","actual trained ONNX upload/inference","mask readback and pixel count","direct ONNX/API mask equality","scaled area","invalid image","unequal image dimensions","invalid scale"],"samples":records}
    (ROOT/"evidence/demo_check.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
if __name__ == "__main__":main()
