import hashlib
import json
from pathlib import Path
import onnx
ROOT=Path(__file__).resolve().parent.parent
old=ROOT/'artifacts/round112_rl300_lateral';new=ROOT/'artifacts/round113_filtered_lateral'
a=onnx.load(str(old/'policy.onnx'));b=onnx.load(str(new/'policy.onnx'))
assert a.graph.SerializeToString()==b.graph.SerializeToString()
report=json.loads((old/'verification.json').read_text())
report.update(sha256=hashlib.sha256((new/'policy.onnx').read_bytes()).hexdigest(),
    numerical_verification_inherited_from_graph_identical_source=report['sha256'],
    graph_identical=True,requires_included_filtered_sdk=True,filter_mode='lateral_only',
    nn_graph_sha256=hashlib.sha256(b.graph.SerializeToString()).hexdigest())
(new/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
