from pathlib import Path
import json,onnx,shutil,hashlib
ROOT=Path(__file__).resolve().parent.parent;base=ROOT/'artifacts/round177_vector_feedback';yaw=ROOT/'artifacts/round177_vector_cautious';tag='round179_yaw_priority'
meta=json.loads((base/'deployment_metadata.json').read_text());turn=json.loads((yaw/'deployment_metadata.json').read_text())
meta.update(unpublished_continuation=tag,cadence_mixed_rule='normalized_squared_commands_yaw_priority_recovery',recovery_mixed_rule='smooth_yaw_dominance_saturates_at_equal_commands')
for key in ['trigger_tilt','settle_tilt','filtered_trigger_tilt','filtered_settle_tilt','soft_blend_start','soft_blend_stop']:meta['yaw_extended_recovery_'+key]=turn['extended_recovery_'+key]
out=ROOT/'artifacts'/tag;out.mkdir(exist_ok=True);graph=onnx.load(str(base/'policy.onnx'));onnx.helper.set_model_props(graph,meta);onnx.save(graph,str(out/'policy.onnx'));shutil.copy2(base/'policy_jit.pt',out/'policy_jit.pt');(out/'deployment_metadata.json').write_text(json.dumps(meta,indent=2))
print('YAW_PRIORITY_EXPORTED',hashlib.sha256((out/'policy.onnx').read_bytes()).hexdigest())
