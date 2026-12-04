import json
from group2_eval.integrations.external_unitree import AutoStateExtractor,DEFAULT_ALIASES
def test_extract_nested_scene():
    scene={"rigid_object":{"red_block":{"root_pos_w":[[1,2,3]],"root_quat_w":[[1,0,0,0]]},"yellow_block":{"root_pos_w":[[1,2,3.05]],"root_quat_w":[[1,0,0,0]]},"green_block":{"root_pos_w":[[1,2,3.1]],"root_quat_w":[[1,0,0,0]]}}}
    objects=AutoStateExtractor(DEFAULT_ALIASES).extract_objects({"init_state":json.dumps(scene)})
    assert set(objects)==set(DEFAULT_ALIASES)
    assert objects["green_block"].position.tolist()==[1,2,3.1]
def test_extract_action():
    action=AutoStateExtractor.extract_action({"command":{"actions":[1,2,3]}})
    assert action is not None and action.values.tolist()==[1,2,3]
