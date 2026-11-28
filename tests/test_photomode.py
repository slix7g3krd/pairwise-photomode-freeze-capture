import pytest
import game.photomode as mod

CASES = [
    ("phm_photo_time_freeze", (1,)),
    ("phm_dof_params_commit", (1,)),
    ("phm_hud_hide_barrier", (1,)),
    ("phm_tile_exposure_unify", (1,)),
    ("phm_resume_event_drain", (1,)),
    ("phm_stream_position_pin", (1,)),
    ("phm_capture_graph", (1,)),
    ("load_photomode", (1,)),
    ("enter_photomode", (1,)),
    ("capture_photomode", (1,)),
    ("validate_photomode", (1,)),
    ("metrics_photomode", (1,)),
    ("audit_photomode", (1,)),
    ("fallback_photomode", (1,)),
    ("determinism_photomode", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
