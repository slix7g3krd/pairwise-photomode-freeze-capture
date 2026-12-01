"""端到端冒烟：验证六个修复点的不变量，以及降级/确定性/恢复流程。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from game import photomode as pm


def main() -> None:
    engine = pm.load_photomode({"seed": 42})
    entered = pm.enter_photomode(engine)

    # 修复点 1：时基冻结，长曝光各子帧 FX 采样完全静止
    freeze = entered["time_freeze"]
    assert freeze["all_channels_static"], freeze
    assert freeze["wall_time_advanced_during_exposure"] > 0
    assert freeze["fx_time_advanced"] == 0
    assert freeze["logical_time_advanced"] == 0

    # 修复点 2：景深同帧提交，CoC 随光圈重算
    dof_a = engine.dof.coc_by_band.copy()
    dof_b = pm.phm_dof_params_commit(engine, f_stop=8.0)
    assert dof_b["same_frame_commit"]
    assert dof_b["depth_texture_frame"] == engine.frame_id
    assert dof_b["coc_by_band"]["2.0"] != dof_a["2.0"]

    # 修复点 3：HUD 屏障完成前快门拒绝；完成后无残留
    barrier = entered["hud_barrier"]
    assert barrier["barrier_complete"] and barrier["shutter_armed"]
    assert barrier["residual_hud"] == []

    # 修复点 4：分块统一曝光，拼接缝差值为 0
    capture = pm.capture_photomode(engine)
    assert capture["max_seam_delta"] == 0.0
    assert capture["residual_hud"] == []
    assert capture["metadata_size_matches"]

    # 修复点 5：恢复时瞬态事件排空，爆发数为 0
    drain = pm.phm_resume_event_drain(engine)
    assert drain["transient_dropped"] == 6
    assert drain["persistent_retained"] == 1
    assert drain["burst_at_resume"] == 0

    # 修复点 6：流送位置钉住
    pin = entered["stream_pin"]
    assert pin["position_held"]
    assert pin["deferred_requests"]

    # 校验 / 指标 / 审计
    validation = pm.validate_photomode(engine)
    assert validation["passed"], validation
    audit = pm.audit_photomode(engine)
    assert audit["passed"], audit
    metrics = pm.metrics_photomode(engine)
    assert metrics["tile_count"] == 4

    # 降级路径：输出尺寸与元数据一致
    engine2 = pm.load_photomode({"seed": 7})
    pm.enter_photomode(engine2)
    fb = pm.fallback_photomode(engine2)
    assert fb["degraded"] is True
    assert fb["metadata_size_matches"], fb
    assert fb["output_size"] == [fb["metadata"]["width"], fb["metadata"]["height"]]
    assert fb["metadata"]["degraded"] is True

    # 确定性：两份独立引擎同配置哈希一致
    det = pm.determinism_photomode(pm.load_photomode({"seed": 99}))
    assert det["deterministic"], det

    # 完整恢复：流送请求放行但角色世界位移为 0，HUD 在退出阶段才重排
    resumed = pm.resume_photomode(engine)
    assert resumed["status"] == "resumed"
    assert resumed["streaming"]["world_position_delta"] == 0.0
    assert resumed["hud"]["relayout_phase"] == "exit_only"
    assert engine.clock.frozen is False

    # 渲染图结构
    graph = pm.phm_capture_graph(engine)
    assert any(n["id"] == "hudless_blit" for n in graph["nodes"])

    # 裸标量入口（契约测试形态）必须全部可用
    for fn in [
        pm.phm_photo_time_freeze,
        pm.phm_dof_params_commit,
        pm.phm_hud_hide_barrier,
        pm.phm_tile_exposure_unify,
        pm.phm_resume_event_drain,
        pm.phm_stream_position_pin,
        pm.phm_capture_graph,
        pm.load_photomode,
        pm.enter_photomode,
        pm.capture_photomode,
        pm.validate_photomode,
        pm.metrics_photomode,
        pm.audit_photomode,
        pm.fallback_photomode,
        pm.determinism_photomode,
    ]:
        assert fn(1) is not None

    print("ALL SMOKE CHECKS PASSED")
    print("capture sha256:", capture["sha256"])
    print("fallback size:", fb["output_size"], "full-required MB:", fb["vram_required_full_mb"])


if __name__ == "__main__":
    main()
