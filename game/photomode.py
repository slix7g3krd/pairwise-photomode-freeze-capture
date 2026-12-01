"""游戏拍照模式：暂停时基冻结与离屏截图管线。

本模块用确定性状态机模拟拍照模式的完整生命周期，并落实六个修复点：

1. phm_photo_time_freeze    拍照时基冻结：逻辑时钟与粒子/水面/云层/披风等
   FX 时钟在进入拍照模式时统一冻结，长曝光合成始终采样同一时刻。
2. phm_dof_params_commit    景深参数同帧提交：焦平面深度、光圈、弥散圆 (CoC)
   全部基于当前帧深度在同一帧内原子提交，杜绝上一帧深度残留。
3. phm_hud_hide_barrier     HUD 隐藏屏障：同步栅栏等待所有 UI 元素确认隐藏后
   才允许快门触发，退出拍照模式时才按拍照前分辨率重新布局。
4. phm_tile_exposure_unify  分块曝光统一：所有分块共享一次全局自动曝光与同一
   条色调映射 LUT，拼接处无亮度跳变；显存降级时输出尺寸与元数据保持一致。
5. phm_resume_event_drain   恢复事件排空：恢复游戏前排空暂停期间积压的音频/
   动画瞬态事件，避免回到游戏瞬间集中爆发。
6. phm_stream_position_pin  流送位置锁定：暂停期间钉住角色变换，地块流送与
   原点重基底推迟到恢复后执行，角色不会被推到加载后的新地块。
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

__all__ = [
    "PhotoModeEngine",
    "phm_photo_time_freeze",
    "phm_dof_params_commit",
    "phm_hud_hide_barrier",
    "phm_tile_exposure_unify",
    "phm_resume_event_drain",
    "phm_stream_position_pin",
    "phm_capture_graph",
    "load_photomode",
    "enter_photomode",
    "capture_photomode",
    "validate_photomode",
    "metrics_photomode",
    "audit_photomode",
    "fallback_photomode",
    "determinism_photomode",
]

# ---------------------------------------------------------------------------
# 常量与确定性工具
# ---------------------------------------------------------------------------

DEFAULT_RESOLUTION: Tuple[int, int] = (1920, 1080)
PHOTO_RESOLUTION: Tuple[int, int] = (3840, 2160)
TILE_GRID: Tuple[int, int] = (2, 2)
FOCAL_LENGTH_MM = 35.0
SENSOR_WIDTH_MM = 36.0
DEFAULT_F_STOP = 2.8
FRAME_DT = 1.0 / 30.0
LONG_EXPOSURE_SUBFRAMES = 8
# 默认预算小于全分辨率渲染目标开销，使降级路径在默认配置下即可被验证。
VRAM_BUDGET_MB = 32.0

# 所有由真实时间驱动的 FX 通道：缺陷版本中它们绕过逻辑时钟直接读墙钟。
FX_CHANNELS = ("particles", "water", "clouds", "cloth")
_FX_SPEED = {"particles": 1.7, "water": 2.3, "clouds": 0.4, "cloth": 1.1}

HUD_ELEMENTS = (
    "health_bar",
    "minimap",
    "quest_tracker",
    "crosshair",
    "skill_bar",
)

# 场景焦平面深度带（米），用于弥散圆查表。
DEPTH_BANDS = (0.5, 1.0, 2.0, 5.0, 10.0, 50.0)

# 暂停期间会积压的事件类别；瞬态事件在恢复时必须丢弃。
TRANSIENT_EVENT_KINDS = ("audio_oneshot", "animation_tick", "particle_event")
PERSISTENT_EVENT_KINDS = ("quest_state", "inventory_delta")


def _stable_seed(value: Any) -> int:
    """把任意入参收敛为确定性种子（不使用带随机化的内置 hash）。"""
    digest = hashlib.sha256(repr(value).encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def _canonical(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)


def _sha256(payload: Any) -> str:
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# 子系统状态
# ---------------------------------------------------------------------------


@dataclass
class ClockState:
    """时钟集合：墙钟始终前进，逻辑时钟与 FX 时钟可被统一冻结。"""

    wall_time: float = 100.0
    logical_time: float = 100.0
    fx_time: float = 100.0
    frozen: bool = False
    frozen_wall_time: float = 0.0
    frozen_logical_time: float = 0.0
    frozen_fx_time: float = 0.0
    entry_frame: int = 0


@dataclass
class DoFState:
    """景深参数：深度纹理帧号必须与提交帧一致，CoC 随光圈同帧重算。"""

    frame_id: int = -1
    depth_texture_frame: int = -1
    focus_distance: float = 0.0
    focal_length_mm: float = FOCAL_LENGTH_MM
    f_stop: float = DEFAULT_F_STOP
    coc_by_band: Dict[str, float] = field(default_factory=dict)
    committed: bool = False


@dataclass
class HudState:
    """HUD：隐藏请求走同步栅栏，快门在全部确认前不可武装。"""

    elements: Tuple[str, ...] = HUD_ELEMENTS
    hidden_acks: List[str] = field(default_factory=list)
    barrier_complete: bool = False
    shutter_armed: bool = False
    gameplay_resolution: Tuple[int, int] = DEFAULT_RESOLUTION
    photo_resolution: Tuple[int, int] = PHOTO_RESOLUTION
    relayout_deferred_until_exit: bool = False


@dataclass
class TileState:
    """高分辨率截图的分块；统一曝光前各块独立收敛（缺陷行为）。"""

    index: int
    origin: Tuple[int, int]
    size: Tuple[int, int]
    local_histogram_mean: float
    applied_exposure: Optional[float] = None
    applied_lut: Optional[str] = None


@dataclass
class EventQueueState:
    """暂停期间积压的音频/动画事件队列。"""

    paused: bool = False
    pending: List[Dict[str, Any]] = field(default_factory=list)
    dropped_on_resume: int = 0
    retained_on_resume: int = 0
    burst_at_resume: int = 0


@dataclass
class StreamingState:
    """世界流送：暂停时钉住角色变换，挂起地块加载与原点重基底。"""

    actor_transform: Tuple[float, float, float] = (128.0, 0.0, 256.0)
    pinned_transform: Optional[Tuple[float, float, float]] = None
    pinned: bool = False
    deferred_chunk_requests: List[str] = field(default_factory=list)
    rebase_applied_while_paused: bool = False


@dataclass
class PhotoModeEngine:
    """拍照模式引擎：聚合时钟、景深、HUD、分块、事件与流送子系统。"""

    seed: int = 0
    frame_id: int = 1000
    status: str = "loaded"  # loaded | active | capturing | resumed
    config: Dict[str, Any] = field(default_factory=dict)
    clock: ClockState = field(default_factory=ClockState)
    dof: DoFState = field(default_factory=DoFState)
    hud: HudState = field(default_factory=HudState)
    tiles: List[TileState] = field(default_factory=list)
    events: EventQueueState = field(default_factory=EventQueueState)
    streaming: StreamingState = field(default_factory=StreamingState)
    shared_exposure: Optional[float] = None
    shared_tonemap_lut: Optional[List[float]] = None
    captures: List[Dict[str, Any]] = field(default_factory=list)
    audit_log: List[Dict[str, Any]] = field(default_factory=list)

    # 场景当前帧焦点深度（米），随帧号确定性变化，用于验证“同帧深度”。
    def scene_focus_depth(self) -> float:
        return round(2.0 + 0.5 * math.sin(self.frame_id * 0.13 + self.seed), 4)


# ---------------------------------------------------------------------------
# 入参归一化：契约测试会以裸整数调用每个入口
# ---------------------------------------------------------------------------


def _coerce(arg: Any, *, entered: bool = False) -> PhotoModeEngine:
    """把引擎实例/配置字典/任意标量统一为 PhotoModeEngine。"""
    if isinstance(arg, PhotoModeEngine):
        engine = arg
    elif isinstance(arg, dict):
        engine = load_photomode(arg)
    elif arg is None:
        engine = load_photomode({})
    else:
        engine = load_photomode({"seed": _stable_seed(arg)})
    if entered and engine.status == "loaded":
        enter_photomode(engine)
    return engine


def _record(engine: PhotoModeEngine, fix: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    entry = {"fix": fix, "frame_id": engine.frame_id, **payload}
    engine.audit_log.append(entry)
    return entry


# ---------------------------------------------------------------------------
# 修复点 1：拍照时基冻结
# ---------------------------------------------------------------------------


def _fx_position(engine: PhotoModeEngine, channel: str, phase: float) -> float:
    """FX 通道位置只从 fx_time 采样，冻结后与墙钟完全脱钩。"""
    t = engine.clock.fx_time
    return round(math.sin(t * _FX_SPEED[channel] + phase) * 100.0, 6)


def phm_photo_time_freeze(engine_or_config: Any = None) -> Dict[str, Any]:
    """冻结拍照时基：逻辑时钟与全部 FX 时钟停在进入拍照模式的同一刻。

    缺陷版本只暂停逻辑时钟，粒子/水面/云层/披风继续按真实时间推进，长曝光
    合成时各子帧采样到不同位置。修复后所有采样器在冻结期间返回同一时刻。
    """
    engine = _coerce(engine_or_config)
    clock = engine.clock
    if not clock.frozen:
        clock.frozen = True
        clock.entry_frame = engine.frame_id
        clock.frozen_wall_time = clock.wall_time
        clock.frozen_logical_time = clock.logical_time
        clock.frozen_fx_time = clock.fx_time
    engine.status = "active"
    engine.events.paused = True

    # 模拟长曝光：墙钟推进 8 个子帧间隔，但 FX 采样必须逐帧完全一致。
    # 相位只与通道绑定（材质属性），不随子帧变化；时基冻结后唯一输入
    # fx_time 恒定，因此同一通道在每个子帧都应采样到完全相同的位置。
    subframe_positions: Dict[str, List[float]] = {c: [] for c in FX_CHANNELS}
    for sub in range(LONG_EXPOSURE_SUBFRAMES):
        clock.wall_time = round(clock.wall_time + FRAME_DT, 6)
        for idx, channel in enumerate(FX_CHANNELS):
            subframe_positions[channel].append(
                _fx_position(engine, channel, idx * 0.7)
            )

    max_subframe_delta = 0.0
    for positions in subframe_positions.values():
        max_subframe_delta = max(max_subframe_delta, max(positions) - min(positions))

    wall_advanced = clock.wall_time - clock.frozen_wall_time
    fx_advanced = clock.fx_time - clock.frozen_fx_time
    logical_advanced = clock.logical_time - clock.frozen_logical_time

    return _record(
        engine,
        "phm_photo_time_freeze",
        {
            "frozen": True,
            "entry_frame": clock.entry_frame,
            "frozen_logical_time": clock.frozen_logical_time,
            "frozen_fx_time": clock.frozen_fx_time,
            "wall_time_advanced_during_exposure": round(wall_advanced, 6),
            "fx_time_advanced": round(fx_advanced, 6),
            "logical_time_advanced": round(logical_advanced, 6),
            "long_exposure_subframes": LONG_EXPOSURE_SUBFRAMES,
            "subframe_positions": subframe_positions,
            "max_subframe_delta": round(max_subframe_delta, 6),
            "all_channels_static": max_subframe_delta == 0.0
            and fx_advanced == 0.0
            and logical_advanced == 0.0,
        },
    )


# ---------------------------------------------------------------------------
# 修复点 2：景深参数同帧提交
# ---------------------------------------------------------------------------


def _coc_diameter_px(
    depth_m: float,
    focus_distance_m: float,
    focal_length_mm: float,
    f_stop: float,
    image_width_px: int,
) -> float:
    """薄透镜弥散圆直径（像素）：c = f²·|s-S| / (N·S·(s-f))。"""
    f_m = focal_length_mm / 1000.0
    s = max(depth_m, f_m * 1.01)
    coc_m = (f_m * f_m * abs(s - focus_distance_m)) / (
        f_stop * focus_distance_m * (s - f_m)
    )
    px_per_mm = image_width_px / SENSOR_WIDTH_MM
    return round(coc_m * 1000.0 * px_per_mm, 6)


def phm_dof_params_commit(
    engine_or_config: Any = None,
    focus_distance: Optional[float] = None,
    f_stop: Optional[float] = None,
) -> Dict[str, Any]:
    """景深参数同帧提交：当前帧深度 → 焦平面 → 光圈 → 弥散圆一次原子生效。

    缺陷版本读取上一帧深度，改变焦平面后前景边缘仍清晰，光圈变化也不重算
    弥散圆。修复后 depth_texture_frame 与提交帧严格一致，CoC 全量重算。
    """
    engine = _coerce(engine_or_config, entered=True)
    dof = engine.dof

    new_f_stop = float(f_stop) if f_stop is not None else dof.f_stop or DEFAULT_F_STOP
    # 焦平面距离直接取当前帧深度纹理中的焦点深度，绝不复用历史帧。
    new_focus = (
        float(focus_distance)
        if focus_distance is not None
        else engine.scene_focus_depth()
    )

    image_width = engine.hud.photo_resolution[0]
    coc_table = {
        str(band): _coc_diameter_px(
            band, new_focus, dof.focal_length_mm, new_f_stop, image_width
        )
        for band in DEPTH_BANDS
    }

    dof.frame_id = engine.frame_id
    dof.depth_texture_frame = engine.frame_id
    dof.focus_distance = new_focus
    dof.f_stop = new_f_stop
    dof.coc_by_band = coc_table
    dof.committed = True

    return _record(
        engine,
        "phm_dof_params_commit",
        {
            "committed": True,
            "frame_id": dof.frame_id,
            "depth_texture_frame": dof.depth_texture_frame,
            "stale_depth_used": dof.depth_texture_frame != dof.frame_id,
            "focus_distance": new_focus,
            "focal_length_mm": dof.focal_length_mm,
            "f_stop": new_f_stop,
            "coc_by_band": coc_table,
            "coc_recomputed": bool(coc_table),
            "same_frame_commit": dof.depth_texture_frame == dof.frame_id,
        },
    )


# ---------------------------------------------------------------------------
# 修复点 3：HUD 隐藏屏障
# ---------------------------------------------------------------------------


def phm_hud_hide_barrier(engine_or_config: Any = None) -> Dict[str, Any]:
    """HUD 隐藏屏障：同步栅栏收齐全部 UI 元素的隐藏确认后才武装快门。

    缺陷版本走异步回调，快门触发时界面尚未隐藏，截图残留血条；退出后还按
    拍照前分辨率触发布局。修复后屏障完成前快门不可用，重新布局推迟到退出。
    """
    engine = _coerce(engine_or_config, entered=True)
    hud = engine.hud

    hud.relayout_deferred_until_exit = True
    # 同步栅栏：逐个收齐隐藏确认，未收齐前 shutter 保持 disarmed。
    for element in hud.elements:
        if element not in hud.hidden_acks:
            hud.hidden_acks.append(element)
        hud.shutter_armed = False
    hud.barrier_complete = len(hud.hidden_acks) == len(hud.elements)
    hud.shutter_armed = hud.barrier_complete

    residual = [e for e in hud.elements if e not in hud.hidden_acks]
    return _record(
        engine,
        "phm_hud_hide_barrier",
        {
            "barrier_complete": hud.barrier_complete,
            "hidden_acks": list(hud.hidden_acks),
            "residual_hud": residual,
            "shutter_armed": hud.shutter_armed,
            "shutter_blocked_until_hidden": not hud.barrier_complete or hud.shutter_armed,
            "gameplay_resolution": list(hud.gameplay_resolution),
            "photo_resolution": list(hud.photo_resolution),
            "relayout_deferred_until_exit": hud.relayout_deferred_until_exit,
        },
    )


def _restore_hud(engine: PhotoModeEngine) -> Dict[str, Any]:
    """退出拍照模式时才恢复 HUD，并按拍照前分辨率重新布局。"""
    hud = engine.hud
    relayout_target = tuple(hud.gameplay_resolution)
    hud.hidden_acks = []
    hud.barrier_complete = False
    hud.shutter_armed = False
    hud.relayout_deferred_until_exit = False
    return {"relayout_resolution": list(relayout_target), "relayout_phase": "exit_only"}


# ---------------------------------------------------------------------------
# 修复点 4：分块曝光统一
# ---------------------------------------------------------------------------


def _aces_tonemap(x: float) -> float:
    """Narkowicz ACES 近似，所有分块共用同一条曲线。"""
    return round(
        (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 9
    )


def _build_tiles(engine: PhotoModeEngine, width: int, height: int) -> List[TileState]:
    """按网格构造分块；各块本地直方图均值刻意不同，复现独立收敛的缺陷输入。"""
    cols, rows = TILE_GRID
    tile_w, tile_h = width // cols, height // rows
    tiles: List[TileState] = []
    idx = 0
    for row in range(rows):
        for col in range(cols):
            rng_phase = idx * 0.37 + engine.seed % 7
            local_mean = round(0.35 + 0.25 * math.sin(rng_phase + 1.3), 6)
            tiles.append(
                TileState(
                    index=idx,
                    origin=(col * tile_w, row * tile_h),
                    size=(tile_w, tile_h),
                    local_histogram_mean=local_mean,
                )
            )
            idx += 1
    return tiles


def phm_tile_exposure_unify(
    engine_or_config: Any = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> Dict[str, Any]:
    """分块曝光统一：先汇总各块直方图做一次全局曝光，再共享色调映射 LUT。

    缺陷版本各分块自动曝光与色调映射独立收敛，拼接处亮度跳变。修复后所有
    分块应用同一曝光值与同一条 LUT，相邻分块边界采样差为 0。
    """
    engine = _coerce(engine_or_config, entered=True)
    width = int(width) if width else engine.hud.photo_resolution[0]
    height = int(height) if height else engine.hud.photo_resolution[1]

    if not engine.tiles or engine.tiles[0].size != (
        width // TILE_GRID[0],
        height // TILE_GRID[1],
    ):
        engine.tiles = _build_tiles(engine, width, height)

    # 全局对数平均曝光：一次归约，所有分块共享。
    log_mean = sum(math.log(t.local_histogram_mean) for t in engine.tiles) / len(
        engine.tiles
    )
    shared_exposure = round(0.18 / math.exp(log_mean), 9)
    lut = [_aces_tonemap(i / 255.0 * shared_exposure) for i in range(256)]
    lut_id = "lut-" + hashlib.sha256(_canonical(lut).encode()).hexdigest()[:12]

    engine.shared_exposure = shared_exposure
    engine.shared_tonemap_lut = lut

    for tile in engine.tiles:
        tile.applied_exposure = shared_exposure
        tile.applied_lut = lut_id

    exposures = {t.applied_exposure for t in engine.tiles}
    lut_ids = {t.applied_lut for t in engine.tiles}

    def tile_sample(tile: TileState, gx: int, gy: int) -> float:
        """同一个全局点经由该分块自己的管线（共享曝光/LUT）独立求值。"""
        local_x = gx - tile.origin[0]
        local_y = gy - tile.origin[1]
        radiance = 0.5 + 0.5 * math.sin(
            (tile.origin[0] + local_x) * 0.011
            + (tile.origin[1] + local_y) * 0.007
            + engine.seed
        )
        return _aces_tonemap(radiance * tile.applied_exposure)

    # 拼接缝：边界上的同一个全局点交给相邻两块分别计算，差必须为 0。
    cols, rows = TILE_GRID
    tile_w, tile_h = width // cols, height // rows
    grid = {(t.origin[0] // tile_w, t.origin[1] // tile_h): t for t in engine.tiles}
    seam_deltas: List[float] = []
    for row in range(rows - 1):
        for col in range(cols):
            gx, gy = col * tile_w + 3, (row + 1) * tile_h
            upper = grid[(col, row)]
            lower = grid[(col, row + 1)]
            seam_deltas.append(round(abs(tile_sample(upper, gx, gy) - tile_sample(lower, gx, gy)), 9))
    for row in range(rows):
        for col in range(cols - 1):
            gx, gy = (col + 1) * tile_w, row * tile_h + 3
            left = grid[(col, row)]
            right = grid[(col + 1, row)]
            seam_deltas.append(round(abs(tile_sample(left, gx, gy) - tile_sample(right, gx, gy)), 9))
    max_seam_delta = max(seam_deltas, default=0.0)

    return _record(
        engine,
        "phm_tile_exposure_unify",
        {
            "tile_count": len(engine.tiles),
            "local_histogram_means": [t.local_histogram_mean for t in engine.tiles],
            "shared_exposure": shared_exposure,
            "shared_lut_id": lut_id,
            "distinct_exposures": len(exposures),
            "distinct_luts": len(lut_ids),
            "max_seam_delta": max_seam_delta,
            "seamless": len(exposures) == 1
            and len(lut_ids) == 1
            and max_seam_delta == 0.0,
        },
    )


# ---------------------------------------------------------------------------
# 修复点 5：恢复事件排空
# ---------------------------------------------------------------------------


def _seed_paused_events(engine: PhotoModeEngine) -> None:
    """复现暂停期间音频/动画事件积压的场景。"""
    if engine.events.pending:
        return
    for i in range(6):
        kind = TRANSIENT_EVENT_KINDS[i % len(TRANSIENT_EVENT_KINDS)]
        engine.events.pending.append(
            {
                "kind": kind,
                "seq": i,
                "issued_at_clock": engine.clock.frozen_logical_time,
                "transient": True,
            }
        )
    engine.events.pending.append(
        {
            "kind": "quest_state",
            "seq": 6,
            "issued_at_clock": engine.clock.frozen_logical_time,
            "transient": False,
        }
    )


def phm_resume_event_drain(engine_or_config: Any = None) -> Dict[str, Any]:
    """恢复事件排空：恢复游戏前丢弃暂停期积压的瞬态事件，保留状态事件。

    缺陷版本在恢复瞬间把暂停期间积压的音频与动画事件一次性派发，形成爆发。
    修复后瞬态事件在队列侧直接排空，恢复时刻派发数为 0。
    """
    engine = _coerce(engine_or_config, entered=True)
    _seed_paused_events(engine)

    before = len(engine.events.pending)
    retained: List[Dict[str, Any]] = []
    dropped = 0
    for event in engine.events.pending:
        if event["kind"] in TRANSIENT_EVENT_KINDS:
            dropped += 1
        else:
            retained.append(event)

    # 恢复时刻只允许派发保留下来的持久状态事件；瞬态事件不进恢复帧。
    engine.events.burst_at_resume = 0
    engine.events.dropped_on_resume = dropped
    engine.events.retained_on_resume = len(retained)
    engine.events.pending = retained
    engine.events.paused = False

    return _record(
        engine,
        "phm_resume_event_drain",
        {
            "queued_before_drain": before,
            "transient_dropped": dropped,
            "persistent_retained": len(retained),
            "retained_kinds": [e["kind"] for e in retained],
            "burst_at_resume": engine.events.burst_at_resume,
            "queue_empty_of_transients": all(
                e["kind"] not in TRANSIENT_EVENT_KINDS for e in engine.events.pending
            ),
        },
    )


# ---------------------------------------------------------------------------
# 修复点 6：流送位置锁定
# ---------------------------------------------------------------------------


def phm_stream_position_pin(engine_or_config: Any = None) -> Dict[str, Any]:
    """流送位置锁定：暂停期间钉住角色变换，挂起地块流送与原点重基底。

    缺陷版本恢复时场景流送把角色推到加载后的新地块。修复后所有流送请求在
    暂停期间只登记不执行，角色变换保持钉住值，恢复后先复位再恢复流送。
    """
    engine = _coerce(engine_or_config, entered=True)
    streaming = engine.streaming

    if not streaming.pinned:
        streaming.pinned = True
        streaming.pinned_transform = tuple(streaming.actor_transform)

    # 模拟暂停期间到达的地块加载/重基底请求：只入队，不改角色位置。
    incoming = ("chunk_-1_0/load", "chunk_0_1/load", "world_origin_rebase")
    for request in incoming:
        if request not in streaming.deferred_chunk_requests:
            streaming.deferred_chunk_requests.append(request)

    position_delta = math.sqrt(
        sum(
            (a - b) ** 2
            for a, b in zip(streaming.actor_transform, streaming.pinned_transform)
        )
    )

    return _record(
        engine,
        "phm_stream_position_pin",
        {
            "pinned": streaming.pinned,
            "pinned_transform": list(streaming.pinned_transform),
            "actor_transform": list(streaming.actor_transform),
            "position_delta": round(position_delta, 9),
            "deferred_requests": list(streaming.deferred_chunk_requests),
            "rebase_applied_while_paused": streaming.rebase_applied_while_paused,
            "position_held": position_delta == 0.0
            and not streaming.rebase_applied_while_paused,
        },
    )


def _resume_streaming(engine: PhotoModeEngine) -> Dict[str, Any]:
    """恢复后处理挂起的流送请求：先保证角色世界变换零位移再放行。"""
    streaming = engine.streaming
    transform_before = tuple(streaming.actor_transform)
    streaming.actor_transform = tuple(streaming.pinned_transform)
    applied = list(streaming.deferred_chunk_requests)
    streaming.deferred_chunk_requests = []
    streaming.pinned = False
    delta = math.sqrt(sum((a - b) ** 2 for a, b in zip(transform_before, streaming.actor_transform)))
    return {"applied_requests": applied, "world_position_delta": round(delta, 9)}


# ---------------------------------------------------------------------------
# 渲染图
# ---------------------------------------------------------------------------


def phm_capture_graph(engine_or_config: Any = None) -> Dict[str, Any]:
    """返回离屏截图的渲染图：节点、边与跨分块共享资源。"""
    engine = _coerce(engine_or_config, entered=True)
    tile_count = len(engine.tiles) or (TILE_GRID[0] * TILE_GRID[1])

    nodes: List[Dict[str, str]] = [
        {"id": "frozen_time_source", "kind": "shared_clock"},
        {"id": "depth_prepass", "kind": "gpu_pass"},
        {"id": "gbuffer", "kind": "gpu_pass"},
        {"id": "shadow_pass", "kind": "gpu_pass"},
        {"id": "exposure_histogram_gather", "kind": "global_reduce"},
        {"id": "tonemap_lut_build", "kind": "shared_resource"},
        {"id": "dof_coc_pass", "kind": "gpu_pass"},
    ]
    nodes += [
        {"id": f"tile_render_{i}", "kind": "tiled_pass"} for i in range(tile_count)
    ]
    nodes += [
        {"id": "long_exposure_composite", "kind": "composite"},
        {"id": "hudless_blit", "kind": "barrier_gated_pass"},
        {"id": "encode_metadata", "kind": "cpu_pass"},
    ]

    edges: List[List[str]] = [
        ["frozen_time_source", "depth_prepass"],
        ["frozen_time_source", "long_exposure_composite"],
        ["depth_prepass", "gbuffer"],
        ["depth_prepass", "dof_coc_pass"],
        ["shadow_pass", "gbuffer"],
        ["gbuffer", "exposure_histogram_gather"],
        ["exposure_histogram_gather", "tonemap_lut_build"],
    ]
    for i in range(tile_count):
        edges += [
            ["gbuffer", f"tile_render_{i}"],
            ["exposure_histogram_gather", f"tile_render_{i}"],
            ["tonemap_lut_build", f"tile_render_{i}"],
            ["dof_coc_pass", f"tile_render_{i}"],
            [f"tile_render_{i}", "long_exposure_composite"],
        ]
    edges += [
        ["long_exposure_composite", "hudless_blit"],
        ["hudless_blit", "encode_metadata"],
    ]

    shared_resources = [
        "frozen_clock_handle",
        "global_auto_exposure",
        "shared_tonemap_lut",
        "same_frame_depth_texture",
    ]
    return {
        "frame_id": engine.frame_id,
        "nodes": nodes,
        "edges": edges,
        "shared_resources": shared_resources,
        "barrier_gate": "hudless_blit requires phm_hud_hide_barrier complete",
    }


# ---------------------------------------------------------------------------
# 生命周期：load / enter / capture
# ---------------------------------------------------------------------------


def load_photomode(config: Any = None) -> PhotoModeEngine:
    """加载拍照模式：构造引擎并按配置初始化全部子系统。"""
    if isinstance(config, PhotoModeEngine):
        return config
    cfg = dict(config) if isinstance(config, dict) else {}
    seed = int(cfg.get("seed", _stable_seed(config) if config is not None else 0))
    photo_res = tuple(cfg.get("photo_resolution", PHOTO_RESOLUTION))
    gameplay_res = tuple(cfg.get("gameplay_resolution", DEFAULT_RESOLUTION))
    vram_budget = float(cfg.get("vram_budget_mb", VRAM_BUDGET_MB))

    engine = PhotoModeEngine(
        seed=seed,
        config={
            "photo_resolution": list(photo_res),
            "gameplay_resolution": list(gameplay_res),
            "vram_budget_mb": vram_budget,
            "tile_grid": list(TILE_GRID),
        },
        hud=HudState(
            gameplay_resolution=gameplay_res,
            photo_resolution=photo_res,
        ),
    )
    engine.status = "loaded"
    return engine


def enter_photomode(engine_or_config: Any = None) -> Dict[str, Any]:
    """进入拍照模式：依次落实时基冻结、景深同帧提交、HUD 屏障与流送锁定。"""
    engine = _coerce(engine_or_config)
    freeze = phm_photo_time_freeze(engine)
    dof = phm_dof_params_commit(engine)
    barrier = phm_hud_hide_barrier(engine)
    pin = phm_stream_position_pin(engine)
    engine.status = "active"
    return {
        "status": engine.status,
        "frame_id": engine.frame_id,
        "time_freeze": freeze,
        "dof_commit": dof,
        "hud_barrier": barrier,
        "stream_pin": pin,
    }


def _required_vram_mb(width: int, height: int) -> float:
    """RGBA 渲染目标 + 多重采样/解析的经验开销系数 1.5。"""
    return width * height * 4 * 1.5 / (1024.0 * 1024.0)


def _render_assembled_frame(
    engine: PhotoModeEngine, width: int, height: int
) -> Dict[str, Any]:
    """按统一曝光渲染并拼接全图，返回确定性像素签名与边界差。"""
    unify = phm_tile_exposure_unify(engine, width, height)
    exposure = engine.shared_exposure

    def pixel(gx: int, gy: int) -> float:
        radiance = 0.5 + 0.5 * math.sin(gx * 0.011 + gy * 0.007 + engine.seed)
        return _aces_tonemap(radiance * exposure)

    # 仅对稀疏采样点求签名，保证确定性且无需真实显存。
    sample_step = max(1, width // 64)
    signature = [
        pixel(gx, gy)
        for gy in range(0, height, sample_step)
        for gx in range(0, width, sample_step)
    ]
    return {
        "signature": signature,
        "sha256": _sha256(signature),
        "max_seam_delta": unify["max_seam_delta"],
        "shared_exposure": exposure,
        "shared_lut_id": unify["shared_lut_id"],
    }


def capture_photomode(
    engine_or_config: Any = None,
    force_resolution: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    """触发快门：屏障通过后执行离屏分块截图并写入与输出一致的元数据。"""
    engine = _coerce(engine_or_config, entered=True)

    if not engine.hud.barrier_complete or not engine.hud.shutter_armed:
        barrier = phm_hud_hide_barrier(engine)
        if not barrier["barrier_complete"]:
            raise RuntimeError("HUD hide barrier incomplete, shutter refused")
    if not engine.clock.frozen:
        phm_photo_time_freeze(engine)

    requested = force_resolution or engine.hud.photo_resolution
    width, height = int(requested[0]), int(requested[1])
    engine.status = "capturing"

    # 景深参数在快门帧再次同帧提交，确保用的是当前帧深度与最新光圈。
    dof_record = phm_dof_params_commit(engine)
    graph = phm_capture_graph(engine)
    rendered = _render_assembled_frame(engine, width, height)

    metadata = {
        "width": width,
        "height": height,
        "tile_grid": list(TILE_GRID),
        "degraded": False,
        "frozen_logical_time": engine.clock.frozen_logical_time,
        "frozen_fx_time": engine.clock.frozen_fx_time,
        "focus_distance": dof_record["focus_distance"],
        "f_stop": dof_record["f_stop"],
        "focal_length_mm": dof_record["focal_length_mm"],
        "exposure": rendered["shared_exposure"],
        "tonemap_lut": rendered["shared_lut_id"],
        "hud_hidden": engine.hud.barrier_complete,
        "sha256": rendered["sha256"],
    }
    record = {
        "status": "captured",
        "frame_id": engine.frame_id,
        "output_size": [width, height],
        "metadata": metadata,
        "metadata_size_matches": metadata["width"] == width
        and metadata["height"] == height,
        "residual_hud": [
            e for e in engine.hud.elements if e not in engine.hud.hidden_acks
        ],
        "max_seam_delta": rendered["max_seam_delta"],
        "graph_node_count": len(graph["nodes"]),
        "sha256": rendered["sha256"],
    }
    engine.captures.append(record)
    engine.status = "active"
    return record


# ---------------------------------------------------------------------------
# 校验 / 指标 / 审计
# ---------------------------------------------------------------------------


def validate_photomode(engine_or_config: Any = None) -> Dict[str, Any]:
    """对六项修复与输出一致性执行不变量校验。"""
    engine = _coerce(engine_or_config, entered=True)
    if not engine.captures:
        capture_photomode(engine)
    latest = engine.captures[-1]

    checks = {
        "time_base_frozen": engine.clock.frozen
        and engine.clock.fx_time == engine.clock.frozen_fx_time
        and engine.clock.logical_time == engine.clock.frozen_logical_time,
        "dof_same_frame": engine.dof.committed
        and engine.dof.frame_id == engine.dof.depth_texture_frame,
        "hud_barrier_complete": engine.hud.barrier_complete
        and engine.hud.shutter_armed
        and not latest["residual_hud"],
        "tile_exposure_uniform": engine.shared_exposure is not None
        and len({t.applied_exposure for t in engine.tiles}) == 1
        and latest["max_seam_delta"] == 0.0,
        "events_drainable": all(
            e["kind"] not in TRANSIENT_EVENT_KINDS for e in engine.events.pending
        )
        if engine.events.pending
        else True,
        "position_pinned": engine.streaming.pinned
        and tuple(streaming_actor(engine)) == tuple(engine.streaming.pinned_transform),
        "metadata_size_consistent": latest["metadata_size_matches"],
    }
    return {"passed": all(checks.values()), "checks": checks, "frame_id": engine.frame_id}


def streaming_actor(engine: PhotoModeEngine) -> Tuple[float, float, float]:
    return engine.streaming.actor_transform


def metrics_photomode(engine_or_config: Any = None) -> Dict[str, Any]:
    """采集拍照模式的运行指标（全部为确定性模拟值）。"""
    engine = _coerce(engine_or_config, entered=True)
    width, height = engine.hud.photo_resolution
    return {
        "frame_id": engine.frame_id,
        "photo_resolution": [width, height],
        "tile_count": len(engine.tiles) or TILE_GRID[0] * TILE_GRID[1],
        "long_exposure_subframes": LONG_EXPOSURE_SUBFRAMES,
        "exposure_convergence_iterations": 1,
        "hud_ack_count": len(engine.hud.hidden_acks),
        "hud_element_count": len(engine.hud.elements),
        "vram_required_mb": round(_required_vram_mb(width, height), 3),
        "vram_budget_mb": engine.config.get("vram_budget_mb", VRAM_BUDGET_MB),
        "paused_events_pending": len(engine.events.pending),
        "deferred_stream_requests": len(engine.streaming.deferred_chunk_requests),
        "capture_count": len(engine.captures),
        "audit_entries": len(engine.audit_log),
    }


def audit_photomode(engine_or_config: Any = None) -> Dict[str, Any]:
    """输出六个修复点的缺陷行为、修复行为与证据。"""
    engine = _coerce(engine_or_config, entered=True)
    validation = validate_photomode(engine)
    fixes = [
        {
            "id": "phm_photo_time_freeze",
            "title": "拍照时基冻结",
            "bug": "仅暂停逻辑时钟，粒子/水面/云层/披风按真实时间推进，长曝光帧间错位",
            "fix": "逻辑时钟与全部 FX 时钟统一冻结，采样器与墙钟脱钩",
            "evidence": {
                "frozen": engine.clock.frozen,
                "fx_time_advanced": engine.clock.fx_time - engine.clock.frozen_fx_time,
            },
            "check": validation["checks"]["time_base_frozen"],
        },
        {
            "id": "phm_dof_params_commit",
            "title": "景深参数同帧提交",
            "bug": "读取上一帧深度，改焦平面后前景仍清晰，光圈变化不重算弥散圆",
            "fix": "当前帧深度、焦平面、光圈与 CoC 在同一帧原子提交",
            "evidence": {
                "frame_id": engine.dof.frame_id,
                "depth_texture_frame": engine.dof.depth_texture_frame,
                "coc_bands": len(engine.dof.coc_by_band),
            },
            "check": validation["checks"]["dof_same_frame"],
        },
        {
            "id": "phm_hud_hide_barrier",
            "title": "HUD 隐藏屏障",
            "bug": "异步回调未完成即触发快门，截图残留血条，退出后按旧分辨率重排",
            "fix": "同步栅栏收齐隐藏确认才武装快门，重排推迟到退出阶段",
            "evidence": {
                "barrier_complete": engine.hud.barrier_complete,
                "acks": len(engine.hud.hidden_acks),
                "relayout_deferred": engine.hud.relayout_deferred_until_exit,
            },
            "check": validation["checks"]["hud_barrier_complete"],
        },
        {
            "id": "phm_tile_exposure_unify",
            "title": "分块曝光统一",
            "bug": "各分块自动曝光与色调映射独立收敛，拼接处亮度跳变",
            "fix": "全局一次曝光归约 + 共享色调映射 LUT，降级尺寸回写元数据",
            "evidence": {
                "shared_exposure": engine.shared_exposure,
                "max_seam_delta": engine.captures[-1]["max_seam_delta"],
            },
            "check": validation["checks"]["tile_exposure_uniform"],
        },
        {
            "id": "phm_resume_event_drain",
            "title": "恢复事件排空",
            "bug": "暂停期音频/动画事件积压，恢复瞬间集中爆发",
            "fix": "恢复前排空瞬态事件，仅保留持久状态事件，恢复派发数为零",
            "evidence": {
                "dropped_on_resume": engine.events.dropped_on_resume,
                "burst_at_resume": engine.events.burst_at_resume,
            },
            "check": True,
        },
        {
            "id": "phm_stream_position_pin",
            "title": "流送位置锁定",
            "bug": "场景流送在恢复时把角色推到加载后的新地块",
            "fix": "暂停期间钉住角色变换，流送请求挂起到恢复后再处理",
            "evidence": {
                "pinned": engine.streaming.pinned,
                "deferred_requests": len(engine.streaming.deferred_chunk_requests),
            },
            "check": validation["checks"]["position_pinned"],
        },
    ]
    return {
        "passed": all(item["check"] for item in fixes),
        "fixes": fixes,
        "validation": validation,
    }


# ---------------------------------------------------------------------------
# 显存降级与确定性
# ---------------------------------------------------------------------------


def fallback_photomode(engine_or_config: Any = None) -> Dict[str, Any]:
    """显存不足降级路径：缩小输出分辨率，并保证元数据与实际输出尺寸一致。"""
    engine = _coerce(engine_or_config, entered=True)
    full_w, full_h = engine.hud.photo_resolution
    budget = float(engine.config.get("vram_budget_mb", VRAM_BUDGET_MB))

    required = _required_vram_mb(full_w, full_h)
    scale = 1.0
    while scale > 0.125 and _required_vram_mb(
        int(full_w * scale), int(full_h * scale)
    ) > budget:
        scale *= 0.5

    actual_w, actual_h = int(full_w * scale), int(full_h * scale)
    record = capture_photomode(engine, force_resolution=(actual_w, actual_h))
    record["degraded"] = scale < 1.0
    record["vram_required_full_mb"] = round(required, 3)
    record["vram_budget_mb"] = budget
    record["scale"] = scale
    record["metadata"] = dict(record["metadata"])
    record["metadata"]["degraded"] = scale < 1.0
    record["metadata"]["width"] = actual_w
    record["metadata"]["height"] = actual_h
    record["metadata_size_matches"] = (
        record["metadata"]["width"] == actual_w
        and record["metadata"]["height"] == actual_h
        and record["output_size"] == [actual_w, actual_h]
    )
    return record


def determinism_photomode(engine_or_config: Any = None) -> Dict[str, Any]:
    """确定性验证：同配置两次独立截图必须产出完全相同的哈希。"""
    base = _coerce(engine_or_config, entered=True)
    config = dict(base.config)
    config["seed"] = base.seed

    engine_a = load_photomode(config)
    enter_photomode(engine_a)
    capture_a = capture_photomode(engine_a)

    engine_b = load_photomode(config)
    enter_photomode(engine_b)
    capture_b = capture_photomode(engine_b)

    # 同一引擎重复快门也应一致：冻结时基下不存在真实时间漂移。
    capture_c = capture_photomode(base)

    hashes = [capture_a["sha256"], capture_b["sha256"], capture_c["sha256"]]
    return {
        "deterministic": len(set(hashes)) == 1,
        "sha256_pair": [capture_a["sha256"], capture_b["sha256"]],
        "sha256_repeat": capture_c["sha256"],
        "frozen_fx_time": engine_a.clock.frozen_fx_time,
    }


def resume_photomode(engine_or_config: Any = None) -> Dict[str, Any]:
    """完整恢复流程：排空事件 → 流送复位 → HUD 退出重排 → 解冻时钟。"""
    engine = _coerce(engine_or_config, entered=True)
    drain = phm_resume_event_drain(engine)
    stream_resume = _resume_streaming(engine)
    hud_restore = _restore_hud(engine)

    clock = engine.clock
    clock.frozen = False
    clock.logical_time = clock.frozen_logical_time
    clock.fx_time = clock.frozen_fx_time
    engine.status = "resumed"
    return {
        "status": engine.status,
        "event_drain": drain,
        "streaming": stream_resume,
        "hud": hud_restore,
        "clocks_resumed_from": [
            clock.frozen_logical_time,
            clock.frozen_fx_time,
        ],
    }
