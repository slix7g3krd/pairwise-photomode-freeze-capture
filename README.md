# pairwise-photomode-freeze-capture

## 领域

游戏、图形与多媒体

## 主题

游戏拍照模式的暂停时基与离屏截图

## 说明

拍照时基冻结、景深参数同帧提交、HUD 隐藏屏障。

初始状态下 `game/photomode.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
