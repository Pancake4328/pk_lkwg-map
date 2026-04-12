# 程序完整分析文档

## 1. 项目目标与功能定位

这是一个**游戏小地图实时定位系统**，核心目标是：

- 实时截取游戏内小地图；
- 将小地图匹配到整张世界大地图；
- 在独立悬浮窗中展示当前玩家位置。

项目提供两套定位引擎：

- `main_sift.py`：传统视觉方案（SIFT + FLANN + RANSAC），偏性能；
- `main_ai.py`：深度学习方案（LoFTR），偏鲁棒性。

同时采用“**逻辑图/显示图分离**”设计：

- 逻辑图：用于特征匹配，尽量干净；
- 显示图：用于可视化，可带标记与装饰。

---

## 2. 代码结构与职责

### `config.py`（全局配置中心）

统一管理：

- 截图区域 `MINIMAP`；
- 悬浮窗尺寸与位置 `WINDOW_GEOMETRY`、`VIEW_SIZE`；
- 地图路径 `LOGIC_MAP_PATH`、`DISPLAY_MAP_PATH`；
- SIFT 参数、AI 参数、丢失容忍参数等。

这是全项目最重要的“调参入口”。

### `main_sift.py`（SIFT 实时定位主程序）

职责：

1. 启动 Tk 悬浮窗与截图；
2. 预处理逻辑大图（灰度 + CLAHE）并一次性提取全局 SIFT 特征；
3. 每帧对小地图提取 SIFT 特征并做匹配；
4. 通过单应矩阵估计玩家中心点；
5. 定位失败时启用“惯性保位”；
6. 渲染红点（精确）或黄点（惯性）到显示图裁剪区域。

### `main_ai.py`（LoFTR 实时定位主程序）

职责：

1. 加载 LoFTR 预训练模型；
2. 每帧将小地图与候选大图区域送入 LoFTR；
3. 置信度筛选 + RANSAC 求单应；
4. 使用双状态机（全局扫描 / 局部跟踪）控制搜索范围；
5. 完全丢失后重启全图雷达扫描。

### `download_map.py`（瓦片下载与拼接）

从固定 URL 模板下载瓦片，按 `(x, y)` 网格拼接为整图，输出 `test_map_z12.png`。

### `draw_markers.py`（离线标注渲染）

读取大图后，根据 `points_data` 中点位与 `markType`：

- 坐标换算到像素；
- 尝试加载 `img/{markType}.png` 图标；
- 缩放、调透明度后贴图；
- 无图标则用红点兜底；
- 输出 `map_with_markers.png`。

### `point.json`（当前仓库版本）

该文件并非纯 JSON，而是**网页 HTML 内容**，其中内嵌了 `mapPointData` 片段（`201:[...],202:[...]...`）。  
项目主流程并未直接解析此文件。

### `pytorch.py`

用于快速检查 PyTorch / CUDA 可用性。

---

## 3. 端到端工作流

## 3.1 地图准备（离线）

1. 运行 `download_map.py` 拉取瓦片并拼接大图；
2. 运行 `draw_markers.py` 生成带标记展示图；
3. 准备两张同尺寸地图：
   - `big_map.png`（逻辑图）
   - `big_map-1.png`（显示图）

## 3.2 实时定位（在线）

1. 按 `config.MINIMAP` 截取游戏小地图；
2. 匹配到逻辑大图坐标；
3. 以该坐标为中心裁剪显示图；
4. 在悬浮窗持续刷新显示。

---

## 4. 核心算法分析

## 4.1 SIFT 模式（`main_sift.py`）

关键步骤：

1. 对逻辑图和小地图做 CLAHE 增强，提升弱纹理区域特征；
2. 小地图描述子与全图描述子做 FLANN `knnMatch(k=2)`；
3. Lowe Ratio (`SIFT_MATCH_RATIO`) 过滤伪匹配；
4. 满足最小匹配点数后，`findHomography(..., RANSAC, SIFT_RANSAC_THRESHOLD)`；
5. 将小地图中心点透视到大图，得到玩家坐标。

优点：

- CPU 可跑，吞吐高；
- 初始化后每帧延迟低。

短板：

- 大面积纯色、遮挡、UI 扰动下容易退化；
- 对参数敏感。

## 4.2 AI 模式（`main_ai.py`）

关键步骤：

1. LoFTR 直接做密集特征对应；
2. 置信度阈值过滤；
3. RANSAC 求单应；
4. 使用状态机降低计算量。

状态机：

- `GLOBAL_SCAN`：按网格块扫描全图（`AI_SCAN_SIZE` + `AI_SCAN_STEP`）；
- `LOCAL_TRACK`：围绕上次位置半径搜索（`AI_TRACK_RADIUS`）；
- 连续丢失超过阈值后回到 `GLOBAL_SCAN`。

优点：

- 抗遮挡、抗缩放能力强；
- 弱纹理场景稳定。

短板：

- 依赖 PyTorch 与算力；
- 帧率明显低于 SIFT（默认 5 FPS）。

---

## 5. 配置项影响说明（重点）

### 截图与 UI

- `MINIMAP`：必须精确对齐游戏小地图区域；
- `WINDOW_GEOMETRY`：悬浮窗位置和尺寸；
- `VIEW_SIZE`：显示视野边长，影响视觉上下文与渲染成本。

### SIFT 调参

- `SIFT_MATCH_RATIO`：越大越宽松，误匹配风险上升；
- `SIFT_MIN_MATCH_COUNT`：越大越稳，但越难触发定位；
- `SIFT_RANSAC_THRESHOLD`：越大越容忍误差，可能引入漂移。

### AI 调参

- `AI_CONFIDENCE_THRESHOLD`：越低越“愿意相信”弱匹配；
- `AI_MIN_MATCH_COUNT`：控制单应估计稳定性；
- `AI_SCAN_SIZE / AI_SCAN_STEP`：决定全图扫描速度与漏检概率；
- `AI_TRACK_RADIUS`：局部搜索范围，过小易丢，过大变慢。

---

## 6. 数据与坐标体系

`draw_markers.py` 的核心换算为：

- `scaled_lng = lng * SCALE`
- `scaled_lat = lat * SCALE`
- `pixel_x = scaled_lng - (X_MIN * TILE_SIZE)`
- `pixel_y = scaled_lat - (Y_MIN * TILE_SIZE)`

其中 `SCALE = 2 ** (MAP_ZOOM - JSON_ZOOM)`，用于不同缩放层级坐标对齐。

---

## 7. 当前实现中的关键观察

1. `point.json` 当前是 HTML 抓取结果，不是可直接 `json.load` 的标准 JSON。
2. `draw_markers.py` 内嵌了超大 `points_data` 常量，维护成本高。
3. `main_ai.py` 中 `max_lost_frames = 3` 是硬编码，未走配置中心。
4. `main_ai.py` 关闭了 SSL 证书校验（`ssl._create_unverified_context`），有安全风险。
5. `README.md` 内容不完整，安装与运行说明中断。

---

## 8. 性能与稳定性评估

### SIFT 模式

- 启动慢（全图特征提取一次性开销）；
- 稳定后实时性最好；
- 对弱纹理和界面遮挡敏感。

### AI 模式

- 启动加载模型慢；
- 单帧推理重，刷新率低；
- 全局扫描可恢复跟踪，但大图下恢复时间受参数影响明显。

---

## 9. 建议优化路线（按优先级）

1. **修复数据源链路**：将 `point.json` 清洗为标准 JSON，再由脚本自动读取。
2. **去硬编码**：把 `main_ai.py` 的丢失阈值等参数移入 `config.py`。
3. **完善文档**：补全 README 的安装、地图准备、运行步骤与故障排查。
4. **增强稳健性**：增加配置合法性检查（地图文件、尺寸、截图区域）。
5. **可维护性改造**：将 `draw_markers.py` 的大数据拆到独立数据文件。
6. **安全改造**：恢复 SSL 校验，并在必要时通过可控开关禁用。

---

## 10. 快速上手（当前代码对应）

```bash
pip install -r requirements.txt
python download_map.py
python draw_markers.py
python main_sift.py
# 或
python main_ai.py
```

如果定位漂移，优先检查：

1. `config.MINIMAP` 是否准确；
2. `big_map.png` 与 `big_map-1.png` 尺寸是否一致；
3. 参数阈值是否与当前地图风格匹配。

---

## 11. 结论

这个项目已经具备“可用的实时定位主链路”，架构思路正确：  
**离线地图构建 + 在线视觉定位 + 双引擎容错**。

当前主要短板不在算法方向，而在工程化：数据源标准化、配置一致性、文档完整性与安全细节。  
把这些补齐后，整体可达到较高可维护性与可复用性。

