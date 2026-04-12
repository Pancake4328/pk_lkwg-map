# ==========================================
# 游戏地图跟点助手 - 全局配置文件
# ==========================================
# --- 1. 屏幕截图区域 (Minimap Region) ---
# 请根据你的显示器分辨率和游戏 UI 调整这些值
# 可以通过微信/QQ截图工具查看具体像素坐标
MINIMAP = {
    "top": 159,
    "left": 2091,
    "width": 182,
    "height": 184
}

# --- 2. 悬浮窗 UI 设置 ---
WINDOW_GEOMETRY = "400x400+1500+100"  # 悬浮窗宽x高+X坐标+Y坐标
VIEW_SIZE = 400                       # 悬浮窗内显示的地图视野大小

# --- 3. 地图文件路径 ---
LOGIC_MAP_PATH = "big_map.png"        # 用于特征提取的纯净底图
DISPLAY_MAP_PATH = "big_map-1.png"    # 用于显示的带标记 UI 图

# --- 4. 惯性导航设置 (防跟丢兜底) ---
MAX_LOST_FRAMES = 50                  # 最大容忍丢失帧数 (约 10 秒)

# ==========================================
# SIFT 传统视觉算法专属配置 (main_sift.py)
# ==========================================
SIFT_REFRESH_RATE = 50                # 刷新延迟 (毫秒)，50ms 约等于 20fps
SIFT_CLAHE_LIMIT = 3.0                # CLAHE 对比度增强极限 (用于榨取海水/草地纹理)
SIFT_MATCH_RATIO = 0.9                # Lowe's Ratio 阈值 (越大越容易匹配，但错判率越高)
SIFT_MIN_MATCH_COUNT = 5              # 判定成功所需的最低匹配点数
SIFT_RANSAC_THRESHOLD = 8.0           # 允许的空间误差阈值

# ==========================================
# LoFTR AI 深度学习算法专属配置 (main_ai.py)
# ==========================================
AI_REFRESH_RATE = 200                 # AI 推理耗时较高，建议 200ms (5fps)
AI_MIN_INFER_INTERVAL_MS = 250        # 最短推理间隔，过大会变卡顿感明显
AI_MAX_INFER_SIDE = 960               # AI 输入最大边长，过小会明显损伤定位精度
AI_CONFIDENCE_THRESHOLD = 0.25        # AI 置信度阈值 (越低越容易妥协)
AI_MIN_MATCH_COUNT = 6                # 判定成功所需的最低匹配点数
AI_RANSAC_THRESHOLD = 8.0             # 允许的空间误差阈值
AI_MAX_LOST_FRAMES = 3                # AI 模式下局部跟踪最多容忍丢失帧数
# 雷达扫描参数
AI_SCAN_SIZE = 1600                   # 全局搜索时的区块大小
AI_SCAN_STEP = 1400                   # 全局搜索的步长
AI_TRACK_RADIUS = 500                 # 局部追踪时，向外扩展的半径 (400即截取800x800)

# ==========================================
# 小地图箭头方向识别配置 (minimap_heading.py)
# ==========================================
MINIMAP_ARROW_TEMPLATE_DIR = "arrow_templates"  # 在该目录下放箭头模板图 (png/jpg/jpeg/bmp)
MINIMAP_ARROW_ROI_RATIO = 0.33                  # 中心ROI占小地图边长比例
MINIMAP_ARROW_MATCH_STEP_DEG = 10               # 模板旋转步长 (角度)
MINIMAP_ARROW_MATCH_THRESHOLD = 0.35            # 模板匹配最低分数阈值 (TM_CCOEFF_NORMED)
