# MotionMuse 幻奏 · FDU 智能系统设计

基于单目摄像头的虚拟视觉乐器：左手自然握持琴颈在 1～7 级选音区停留选音，右手拇指在拨弦区向下拨弦发声，支持和弦 / 旋律双模式与 12 调移调。

## 快速启动（Windows）

需要 Python 3.12，在仓库根目录运行：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1
.\start.cmd
```

打开 [本地演奏台](http://127.0.0.1:8765/)：
1. 首次使用点击「划定演奏区域」，让至少两枚分散的 ArUco 标记完整入镜，捕获冻结帧后依次框选选音区和拨弦区并保存。
2. 网页中的「停止服务」或运行 `.\scripts\stop.ps1` 可释放摄像头。
3. 下次加载已保存的板面标定：

```powershell
.\.venv\Scripts\python.exe app.py --board config/boards/custom_board.json
```

## 目录结构

| 位置 | 用途 |
| --- | --- |
| [app.py](app.py) · [start.cmd](start.cmd) | 主服务入口与 Windows 一键启动 |
| [motionmuse/](motionmuse/) | 核心包：`vision/`（手部、光流、ArUco、采集）、`instrument/`（标定、预设、几何、状态机）、`audio/`（乐理、发声）、`pipeline.py`、`recording.py`、`replay.py` |
| [web/](web/) | 离线浏览器演奏台与冻结帧标定界面 |
| [scripts/](scripts/) | 安装/启停脚本、模型校验与 ArUco 标记生成 |
| [tools/](tools/) | 录制回放、离线分析与 Jetson 环境预检 |
| [config/](config/) | 板面标定 `boards/` 与演奏预设 `presets/` |
| [models/](models/) · [vendor/](vendor/) | OpenCV Zoo 手部 ONNX 模型及推理包装 |
| [docs/](docs/README.md) | 使用手册、接口契约、音源扩展、Jetson 与开源署名 |
| [presentations/](presentations/README.md) | 课程汇报最终版 PPTX、PDF 与 LaTeX 源码 |
| [tests/](tests/) | 自动化单元测试与前端坐标/交互回归 |

本机录制、运行日志、测试照片和自录视频存放在被 Git 忽略的 `outputs/` 和 `record/` 目录中。
