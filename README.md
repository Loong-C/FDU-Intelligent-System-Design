# MotionMuse 幻奏 · FDU 智能系统设计

用摄像头演奏七级和弦或旋律。左手食指在琴颈的选音格停留约 100 毫秒，右手拇指向下穿过拨弦区中线发声。左手偶尔被琴颈遮住时，已选音会保持。向上回拨为下一次下拨做准备。

## 在 Windows 上启动

安装 Python 3.12，在仓库根目录运行：

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
.\start.cmd
```

首次使用，在演奏台点击「划定演奏区域」，让至少两枚分散的标记完整入镜。捕获画面，依次框选选音区和拨弦区，预览后保存。网页中的「停止服务」会释放摄像头。[演奏台](http://127.0.0.1:8765/) · [标定与演奏手册](docs/guide.md)

要重新加载保存的板面，在仓库根目录运行以下命令。把文件名换成标定时保存的名称。

```powershell
.\.venv\Scripts\python.exe app.py --board config/boards/custom_board.json
```

## 仓库入口

| 用途 | 位置 |
| --- | --- |
| 服务入口与演奏逻辑 | [app.py](app.py) · [感知流程](pipeline.py) · [选音与拨弦](instrument_logic.py) |
| 演奏台、板面与预设 | [web/](web/) · [config/](config/) |
| 安装、调参、录制、离线回放与设备排查 | [使用手册](docs/guide.md) |
| 接口、验证结果与历史资料 | [文档索引](docs/README.md) · [拨弦漏音验证](docs/generalized/STRUM_VALIDATION.md) |
| 测试与实验工具 | [tests/](tests/) · [tools/](tools/) |
| 课程汇报 PDF、PPTX 和 LaTeX 源码 | [汇报资料](presentations/README.md) |

本机录制、运行日志和测试照片保存在 `outputs/`。依赖与代码来源见[集成记录](docs/integration/BASELINE.md)，音源说明见[音频资源](assets/audio/README.md)。
