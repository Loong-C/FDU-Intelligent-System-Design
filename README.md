# MotionMuse 幻奏 · FDU 智能系统设计

基于单目摄像头的虚拟视觉乐器：左手自然握持琴颈在 1～7 级选音区停留选音，右手拇指在拨弦区向下拨弦发声，支持和弦 / 旋律双模式与 12 调移调。

## 快速启动（Windows）

需要 Python 3.12，在仓库根目录运行：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1
.\start.cmd
```

需要 Python 3.12（PATH 或 py 启动器登记）。setup 仅在项目 `.venv` 安装依赖并验证两份 ONNX SHA-256。PC 固定 OpenCV 4.12.0.88 / NumPy 2.2.6；此 wheel 已有 ArUco，不再安装 contrib。音频新增 sounddevice 0.5.3。

打开 [本地演奏台](http://127.0.0.1:8765/)。默认镜像、640×480，优先 C270，Windows 依次尝试 DSHOW/MSMF。虚拟相机会参与枚举，应选择实际设备。

镜像只改变画面朝向。左右手标签按使用者实际身体区分：左手绿色、选择和弦；右手橙色、负责扫弦。当前 OpenCV Zoo ONNX 模型在镜像推理后会校正左右手标签，关闭镜像也保持相同角色。

```powershell
.\.venv\Scripts\python.exe app.py --list-cameras
.\.venv\Scripts\python.exe app.py --camera 0 --backend msmf
.\.venv\Scripts\python.exe app.py --no-mirror
```

`start.cmd` 调用 `scripts/start.ps1` 在后台启动并打开浏览器。关闭网页不会停服务；点击“停止服务”、Ctrl+C（前台）或执行 `powershell -ExecutionPolicy Bypass -File .\scripts\stop.ps1` 释放设备。日志：`outputs/server.stderr.log`。

## 打印和演奏

### 简约演奏界面与乐谱窗口

主界面保持左上实时画面、左下连续指板式七级选音栏、右侧乐谱窗口的三个分区。背景为加深的米白色与深红色五线谱，五线谱以黄金对数螺旋安排走向；无需在线字体、前端框架或额外安装包。

- 点击左下角半透明的 **♮** 小按钮展开模式菜单，选择 **和弦 · C Dm** 或 **单音 · Do Re**，也可切换大调主音。再次点击、点击外部或按 Escape 收起；键盘 Tab 和触摸都可操作。
- 和弦模式显示 C / Dm / Em / F / G / Am / Bdim（随调性改变）；单音模式显示 Do / Re / Mi / Fa / Sol / La / Si，采用**首调唱名**，例如 D 大调的 Do 发 D4。悬停可查看实际音名。两种模式都通过左手选音、右手向下拨弦发声；选音栏是识别状态显示，不是点击发声的虚拟琴键。
- 右侧点击 **导入乐谱** 选择 PNG、JPEG 或 WebP 图片，可放大、缩小、适应窗口、滚动查看及移除。不生成或识别乐谱，不自动跟谱。每次显示一张，重新导入可替换；单文件最多 20 MB、2400 万像素。暂不支持 PDF。
- 乐谱只在当前浏览器页面内显示，不上传服务器或写入录制；刷新页面后需重新导入。模式切换及摄像头状态变化不会清除乐谱。
- 标定、数据录制、音频状态和调试入口在左上 **设备与标定** 窗口。右侧仅用于乐谱展示，未导入时内容区留白。

音源沿用本地 `SynthSoundBank` 预生成合成音色（和弦为三和弦，单音为一个音高），不是采样音库，也不是无声的 mock。正常启动使用 sounddevice 输出；如果设备初始化失败，主界面会报告错误。

Windows 沿用 `start.cmd`。Jetson 在已配置好的 Python 环境中运行 `python3 app.py --audio sounddevice`，浏览器打开 `http://127.0.0.1:8765/`；已有标定可追加 `--board config/boards/你的板面.json`。无摄像头预览用 `python app.py --demo --audio mock`（无声音），需要听合成音则用 `python app.py --demo --audio sounddevice`。Jetson 环境准备见 [部署指南](docs/JETSON.md)。

乐谱界面支持单音显示、图片导入/缩放/适应/移除及标定弹窗。Jetson 实机、物理触摸屏和扬声器听感仍需现场验收。

```powershell
node --test tests/frontend_performance.cjs
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### 和弦 / 旋律与移调

演奏控制台可切换 **和弦 / 旋律** 并选择 **大调主音**。默认和弦模式、C 大调；刷新网页保留服务当前设置，重启服务恢复默认。标定期间不能切换。

| 级数 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| C 调和弦 | C | Dm | Em | F | G | Am | Bdim |
| C 调旋律 | C4 | D4 | E4 | F4 | G4 | A4 | B4 |

两种模式都用左手四指远端指关节中心停留约 100 ms 选音，右手每扫一次发声；旋律模式也需要右手。移调时整组七音同步平移，例如 D 调为 D4～C♯5，不折回原八度。和弦采用第三八度主音起始的根位三和弦。每次声音约 0.9 秒，允许余音重叠。

**如何选音和拨弦：** 左手四指自然握持琴颈，将 `SELECT` 圆圈移入任一填色区间并驻留即可选音，不需要压在分隔线上；选中后整块高亮。右手大拇指尖的 `STRUM` 圆圈从拨弦中线上方拨到下方触发一次；向上只复位，不发声，也不占用下拨冷却。真人服务默认 `downstroke_only=true`，需要双向发声可通过 interaction 配置设为 false。仅把手放进拨弦框、沿线移动或在同一侧移动不会触发。默认中线两侧各有 5% 的缓冲带，连续两次发声至少相隔 180 ms。

手部模型漏识别时，真人服务会用相邻图像的光流继续追踪最多 180 ms，并检查前后向匹配、可追踪节点数量及位移。大拇指、食指和手腕必须仍有视觉支持；模型恢复后立即使用模型结果。界面标注“短时视觉跟踪”。完全遮住手且没有有效图像轨迹时，仍可在恢复识别后按短时丢手规则补判。

快扫使用相邻检测帧之间的指尖路径：即使两帧分别位于框的上方和下方，只要落在框周围的追踪范围内、路径穿过框内中线且速度合理，也能触发。绕过中线端点、手部身份变化、定位丢失和过期画面不会串接成一次扫弦。控制台的“拨弦判定”显示等待跨线、未识别到右手、左手尚未选定、动作过慢等原因。板面需保持 VALID，左手需保持有效选音；缺失后要重新驻留并从中线一侧开始。

切换模式或调性会清除待播旧事件、淡出已有声音，并要求重新驻留选音和观察扫弦一侧。历史事件保留触发时的调性和音高，不会随新设置改名。

预设只保存几何；模式与调性是服务设置。新录制同步保存设置切换，历史四和弦录制按原语义回放。更真实音源的后续路线见 [音源扩展](docs/SOUND_SOURCES.md)。

### 自由贴标与一次性标定（新版）

```powershell
.\.venv\Scripts\python.exe scripts/generate_markers.py --ids 4 5 6 7 8 9
.\.venv\Scripts\python.exe app.py
```

1. 打印 `outputs/markers/` 中的标记，保持白边、不镜像。把不同 ID 分散贴在同一刚性平面上；位置、旋转和板子外轮廓可自由选择。默认字典 `DICT_4X4_50` 支持 0–49；配置与测试覆盖 1–12 枚，单枚只能降级显示。建议至少 3 枚、实际布置 4–6 枚以增加遮挡余量。
2. 打开 [本地演奏台](http://127.0.0.1:8765/)，点击 **划定演奏区域 → 捕获**。至少两枚分散、清晰、完整的标记应同时可见。画面冻结，演奏暂停。
3. 在同一刚性板面上分别拖出 **选音区** 和 **拨弦区**，位置和大小独立选择，无需再选外层板面矩形。也可切换为“依次点选四角”，按画面中的 **左上 → 右上 → 右下 → 左下** 点选，并拖动已有角点贴合倾斜板面。镜像显示时直接按看到的位置操作。两个区域须为不重叠的有效凸四边形，不能随两个物体独立移动。
4. 选音区沿第一、第二角点方向自动分成 1～7 七格；拨弦区生成横向中线，从所选区域上半部跨向下半部为 down。可撤销、重选当前区域或重新捕获。可以使用捕获时建议的可用名称，也可以自定义含英文、数字、下划线或连字符的名称。点击 **预览**检查区域，然后 **确认保存并启用**。例如同时保存 `config/boards/custom_board.json` 和 `config/presets/custom_board.json`，相同名称不会覆盖。取消不改变当前板面和区域。冻结会话 10 分钟过期，过期后自动退出演奏暂停。
5. 保存后，该板面成为本机默认板面；重启服务会自动加载它及关联的区域预设。请一起保留 `boards/`、同级 `presets/` 下的两个文件，以及 `boards/.default_board.json`。若要临时使用另一块板面，可显式指定：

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
