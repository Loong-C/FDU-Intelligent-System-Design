# 代码来源与署名

本项目整合了课程组内两条开发基线与 OpenCV Zoo 开源模型：

- **基线 A（主工程与手部推理管线）**：Loong-C/FDU-Intelligent-System-Design（原始 ONNX 模型、OpenCV Zoo 包装类、服务入口与脚本框架）。
- **基线 B（ArUco 乐器板面概念与交互设计）**：SMF-an/MotionMuse 及原仓库贡献者（`DICT_4X4_50` 标记布局、四和弦/扫弦交互概念与薄荷绿/琥珀色演奏台视觉语言）。审阅基线时原仓库未声明公开 LICENSE，相关改编仅限课程组内使用，**对外重新发布前需经原成员确认授权**。
- **OpenCV Zoo 手部模型（Apache-2.0）**：`vendor/opencv_zoo_runtime/` 固定自 `opencv/opencv_zoo` 提交 `47534e27c9851bb1128ccc0102f1145e27f23f98`，保留原 `LICENSE` 与 `UPSTREAM.md`。模型 SHA-256：
  - `models/palm_detection_mediapipe_2023feb.onnx`: `78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c`
  - `models/handpose_estimation_mediapipe_2023feb.onnx`: `db0898ae717b76b075d9bf563af315b29562e11f8df5027a1ef07b02bef6d81c`
- **音频测试音色**：`motionmuse/audio/audio_engine.py` 使用原创数学加法合成生成测试波形，不含第三方采样录音。
