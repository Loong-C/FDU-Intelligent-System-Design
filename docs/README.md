# 项目文档

| 想了解的内容 | 文档 |
| --- | --- |
| 安装、标定、演奏、录制和回放 | [使用手册](guide.md) |
| 当前数据包、坐标、状态及配置 | [Schema 3 接口](generalized/API.md) |
| 漏音原因、实录对照和验证范围 | [拨弦验证](generalized/STRUM_VALIDATION.md) |
| 板面定位、标定与合成实验 | [定位测试报告](generalized/TEST_REPORT.md) · [基准数据](generalized/tracking_benchmark.json) |
| 七级选音、旋律及和弦 | [双模式测试报告](SEVEN_MODE_TEST_REPORT.md) |
| 音色实现与扩展 | [音源说明](SOUND_SOURCES.md) |
| Jetson 环境 | [部署说明](integration/JETSON.md) |

早期版本的接口与测量记录保存在 [integration/](integration/) 中。其中的 [Schema 2 接口](integration/API.md) 对应兼容客户端。代码来源和归属见[集成基线](integration/BASELINE.md)和[通用板面基线](generalized/BASELINE.md)。
