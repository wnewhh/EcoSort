# EcoSort 云端视觉扩展

在现有 EcoSort 环境中运行 `bash scripts/deepseek.sh`。脚本隐藏读取官方 DeepSeek API Key，或复用已配置的 DEEPSEEK_API_KEY。不要写入代码、截图或提交密钥。网页仅监听 127.0.0.1，请使用原 SSH 隧道，避免公开共享额度。启动无需 Qwen 环境和权重。用 Ctrl+C 结束服务。

- 单物品选择 DeepSeek + EfficientNet-B0。选择图片或手动拍照后，点击云端识别，向官方接口发送压缩后的照片。原有通过验证阈值且语义一致的分支保留。若最高分 ≥70%、领先第二名 ≥50 个百分点，可在语义一致或云端明确确认废弃物但词表未覆盖时直判。类别冲突、主体和投放条件不明仍拒识；有害垃圾不接受词表未覆盖的直判。此为网页单物品模式规则，不改变课程评估协议。
- 多物品选择 YOLO11n 增强版 + DeepSeek。按检测分数取最多六张局部裁剪图，一次提交，按编号对应。检测漏掉的物品不进入复核。低分、冲突、未知或条件不明确时拒识。
- 云端模式关闭定时采样。避开人脸、个人文件、药品处方等敏感信息。普通本地选项不会向 DeepSeek 发送图片。云端出错不自动重试。
- 本地依赖沿用原网页环境，单物品需要 EfficientNet-B0 正式权重与验证预测，多物品需要增强版 best.pt。原 CLIP 权重存在时继续启用本地复核。

## 课程实验记录

按[官方视觉接口](https://api-docs.deepseek.com/guides/vision/)使用 deepseek-flash，通过 Chat Completions 发送 JPEG 数据及文本，仅使用返回的物品、可见依据和词条。投放类别由 configs/qwen_rules.json 映射。分类或检测分数来自本地模型，云端未提供校准概率。结果 JSON 中 api 字段记录返回模型名、请求图片数、请求耗时和服务返回的 Token 计数。按[实际时段单价](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)对缓存命中输入、未命中输入和输出分别计费，最终以平台账单为准。独立记录端到端耗时，勿将 API 往返时间等同于 GPU 推理时间。复核可能降低覆盖率，须用新场景评价。
