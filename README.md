# Text2MD code

代码归档：SP、JSON schema、API 调用、校验、计分、训练扩展和标注界面。仅保存源代码与必要的运行说明。

| 目录 | 入口与用途 |
| --- | --- |
| `pairwise/` | v11–v18 原始 SP/schema；`run.py` 执行 v12/v18 的 AB/BA 调用，v18 独立生成四组 rubrics。v13 是已停止分支，仅保留实现。 |
| `attribution/image_inventory_v19*` | 看双图列 strength/issue，再分别审查单个 MD 的责任；v19b 收紧 strength 门槛。 |
| `attribution/four_step_*` | MD 检查、JSON 检查、独立看图、合并归因；OpenAI 与 Vertex 适配。 |
| `attribution/two_step_md_multimodel` | Query+Image 找问题，然后 Query+MD 判断责任；OpenAI、Vertex、Bedrock 适配。 |
| `attribution/two_step_visible_vertex` | 独立终图检查，再用完整轨迹合并可见问题的阶段责任。 |
| `attribution/frozen_image_openai_attribution` | 固定已有第一步输出，替换归因模型；保留 issue 和全图评分。 |
| `attribution/one_step_and_full_chain` | 一步可见问题归因、一步全链路、固定首步后的全链路检查。 |
| `training/` | 档位 soft CE、0 分档、组内排序损失、packing、原生推理与指标。v2/v3 指训练代码版本。 |
| `annotation/` | 盲评界面、命名 session、服务端持久化、冲突检查和导出。 |
| `refinement/` | QPE 维度提取、MD merge、实时调用与 Batch 预算/重试控制。 |
| `viewers/` | 归因结果 UI、证据引用、高亮和图片框。 |

## 使用

这是按功能整理的工作代码快照，暂未统一成一个安装包。`SOURCE_FILES.json` 标明每个源文件的位置和校验和；复制来的源文件不改写。

1. 创建独立 Python 环境并安装 `requirements.txt`。训练扩展另需项目对应版本的 PyTorch、Megatron、ms-swift、Transformers。
2. 查看各模块入口的参数；有 `config.example.json` 时复制为 `config.json` 并填写自己的路径、样本数和模型设置。输入清单、原图和已有结果由使用方提供，不随仓库保存。
3. 运行前为当前输入和 prompts 重新生成代码要求的 SHA-256 字段；历史 runner 中的固定样本数断言需要与新数据集保持一致。不能把历史 config 或缓存与新请求混用。
4. OpenAI 凭证由外部环境文件提供；Vertex 使用 ADC；Bedrock/S3 使用已配置的 AWS profile。仓库不提供凭证。部分旧脚本保留了原 devbox 路径，部署前需改为目标环境。

启动调用脚本会产生 API 费用；预算常量和价格由部署者按当前供应商设置。优先复用 validators、scoring 和 schema；不要绕过输入哈希、引用或来源覆盖校验。

QPE 生成接口另需官方 `pe_core` 和 `vllm`。它们是外部依赖，不属于本次复制的自有接口代码。轻量测试中涉及原始数据的部分需先配置自己的 fixture；不携带人评或训练数据。
