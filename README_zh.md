# ComfyUI-llama-cpp_T8

[English](README.md) · [下载最新版](https://github.com/T8mars/ComfyUI-llama-cpp_T8/releases/latest) · [Qwen4 模型](https://huggingface.co/t8star/Qwen4-35B-Uncensor-Comfy)

在 ComfyUI 本地运行 GGUF 文本和视觉模型。**[v1.5.0](https://github.com/T8mars/ComfyUI-llama-cpp_T8/releases/tag/v1.5.0)** **BBoxes to SEGS** 和 **BBoxes to MASK** 现在可以直接接原图批次，某帧没有目标也不会导致后续帧错位。不同工作流 ID 的对话历史互相隔离，模型列表会过滤已失效的文件。

v1.4.0 为 `Llama-cpp Model Loader` 增加 Qwen4 原生模板和同目录投影器自动选择，修复外部目录被其他插件覆盖后模型消失、工作流切换时可能沿用旧模型的问题。原来的节点 ID、七个加载参数的顺序和默认选项不变。

## 安装或更新

请使用 **ComfyUI 实际运行的 Python**。新安装时，在 ComfyUI 根目录运行：

```bash
git clone https://github.com/T8mars/ComfyUI-llama-cpp_T8.git custom_nodes/ComfyUI-llama-cpp_T8
cd custom_nodes/ComfyUI-llama-cpp_T8
python -m pip install -r requirements.txt
```

已有仓库可在插件目录执行 `git pull --ff-only` 后更新上面的依赖。**另需安装 llama-cpp-python**。从 [JamePeng Releases](https://github.com/JamePeng/llama-cpp-python/releases) 选择与操作系统、Python 和 CUDA 或 Metal 匹配的构建。用 `python -m pip install "实际的.whl路径"` 安装；已有兼容版本无需重装。

- Qwen4 需要支持 `qwen4exp` 和原生 `mmproj_path` 的构建。本机实测 `0.4.10+cu130`；不能仅凭版本号判断兼容性。检查：`python -c "import llama_cpp as l,inspect;print(l.__version__, 'mmproj_path' in inspect.signature(l.Llama).parameters)"`。
- 从 v1.4.0 开始，`requirements.txt` 只安装通用依赖，避免更新节点时覆盖已安装的推理引擎。旧版 0.3.30 安装清单保留在 `requirements-legacy.txt`，**不要用于 Qwen4 或 Gemma 4**。
- 完整重启 ComfyUI，浏览器按 **Ctrl + F5**。本仓库是 T8 分支，请核对下载地址，不要与上游版本混装。

## Qwen4：从哪里选模型？

1. 添加 **Llama-cpp Model Loader**。顶部前三项依次为 `model`、`mmproj`、`chat_handler`，不需要在节点底部展开。选择主模型，`chat_handler` 选 **Qwen4**，不要套用 Qwen3 模板。使用模型内置模板，默认关闭思考。
2. 纯文本时 `mmproj` 选 **None**。需要读图时，若主模型同目录只有一个配套的 `mmproj*.gguf`，可选 **AUTO**。没有或有多个时必须手选；AUTO 不验证模型兼容性，建议每套放一个独立文件夹。
3. 将加载器的 `llama_model` 连到 **Llama-cpp Instruct**。预设选 `Empty - Nothing`，在 `system_prompt` 填系统提示词，`custom_prompt` 填用户指令。将 `output` 接到 **Preview as Text**。图片接 `images`；视频模式接图像帧批次，并按 `max_frames` 抽帧，不处理音频。
4. `vram_limit` 的 `-1` 不设上限，**Qwen4 的 0 表示 CPU**，正数按 GB 估算卸载层数，不保证严格限额。先用 `n_ctx=4096` 做短输入验证，再按内存和输入长度调整。显存紧张时可开启 `force_offload`。

| 主模型 | 配套视觉投影器 |
| --- | --- |
| `Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf` | `mmproj-Qwen4-35B-A3B-BF16.gguf` |
| `Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf` | `mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf` |

实测：在 ComfyUI 画布重开工作流后执行，Qwen4 通过 AUTO 加载同目录投影器，识别红色测试图，预览输出 red。

![Qwen4 · ComfyUI · AUTO · Preview as Text](docs/qwen4-vision.png)

## 目录与排错

主模型放在 `ComfyUI/models/LLM/` 或其子目录。投影器可以同放，也可以放在 `ComfyUI/models/clip_vision/` 并在下拉框手动选择 `clip_vision/...`。已有外部目录可以直接保留，在 ComfyUI 根目录 `extra_model_paths.yaml` 注册，例如：

```yaml
local_gguf:
    LLM: |
        D:/models/LLM
        F:/models/Qwen4
    clip_vision: D:/models/vision
```

把示例换成真实路径。节点优先使用当前注册目录，目录被其他插件重置时会回查启动配置（含 `--extra-model-paths-config`），不会改写其他插件的目录。若同名文件冲突，请放到不同子目录。配置变更后重启 ComfyUI，无需复制权重。

本节点负责模型加载与对话；如需 MiniMax H3 等专用提示词增强，请另见 [T8 Prompt Enhancer](https://github.com/T8mars/comfyui-minimax-h3-prompt-enhancer-T8)。

## 对话与批处理

- 对话按 ComfyUI 工作流 ID 和 `state_uid` 区分。不同工作流即使节点编号相同也不会共用历史；同一工作流内可手动填写相同的 `state_uid` 接续对话。清理节点的 `-1` 只清理当前工作流。未提供 `extra_pnginfo.workflow.id` 的客户端仍共用旧的编号空间，请使用不同的会话编号。
- 选择 `Creative - Refine & Expand Prompt` 时，将要扩写的原文填在 `custom_prompt`，节点会同时发送扩写要求与原文。普通预设仍允许自定义文字覆盖。
- `JSON to BBoxes` 每帧输出一组框和一张 RGB 预览。每帧都需要一条 JSON 数组，没有目标时用 `[]` 占位。同尺寸预览可用列表转批次节点合并。
- 将 `bboxes` 接入 **BBoxes to SEGS** 或 **BBoxes to MASK**，`image` 直接接**原图批次**或按帧排列的原图列表。需要无框裁剪时不要接已画框的预览。单组框可复用于全部帧，单张图可对应多组框；两侧都多于一项时数量必须一致。空框组输出空 SEGS 或全零遮罩，不会让后面的帧错位。
- 多轮对话打开 `save_states`。`force_offload` 只卸载权重，同一模型和同一会话可继续使用文本历史，不保留旧图片。切换模型、投影器或系统提示词会重新开始对话。需要忘记历史时，用 **Llama-cpp Clean States** 清理 `state_uid`（`-1` 清理当前工作流）。
- `one by one` 逐张处理原图；`images` 合并输入；`video` 从图像批次按顺序抽取不超过 `max_frames` 帧。后两种模式的 `max_size` 也适用于单张图。
- **Parse JSON** 支持 `rows.0.score` 这样的字段路径，空路径返回完整数据。多图检测时，使用 `one by one` 的 `output_list` 接 **JSON to BBoxes**，每张图提供一个 JSON 数组。**BBoxes to BBox** 先按 `image_index` 选图，再按 `bbox_index` 选框；`999` 取该图所有框。

## 更多资源与致谢

[Gemma 4 模型](https://huggingface.co/nohurry/gemma-4-26B-A4B-it-heretic-GUFF/tree/main) · [B 站](https://space.bilibili.com/385085361) · [YouTube](https://www.youtube.com/@T8star-Aix)

感谢 [上游项目](https://github.com/lihaoyun6/ComfyUI-llama-cpp_vlm)、[JamePeng](https://github.com/JamePeng/llama-cpp-python)、[kijai](https://github.com/kijai/ComfyUI-llama-cpp) 和 [ComfyUI](https://github.com/Comfy-Org/ComfyUI)。
