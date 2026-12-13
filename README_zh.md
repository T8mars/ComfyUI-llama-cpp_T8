# ComfyUI-llama-cpp
在 ComfyUI 中基于 llama.cpp 框架原生运行 LLM & VLM 模型。  
**[[📃English](./README.md)]**   

## 预览
![](./img/preview.jpg) 

## 安装步骤

#### 安装节点:
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/T8mars/ComfyUI-llama-cpp_T8.git
python -m pip install -r ComfyUI-llama-cpp_T8/requirements.txt
```

### 模型路径:

**v1.3.2** 修复了启动时覆盖外部 `LLM` 目录的问题，下拉列表与实际加载均使用已注册的目录。保留现有模型目录即可，或把下面的示例改成实际路径后加入 ComfyUI 根目录的 `extra_model_paths.yaml`。重启 ComfyUI 并刷新页面，选择与主模型配套的 mmproj，可与主模型同放，也可从 `clip_vision/` 下选择。无需复制权重或创建目录链接。

```yaml
local_gguf:
    LLM: |
        /your/models/llm
        /your/models/qwen
    clip_vision: /your/models/vision
```

- 默认的 `ComfyUI/models/LLM` 目录及子目录仍可使用。

	> 在使用VLM模型进行图像推理之前, 请确保已经下载并选择了主模型对应的`mmproj`权重文件.

## 致谢
- [llama-cpp-python](https://github.com/JamePeng/llama-cpp-python) @JamePeng  
- [ComfyUI-llama-cpp](https://github.com/kijai/ComfyUI-llama-cpp) @kijai
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI) @comfyanonymous
