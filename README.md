# ComfyUI-llama-cpp-T8

2026.04.06更新

支持gemma 4

模型：https://huggingface.co/nohurry/gemma-4-26B-A4B-it-heretic-GUFF/tree/main

B站：https://space.bilibili.com/385085361

youtube:https://www.youtube.com/@T8star-Aix

注意:gemma4需要至少llama-cpp-python依赖0.3.35版本

Cu128和Cu130的轮子：https://github.com/JamePeng/llama-cpp-python

## Installation  

#### Install the node:  
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/T8mars/ComfyUI-llama-cpp_T8.git
python -m pip install -r ComfyUI-llama-cpp_T8/requirements.txt
```

#### Download models:

**v1.3.2** preserves external `LLM` roots instead of replacing them on startup. Both the selector and loader use registered paths. Keep your existing folders or add this block to ComfyUI's `extra_model_paths.yaml`, substituting your own paths. Restart ComfyUI and refresh the browser. Select the matching mmproj in the same folder or under `clip_vision/`. No model copies or directory links are required.

```yaml
local_gguf:
    LLM: |
        /your/models/llm
        /your/models/qwen
    clip_vision: /your/models/vision
```

- The default `ComfyUI/models/LLM` folder and its subfolders still work.

	> If you need a VLM model to process image input, don't forget to download the `mmproj` weights.

## Credits  
- [llama-cpp-python](https://github.com/JamePeng/llama-cpp-python) @JamePeng  
- [ComfyUI-llama-cpp](https://github.com/kijai/ComfyUI-llama-cpp) @kijai  
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI) @comfyanonymous
