"""Native Qwen4-exp, using the template shipped inside the selected GGUF."""
import inspect
import re


def load(llama, model_path, projector, config, layers):
    import llama_cpp

    params = inspect.signature(llama).parameters
    version = re.match(r"(\d+)\.(\d+)\.(\d+)", getattr(llama_cpp, "__version__", ""))
    if (not version or tuple(map(int, version.groups())) < (0, 4, 10)
            or not {"mmproj_path", "chat_handler_kwargs"} <= params.keys()):
        raise RuntimeError("Qwen4 needs a qwen4exp-capable llama-cpp-python build with native "
                           "mmproj_path (tested: JamePeng 0.4.10). See the T8 README.")
    options = dict(n_ctx=config["n_ctx"], n_gpu_layers=layers, verbose=False)
    if layers == 0:
        options["offload_kqv"] = False
    if projector:
        vision = dict(verbose=False, use_gpu=layers != 0, extra_template_arguments={
            "enable_thinking": False, "preserve_thinking": False, "reasoning_effort": "off",
        })
        for key in ("image_min_tokens", "image_max_tokens"):
            if config[key] > 0:
                vision[key] = config[key]
        options.update(mmproj_path=projector, chat_handler_kwargs=vision)
    llm = llama(model_path, **options)
    try:
        if llm.metadata.get("general.architecture") != "qwen4exp":
            raise ValueError("Qwen4 requires a qwen4exp GGUF. Check model and chat_handler.")
        template = llm.metadata.get("tokenizer.chat_template")
        if not isinstance(template, str) or not template.strip():
            raise ValueError("The Qwen4 GGUF must include tokenizer.chat_template.")
        if projector:
            if not hasattr(llm.chat_handler, "extra_template_arguments"):
                raise RuntimeError("Native Qwen4 vision handler unavailable in this build.")
        else:
            from llama_cpp.llama_chat_format import Jinja2ChatFormatter
            def special(token):
                return llm.detokenize([token], special=True).decode("utf-8") if token >= 0 else ""
            eos = llm.token_eos()
            prefix = ("{% set enable_thinking = false %}{% set preserve_thinking = false %}"
                      "{% set reasoning_effort = 'off' %}")
            llm.chat_handler = Jinja2ChatFormatter(
                template=prefix + template, bos_token=special(llm.token_bos()),
                eos_token=special(eos), stop_token_ids=[eos] if eos >= 0 else [],
            ).to_chat_handler()
        return llm
    except Exception:
        llm.close()
        raise
