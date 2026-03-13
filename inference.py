import argparse
import inspect
from typing import Any, Dict, Optional


def _sanitize_lora_metadata_for_peft(metadata: Optional[Dict[str, object]]) -> Optional[Dict[str, object]]:
    if not metadata:
        return None

    from peft import LoraConfig

    supported_keys = set(inspect.signature(LoraConfig.__init__).parameters) - {"self"}
    sanitized_metadata = {}
    dropped_keys = []
    for key, value in metadata.items():
        lora_key = key.split(".", 1)[1] if "." in key else key
        if lora_key in supported_keys:
            sanitized_metadata[key] = value
        else:
            dropped_keys.append(key)

    if dropped_keys:
        print("Ignoring LoRA metadata fields unsupported by the current peft version:", dropped_keys)

    return sanitized_metadata or None


def load_lora_weights_compat(pipe: Any, lora_path: str, adapter_name: Optional[str] = None) -> None:
    state_dict, metadata = pipe.lora_state_dict(lora_path, return_lora_metadata=True)
    metadata = _sanitize_lora_metadata_for_peft(metadata)
    pipe.load_lora_into_transformer(
        state_dict,
        transformer=pipe.transformer,
        adapter_name=adapter_name,
        metadata=metadata,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Qwen image inference with a concept model and LoRA weights.")
    parser.add_argument("--concept-model-path", required=True, type=str)
    parser.add_argument("--lora-model-path", required=True, type=str)
    parser.add_argument("--prompt", required=True, type=str)
    parser.add_argument("--output-path", default="image.png", type=str)
    return parser


def parse_args(argv=None):
    return build_parser().parse_args(argv)


def run_inference(
    concept_model_path: str,
    lora_model_path: str,
    prompt: str,
    output_path: str = "image.png",
) -> None:
    import torch
    from diffusers import QwenImagePipeline

    pipe = QwenImagePipeline.from_pretrained(concept_model_path, torch_dtype=torch.bfloat16)
    pipe.to("cuda")

    load_lora_weights_compat(pipe, lora_model_path)

    image = pipe(
        prompt=prompt,
        num_inference_steps=50,
        generator=torch.Generator(device="cuda").manual_seed(789),
    ).images[0]
    image.save(output_path)


def main(argv=None) -> None:
    args = parse_args(argv)
    run_inference(
        concept_model_path=args.concept_model_path,
        lora_model_path=args.lora_model_path,
        prompt=args.prompt,
        output_path=args.output_path,
    )


if __name__ == "__main__":
    main()
