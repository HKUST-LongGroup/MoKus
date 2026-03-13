CONCEPT_MODEL_PATH="path/to/your/concept/model"
LORA_MODEL_PATH="path/to/your/lora/model"
PROMPT="Your inference prompt goes here"

python ./inference.py \
    --concept-model-path "$CONCEPT_MODEL_PATH" \
    --lora-model-path "$LORA_MODEL_PATH" \
    --prompt "$PROMPT"
