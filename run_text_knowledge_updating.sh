export concept_name="your-concept-name"

python text_knowledge_updating.py \
    --editing_method=UltraEdit \
    --hparams_dir="./hparams/qwenvl2.5-7b.yaml" \
    --data_dir="./knowledge_data/${concept_name}.json" \
    --data_type=unike_data \
    --output_dir="./updated_models" \
    --task_name=${concept_name} \
    --sequential_edit
