import os
import os.path
import sys
import json
import argparse
import torch
from pathlib import Path
from datetime import datetime
import os
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.append(str(SCRIPT_DIR))
import nltk
nltk.download('punkt')
from easyeditor import (
    AlphaEditHyperParams,
    FTHyperParams,
    GraceHyperParams,
    MEMITHyperParams,
    ROMEHyperParams,
    MENDHyperParams,
    WISEHyperParams,
    UltraEditHyperParams,
    BaseEditor,
)
import numpy as np
from transformers import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor

import random
seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

def get_all_acc_keys(dict_list):
    all_keys = set()

    def recursive_keys(d):
        for k, v in d.items():
            if k.endswith('acc'):
                all_keys.add(k)
            if isinstance(v, dict):
                recursive_keys(v)
                
    for dictionary in dict_list:
        recursive_keys(dictionary)

    return all_keys


def summary_metrics(all_metrics, save_dir):
    if isinstance(all_metrics, dict):
        all_metrics = [all_metrics, ]

    mean_metrics = dict()
    for eval in ["pre", "post"]:
        mean_metrics[eval] = dict()
        for key in ["rewrite_acc", "rephrase_acc", 'rewrite_ppl', 'ood_acc']:
            if key in all_metrics[0][eval].keys():
                mean_metrics[eval][key] = np.mean([metric[eval][key] for metric in all_metrics])
        for key in ["locality", "portability"]:
            if key in all_metrics[0][eval].keys() and all_metrics[0][eval][key] != {}:
                mean_metrics[eval][key] = dict()
                for lkey in get_all_acc_keys(all_metrics):
                    metrics = [np.mean(metric[eval][key][lkey]) for metric in all_metrics if lkey in metric[eval][key].keys()]
                    if len(metrics) > 0:
                        mean_metrics[eval][key][lkey] = np.mean(metrics)

    print("Metrics Summary: ", mean_metrics)
    
    summary_output_file = os.path.join(save_dir, 'summary_metrics.json')
    with open(summary_output_file, 'w', encoding="utf-8") as f:
        json.dump(mean_metrics, f, ensure_ascii=False, indent=4)
    print(f"Summary metrics saved to: {summary_output_file}")
    
    return mean_metrics

REMOTE_ROOT_URL = "https://memit.baulab.info/data/dsets"
URL_DICT = {
    "MCF" : f"{REMOTE_ROOT_URL}/multi_counterfact.json",
    "CF" : f"{REMOTE_ROOT_URL}/counterfact.json",
    "ZsRE" : f"{REMOTE_ROOT_URL}/zsre_mend_eval.json"
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--editing_method', required=True, type=str)
    parser.add_argument('--hparams_dir', required=True, type=str)
    parser.add_argument('--data_dir', required=True, type=str)
    parser.add_argument('--data_type', required=True, type=str)
    parser.add_argument('--output_dir', default='./outputs', type=str)
    parser.add_argument('--task_name', default='unike', type=str)
    parser.add_argument('--ds_size', default=3, type=int)
    parser.add_argument('--sequential_edit', action="store_true")

    args = parser.parse_args()

    if args.editing_method == 'FT':
        editing_hparams = FTHyperParams
    elif args.editing_method == 'MEMIT':
        editing_hparams = MEMITHyperParams
    elif args.editing_method == 'ROME':
        editing_hparams = ROMEHyperParams
    elif args.editing_method == 'MEND':
        editing_hparams = MENDHyperParams
    elif args.editing_method == 'GRACE':
        editing_hparams = GraceHyperParams
    elif args.editing_method == 'WISE':
        editing_hparams = WISEHyperParams
    elif args.editing_method == 'AlphaEdit':
        editing_hparams = AlphaEditHyperParams
    elif args.editing_method == 'UltraEdit':
        editing_hparams = UltraEditHyperParams
    else:
        raise NotImplementedError

    data_dir = Path(args.data_dir)

    if args.data_type == 'ZsRE':
        zsre_loc = data_dir / 'zsre_mend_eval.json'
        if not zsre_loc.exists():
            print(f"{zsre_loc} does not exist. Downloading from {url}")
            torch.hub.download_url_to_file(url, zsre_loc)
        with open(zsre_loc, "r") as f:
            raw = json.load(f)
        edit_data = raw[:args.ds_size]
        prompts = [edit_data_['src'] for edit_data_ in edit_data]
        subject = [edit_data_['subject'] for edit_data_ in edit_data]
        rephrase_prompts = [edit_data_['rephrase'] for edit_data_ in edit_data]
        target_new = [edit_data_['alt'] for edit_data_ in edit_data]
        locality_prompts = [edit_data_['loc'] for edit_data_ in edit_data]
        locality_ans = [edit_data_['loc_ans'] for edit_data_ in edit_data]
        locality_inputs = {
            'neighborhood':{
                'prompt': locality_prompts,
                'ground_truth': locality_ans
            },
        }
    elif args.data_type == 'unike_data':
        unike_loc = data_dir 
        with open(unike_loc, "r") as f:
            raw = json.load(f)
        edit_data=raw
        prompts = [edit_data_['src'] for edit_data_ in edit_data]
        subject = [edit_data_['subject'] for edit_data_ in edit_data]
        rephrase_prompts = [edit_data_['rephrase'] for edit_data_ in edit_data]
        if "qwenvl" in args.hparams_dir.lower():
            target_new = [(edit_data_['alt']) for edit_data_ in edit_data]
        else:
            target_new = [edit_data_['alt'] for edit_data_ in edit_data]
    elif args.data_type == 'CF':
        cf_loc = data_dir / 'counterfact.json'
        if not cf_loc.exists():
            print(f"{cf_loc} does not exist. Downloading from {url}")
            torch.hub.download_url_to_file(url, cf_loc)
        with open(cf_loc,"r") as f:
            raw = json.load(f)
        edit_data = raw[:args.ds_size]
        prompts = [edit_data_['requested_rewrite']['prompt'].format(edit_data_['requested_rewrite']['subject']) for edit_data_ in edit_data]
        subject = [edit_data_['requested_rewrite']['subject'] for edit_data_ in edit_data]
        rephrase_prompts = [edit_data_['paraphrase_prompts'][0] for edit_data_ in edit_data]
        target_new = [edit_data_['requested_rewrite']['target_new']['str'] for edit_data_ in edit_data]
        locality_prompts = [edit_data_['neighborhood_prompts'] for edit_data_ in edit_data]
        locality_ans = [[edit_data_['requested_rewrite']["target_true"]["str"]] * len(edit_data_["neighborhood_prompts"]) for edit_data_ in edit_data]
        locality_inputs = {
            'neighborhood':{
                'prompt': locality_prompts,
                'ground_truth': locality_ans
            },
        }
    elif args.data_type == 'MCF':
        mcf_loc = data_dir / 'multi_counterfact.json'
        if not mcf_loc.exists():
            print(f"{mcf_loc} does not exist. Downloading from {url}")
            torch.hub.download_url_to_file(url, mcf_loc)
        with open(mcf_loc,"r") as f:
            raw = json.load(f)
        edit_data = raw[:args.ds_size]
        prompts = [edit_data_['requested_rewrite']['prompt'].format(edit_data_['requested_rewrite']['subject']) for edit_data_ in edit_data]
        subject = [edit_data_['requested_rewrite']['subject'] for edit_data_ in edit_data]
        rephrase_prompts = [edit_data_['paraphrase_prompts'][0] for edit_data_ in edit_data]
        target_new = [edit_data_['requested_rewrite']['target_new']['str'] for edit_data_ in edit_data]
        locality_prompts = [edit_data_['neighborhood_prompts'] for edit_data_ in edit_data]
        locality_ans = [[edit_data_['requested_rewrite']["target_true"]["str"]] * len(edit_data_["neighborhood_prompts"]) for edit_data_ in edit_data]
        locality_inputs = {
            'neighborhood':{
                'prompt': locality_prompts,
                'ground_truth': locality_ans
            },
        }

    hparams = editing_hparams.from_hparams(f'{args.hparams_dir}')

    output_dir=args.output_dir
    task_name=args.task_name
    save_dir=os.path.join(output_dir,task_name)

    os.makedirs(save_dir, exist_ok=True)
    output_file = os.path.join(
        save_dir,
        f'{hparams.model_name.split("/")[-1]}_{args.editing_method}_N={args.ds_size}_Sequential={args.sequential_edit}.json'
        )

    print("See results at: ", output_file)

    editor = BaseEditor.from_hparams(hparams)
    metrics, edited_model, _ = editor.edit(
        prompts=prompts,
        rephrase_prompts=rephrase_prompts,
        target_new=target_new,
        subject=subject,
        keep_original_weight=True,
        sequential_edit=args.sequential_edit,
        test_generation=True,
    )

    device = hparams.device
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(hparams.model_name,trust_remote_code=True).to(f'cuda:{device}')
    tokenizer = AutoTokenizer.from_pretrained(hparams.model_name,trust_remote_code=True) 
    edited_prompts = prompts
    if "qwenvl" in args.hparams_dir.lower():
        batch = tokenizer(edited_prompts, return_tensors='pt', padding=True,padding_side='left')
    else:
        batch = tokenizer(edited_prompts, return_tensors='pt', padding=True)
    
    pre_edit_outputs = model.generate(
        input_ids=batch['input_ids'].to(model.device),
        attention_mask=batch['attention_mask'].to(model.device),
        max_new_tokens=800
        )
    post_edit_outputs = edited_model.generate(
        input_ids=batch['input_ids'].to(edited_model.device),
        attention_mask=batch['attention_mask'].to(edited_model.device),
        max_new_tokens=800
    )
    max_length = batch['input_ids'].shape[-1]

    pre_edit_results = []
    post_edit_results = []

    for i in range(len(edited_prompts)):
        pre_edit_output = tokenizer.decode(pre_edit_outputs[i][max_length:], skip_special_tokens=True)
        post_edit_output = tokenizer.decode(post_edit_outputs[i][max_length:], skip_special_tokens=True)
        pre_edit_results.append(pre_edit_output)
        post_edit_results.append(post_edit_output)



    with open(output_file, 'w') as f:
        json.dump(metrics, f, indent=4)

    if len(metrics) > 0:
        summary_metrics(metrics,save_dir)
    

    import shutil


    import json
    data_to_save = {
        "prompts": prompts,
        "target_new": target_new,
        "subject": subject,
        "pre_edit_outputs": pre_edit_results,
        "post_edit_outputs": post_edit_results
    }
    data_file = os.path.join(save_dir, "edit_data.json")
    with open(data_file, 'w', encoding='utf-8') as f:
        json.dump(data_to_save, f, ensure_ascii=False, indent=2)
    print(f"Saved edit data to {data_file}")

    pre_edit_file = os.path.join(save_dir, "pre_edit_outputs.json")
    with open(pre_edit_file, 'w', encoding='utf-8') as f:
        json.dump(pre_edit_results, f, ensure_ascii=False, indent=2)
    print(f"Saved Pre-Edit Output to {pre_edit_file}")

    post_edit_file = os.path.join(save_dir, "post_edit_outputs.json")
    with open(post_edit_file, 'w', encoding='utf-8') as f:
        json.dump(post_edit_results, f, ensure_ascii=False, indent=2)
    print(f"Saved Post-Edit Output to {post_edit_file}")

    source_dir = str(SCRIPT_DIR / "pretrained_models" / "Qwen-Image")

    all_items = os.listdir(source_dir)
    for item in all_items:
        source_item = os.path.join(source_dir, item)
        dest_item = os.path.join(save_dir, item)
        
        if os.path.isdir(source_item):
            if item == "text_encoder":
                os.makedirs(dest_item, exist_ok=True)
                source_config = os.path.join(source_item, "config.json")
                dest_config = os.path.join(dest_item, "config.json")
                if os.path.exists(source_config):
                    shutil.copy2(source_config, dest_config)
                    print(f"Copied {source_config} to {dest_config}")
            else:
                shutil.copytree(source_item, dest_item, dirs_exist_ok=True)
                print(f"Copied folder {source_item} to {dest_item}")
        else:
            shutil.copy2(source_item, dest_item)
            print(f"Copied file {source_item} to {dest_item}")

    edited_model.save_pretrained(os.path.join(save_dir,"text_encoder"))
