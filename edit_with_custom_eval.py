import os
import os.path
import sys
import json
import random
from contextlib import redirect_stdout
import csv
from easyeditor import (
    FTHyperParams, 
    MEMITHyperParams, 
    ROMEHyperParams, 
    LoRAHyperParams,
    MELOHyperParams,
    MEMIT_MergeHyperParams,
    PMETHyperParams,
    )
from easyeditor import BaseEditor, BatchEditor
from sentence_transformers import SentenceTransformer
from easyeditor import KnowEditDataset
from easyeditor.evaluate import exact_evaluate

from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
import torch
import argparse
import pandas as pd
from time import time

def main():
    """
    Edit one data item, then immediately evaluate the effect of this edit

    Continue editing the model in this way until the end
    
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('--editing_method', default="MEMIT-Merge", type=str)
    parser.add_argument('--hparams_dir', default="hparams/MEMIT-Merge/qwen2.5-1.5b-it", type=str) # 
    parser.add_argument('--data_dir', default='RippleEdits/data/original/test_cf.json', type=str)
    parser.add_argument('--ds_size', default=None, type=int)
    parser.add_argument('--datatype', default="knowedit",type=str)

    parser.add_argument('--rollback', action=argparse.BooleanOptionalAction)
    parser.add_argument('--rollback_freq', default=1, type=int)
    parser.add_argument('--model_save_dir', default='./output/edited_models', type=str)
    parser.add_argument('--metrics_save_dir', default='./results/evaluations/', type=str)

    parser.add_argument('--aug_batch_edit', action=argparse.BooleanOptionalAction)
    parser.add_argument('--LRA_path', default="rule_process_apply/data")
    parser.add_argument('--LRA_sig', default="qwen2.5-1.5B-Instruct")
    # parser.add_argument('--use_aug', default=True, action=argparse.BooleanOptionalAction)
    
    
    args = parser.parse_args()

    

    # SEED = 42
    # set_seed(SEED)
    # torch.seed(SEED)
    

    if args.editing_method == 'FT':
        editing_hparams = FTHyperParams
    elif args.editing_method == 'MEMIT':
        editing_hparams = MEMITHyperParams
    elif args.editing_method == 'ROME':
        editing_hparams = ROMEHyperParams
    elif args.editing_method == 'LoRA':
        editing_hparams = LoRAHyperParams

    elif args.editing_method == 'MELO':
        editing_hparams = MELOHyperParams
    elif args.editing_method == 'MEMIT-Merge':
        editing_hparams = MEMIT_MergeHyperParams
    elif args.editing_method == 'PMET':
        editing_hparams = PMETHyperParams

    else:
        print(args.editing_method)
        raise NotImplementedError
    DATA_PATH = args.data_dir
    device = "cuda" if torch.cuda.is_available() else "cpu"
    

    datas = KnowEditDataset(DATA_PATH,size=args.ds_size)
    # Normal process should be to extract triples from json data file, then construct edit_data.tsv based on triples, then construct augmented data
    # Then use original file index (or inserted id) to match edit_data id, then match augmented data id
    # Our current operation (because it's fictional human_relation data) has a different order, but we assume we used the above order to construct id
    # ids=[data['id'] for data in datas]
    # prompts=[data['prompt'] for data in datas]
    # subjects=[data['subject'] for data in datas]
    # target_news = [data['target_new'] for data in datas]


    
    RES_SIMPLIFIED = False
    
    hparams = editing_hparams.from_hparams(args.hparams_dir)
    model_path = hparams.model_name
    model_name = model_path.split("/")[-1]

    editor = BaseEditor.from_hparams(hparams)
    tokenizer = AutoTokenizer.from_pretrained(model_path, add_bos_token=True) # Note that add_bos_token default value varies by model, so need to unify

    tokenizer.pad_token_id = tokenizer.eos_token_id
    # ori_model.generation_config.pad_token_id = tokenizer.pad_token_id
    
    # ori_model.to(device)
    
    # Also need to consider the difference between edit one and edit multiple
    if args.rollback:
        save_sub_dir = "rollback/"
    else:
        save_sub_dir = "sequential/"
    output_path = args.metrics_save_dir + save_sub_dir + model_name + "/LRA/"+ args.LRA_sig + "__" + args.editing_method 

    if args.aug_batch_edit:
        output_path += "_augbatchedit"


            
    hparams_name = args.hparams_dir.split("/")[-1]
    output_path += f"_hp_{hparams_name}_"
    # output_path += f"_KL_LOCA_DEBUG_"
    # output_path += f"_BALANCE_DEBUG_"
    output_path += "_rollbackat_" + str(args.rollback_freq) + "_" + DATA_PATH.split("/")[-1].split(".")[0]

    all_results = []
    fd = None
    if output_path is not None:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        fd = open(output_path, "w")
        # fd = open(output_path, "a+")
        

    all_evaluation_metrics = ["portability_r", "portability_s", "portability_l", "locality_rs", "locality_f"]
    # Get pre-edit model output data
    if RES_SIMPLIFIED:
        pre_res_path = args.metrics_save_dir  + model_name + "_" + DATA_PATH.split("/")[-1].split(".")[0] + "_prefile_simplified.json"
    else:
        pre_res_path = args.metrics_save_dir  + model_name + "_" + DATA_PATH.split("/")[-1].split(".")[0] + "_prefile.json"
        
    pre_results = []
    if os.path.exists(pre_res_path):
        try:
            with open(pre_res_path, "r") as pre_f:
                pre_results = json.load(pre_f)
        except Exception as e:
            print(e)
    if len(datas) != len(pre_results):
        pre_results = exact_evaluate.generate_pre_results(datas, editor.tok, editor.model, model_name, all_evaluation_metrics, device, fd, simplified=RES_SIMPLIFIED)
        with open(pre_res_path, "w") as pre_f:
            json.dump(pre_results, pre_f)
        assert len(datas) == len(pre_results)


    LRA_path = os.path.join(args.LRA_path, args.LRA_sig)
    augmented_path = os.path.join(LRA_path, "augmented_edit_data.tsv")
    augmented_datas = pd.read_csv(augmented_path, sep="\t", keep_default_na=False, quoting=csv.QUOTE_NONE)

    kwargs = {}
    all_roll_weights = []
    for data_idx in range(len(datas)):
        start_time = time()
        prompt = datas[data_idx]['prompt']
        target_new = datas[data_idx]['target_new']
        subject = datas[data_idx]['subject']
        rephrase_prompt = datas[data_idx]['rephrase']
        edit_id = datas[data_idx]['id'] # 
        data_subset = []

        aug_edits_series = augmented_datas.loc[augmented_datas["edit_id"] == edit_id]
        aug_edits = aug_edits_series.to_dict('records')
        for aug in aug_edits:
            aug_prompt = aug['sentence']
            aug_target_new = aug["obj_entity"]
            aug_subject = aug["sub_entity"]
            data_subset.append({'prompt': aug_prompt, 'target_new': aug_target_new, 'subject': aug_subject})

        data_subset += [{'prompt': prompt, 'target_new': target_new, 'subject': subject}]
        if args.aug_batch_edit:

                # kwargs['loc_prompt'] = kloc_prompt
            _, edited_model, weights_copy = editor.multi_edit(
                data_subset = data_subset,
                keep_original_weight=args.rollback,
                **kwargs
            )
            if edited_model is None:
                continue
            all_roll_weights.append(weights_copy)
            if edited_model is None:
                continue
        else:
            for i, data in enumerate(data_subset):

                _, edited_model, weights_copy = editor.single_edit(
                    prompt=data['prompt'],
                    target_new=data['target_new'],
                    subject=data['subject'],
                    keep_original_weight=args.rollback,
                    **kwargs
                )
                if edited_model is None:
                    continue
                all_roll_weights.append(weights_copy)
                
        # _, edited_model, all_weights_copy = editor.my_edit_requests(setof_requests, args.rollback)
        
        # Need to evaluate after editing one enhancement block
        
        # evaluate this edit 
        result_dict = {}
        if fd is not None:
            print("\n\n", file=fd)
            print("-"*30 + "New Edit Eval" + "-"*30,file=fd)

        if RES_SIMPLIFIED:
            res = exact_evaluate.evaluate_a_sample_post(model_name,editor.tok, edited_model,
                                            prompt=prompt, target_new=target_new, pre_res = pre_results[data_idx]['efficiency'][0],device=device, fd=fd)
        else:
            res = exact_evaluate.evaluate_a_sample_post(model_name,editor.tok, edited_model, 
                                            prompt=prompt, target_new=target_new, pre_res = pre_results[data_idx]['efficiency'][0],device=device, fd=fd)
        if "rephrase" in pre_results[data_idx]:
            if fd is not None:
                print(file=fd)
                print(file=fd)
                print("-"*30 + "rephrase" + "-"*30,file=fd)
            if RES_SIMPLIFIED:
                rephrase_res = exact_evaluate.evaluate_a_sample_post(model_name,editor.tok, edited_model, 
                                                        prompt=rephrase_prompt, target_new=target_new, pre_res = pre_results[data_idx]['rephrase'][0],device=device, fd=fd)
            else:
                rephrase_res = exact_evaluate.evaluate_a_sample_post(model_name,editor.tok, edited_model, 
                                                        prompt=rephrase_prompt, target_new=target_new, pre_res = pre_results[data_idx]['rephrase'][0],device=device, fd=fd)

                                            
        # res = exact_evaluate.evaluate_a_sample(model_name, "efficiency",tokenizer,ori_model, edited_model, prompt=prompt, target_new=target_new,device=device, fd=fd)
        result_dict["prompt"] = res["prompt"]
        result_dict["target_new"] = res["target_new"]
        result_dict["edit_match"] = res["exact_matching"] == "Edited"
        result_dict["edit_ratio"] = res["correct_prediction_ratio_edited"]
        result_dict["prompt_target_edited"] = res["prompt_target_edited"]
        result_dict["prompt_target_ori"] = res["prompt_target_ori"]
        result_dict["fluency"] = res["ngram_entropy_edited"]
        if "rephrase" in pre_results[data_idx]:
            result_dict["rephrase_fluency"] = rephrase_res["ngram_entropy_edited"]
            result_dict["rephrase_match"] = rephrase_res["exact_matching"] == "Edited" or rephrase_res["exact_matching"] == "Both"
            result_dict["rephrase_ratio"] = rephrase_res["correct_prediction_ratio_edited"]
        # generated_records_edited.append(res["prompt_target_edited"])
        # generated_records_ori.append(res["prompt_target_ori"])
        for evaluation_metric in all_evaluation_metrics:
            ress = exact_evaluate.single_metric_evaluate_post(evaluation_metric, datas[data_idx], model_name,editor.tok, edited_model, pre_res = pre_results[data_idx][evaluation_metric] , device=device, fd = fd, simplified=RES_SIMPLIFIED)
            # ress = exact_evaluate.single_metric_evaluate(evaluation_metric, datas[data_idx], model_name,tokenizer,ori_model, edited_model, device, fd = fd)
            matches_count = 0.
            ratio_count = 0.
            for res in ress:
                if evaluation_metric.split("_")[0] == "locality":
                    matches_count += int(res["exact_matching"] == "Original")
                    ratio_count += res["unchange_prediction_ratio"]
                if evaluation_metric.split("_")[0] == "portability":
                    matches_count += int(res["exact_matching"] == "Edited")
                    ratio_count += res["correct_prediction_ratio_edited"]

            if len(ress) != 0:
                result_dict[evaluation_metric+"_match"] = matches_count / len(ress)
                result_dict[evaluation_metric+"_ratio"] = ratio_count / len(ress)
            else:
                result_dict[evaluation_metric+"_match"] = "NULL"
                result_dict[evaluation_metric+"_ratio"] = "NULL"
        all_results.append(result_dict)
        one_time_consume = time() - start_time
        if fd is not None:
            print(f"Time consume of Method {args.editing_method} on data {data_idx}: {one_time_consume}", file=fd)
        if data_idx % 100 == 0 and data_idx != 0:
            # Save every 100 data items
            result_df = pd.DataFrame.from_records(all_results)
            result_df.to_csv(output_path + "_df.tsv", index=False, sep="\t")
        # if data_idx % 50 == 0 and data_idx != 0:
        #     dd = pd.DataFrame.from_records(debug_results)
        #     dd.to_csv(output_path + "_debugdf.tsv", index=False, sep="\t")
    
        if args.rollback and (data_idx+1) % args.rollback_freq == 0:
            for roll_weights in reversed(all_roll_weights):
                editor.rollback(roll_weights, edited_model)
            all_roll_weights = []
            # all_weights_copy = []


    if fd is not None:
        print("|\n"*30, file=fd)
    result_df = pd.DataFrame.from_records(all_results)

    result_df.to_csv(output_path + "_df.tsv", index=False, sep="\t")
    
    # edited_model.save_pretrained(args.model_save_dir  + save_sub_dir + model_name + "/LRA/" + args.editing_method + "_" + DATA_PATH.split("/")[-1].split(".")[0], return_pt=True)


    # if fd is not None:
    #     print(f"Total time consume of Method {args.editing_method}: {total_time_consume}", file=fd)
        
    if output_path is not None:
        fd.close()

if __name__ == "__main__":
    main()

# nohup sh edit_with_custom_eval_met.sh llama3-8b-it RippleEdits/data/llama3-8B-replaced/replaced_test_cf.json llama_replaced rollback aug_batch_edit MEMIT-Merge > MEMIT-Merge.out
# nohup sh edit_with_custom_eval_met.sh qwen2.5-1.5b-it RippleEdits/data/qwen2.5-1.5B-filtered/filtered_test_cf_full.json qwen_test_cf__filtered rollback aug_batch_edit MEMIT-Merge > MEMIT-Merge.out
