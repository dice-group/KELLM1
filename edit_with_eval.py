import os
import os.path
import sys
import json
import random
sys.path.append('.')
sys.path.append('..')
from easyeditor import (
    FTHyperParams, 
    MEMITHyperParams, 
    ROMEHyperParams, 
    LoRAHyperParams,
    MELOHyperParams,
    MEMIT_MergeHyperParams,
    )
from easyeditor import BaseEditor, BatchEditor
from sentence_transformers import SentenceTransformer
from easyeditor import KnowEditDataset, ZsreDataset, CounterFactualDataset
from easyeditor.evaluate import exact_evaluate

from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
import torch
import argparse
import pandas as pd
from time import time

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument('--editing_method', required=True, type=str)
    parser.add_argument('--hparams_dir', required=True, type=str)
    parser.add_argument('--data_dir', default='RippleEdits/data/original/test_cf.json', type=str)
    parser.add_argument('--ds_size', default=None, type=int)
    parser.add_argument('--rollback', action=argparse.BooleanOptionalAction)
    parser.add_argument('--rollback_freq', default=1, type=int)
    parser.add_argument('--datatype', default="knowedit",type=str)
    parser.add_argument('--model_save_dir', default='./output/', type=str)
    parser.add_argument('--metrics_save_dir', default='./results/evaluations/', type=str)

    parser.add_argument('--res_simplified', action=argparse.BooleanOptionalAction)
    
    args = parser.parse_args()
    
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
    else:
        print(args.editing_method)
        raise NotImplementedError
    DATA_PATH = args.data_dir
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert(device == "cuda")
    
    if args.datatype == 'zsre':
        # datas = ZsreDataset(DATA_PATH,size=args.ds_size)
        with open(DATA_PATH, 'r', encoding='utf-8') as data_f:
            test_data = json.load(data_f)
        data_prompts = [test_data_['src'] for test_data_ in test_data]
        rephrase_prompts = [edit_data_['rephrase'] for edit_data_ in test_data]
        data_target_news = [edit_data_['alt'] for edit_data_ in test_data]
        ground_truths = [edit_data_['answers'][0] for edit_data_ in test_data]
        locality_prompts = [edit_data_['loc'] for edit_data_ in test_data]
        locality_ans = [edit_data_['loc_ans'] for edit_data_ in test_data]
        portability_prompts = [edit_data_['portability']['New Question'] for edit_data_ in test_data]
        portability_ans = [edit_data_['portability']['New Answer'] for edit_data_ in test_data]
        if 'locality_property' in test_data[0]:
            locality_p = [edit_data_['locality_property'] for edit_data_ in test_data]
            locality_p2 = [edit_data_['locality_property2'] for edit_data_ in test_data]
        
        # locality_inputs = {
        #     'prompt': locality_prompts,
        #     'ground_truth': locality_ans
        # }
        # portability_inputs = {
        #     'prompt': portability_prompts,
        #     'ground_truth': portability_ans
        # }
        # generality_inputs = {
        #     'prompt': rephrase_prompts,
        #     'ground_truth': target_news
        # }        
        data_subjects = [edit_data_['subject'] for edit_data_ in test_data]
        # all_evaluation_metrics = ["generality", "locality", "portability"]
        all_evaluation_metrics = ["locality", "portability", "locality_p","locality_p2",]
        datas = []
        for i in range(len(data_prompts)):
            new_data = {
                    "subject":data_subjects[i],
                    "prompt": data_prompts[i],
                    "id": None,
                    "target_new": data_target_news[i],
                    "rephrase": rephrase_prompts[i],
                    "ground_truth": ground_truths[i],
                    # "generality":  [{
                    #     'prompt': rephrase_prompts[i],
                    #     'ground_truth': data_target_news[i]
                    # }],
                    "portability": [{
                        'prompt': portability_prompts[i],
                        'ground_truth': portability_ans[i]
                    }],
                    "locality": [{
                        'prompt': locality_prompts[i],
                        'ground_truth': locality_ans[i]
                    }]
                }
            if 'locality_property' in test_data[0]:
                new_data["locality_p"]= [{"prompt": r, "ground_truth": data_target_news[i]} for r in locality_p[i]]  # Fictional data, answer itself is not important
                new_data["locality_p2"]= [{"prompt": r, "ground_truth": data_target_news[i]} for r in locality_p2[i]]  # Fictional data, answer itself is not important

                # new_data["locality_p"] = [{
                #     'prompt': locality_p[i],
                #     'ground_truth': data_target_news[i]
                # }]
                # new_data["locality_p2"] = [{
                #     'prompt': locality_p2[i],
                #     'ground_truth': data_target_news[i]
                # }]
            if 'relation' in test_data[0]:
                new_data["relation"] = test_data[i]['relation']

            datas.append(new_data)
    elif args.datatype == 'counterfactual':
        datas = CounterFactualDataset(DATA_PATH,size=args.ds_size)
        all_evaluation_metrics =  ["portability", "locality", "locality_a", "locality_p", "locality_p2"]
    else:
        datas = KnowEditDataset(DATA_PATH,size=args.ds_size)
        all_evaluation_metrics =  ["portability_r", "portability_s", "portability_l", "locality_rs", "locality_f"]
    

    # RES_SIMPLIFIED = True
    RES_SIMPLIFIED = args.res_simplified
    # RES_SIMPLIFIED = args.res_simplified

    hparams = editing_hparams.from_hparams(args.hparams_dir)
    model_path = hparams.model_name
    model_name = model_path.split("/")[-1]

    
    editor = BaseEditor.from_hparams(hparams)

    
    
    # device_map = 'auto' if hparams.model_parallel else None
    # torch_dtype = torch.float16 if hasattr(hparams, 'fp16') and hparams.fp16 else torch.float32
    # ori_model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch_dtype)
    # tokenizer = AutoTokenizer.from_pretrained(model_path, add_bos_token=True) # 注意这个 add_bos_token 默认值随模型变化, 所以要统一

    # tokenizer.pad_token_id = tokenizer.eos_token_id
    # ori_model.generation_config.pad_token_id = tokenizer.pad_token_id
    
    # ori_model.to(device)
    kwargs = {}
    
    # Also need to consider the difference between edit one and edit multiple
    if args.rollback:
        save_sub_dir = "rollback/"
    else:
        save_sub_dir = "sequential/"
    output_path = args.metrics_save_dir + save_sub_dir + model_name + "/" + args.editing_method + "_rollbackat_" + str(args.rollback_freq) + "_" + DATA_PATH.split("/")[-1].split(".")[0]


    # output_path = args.metrics_save_dir + save_sub_dir + model_name + "/" + args.editing_method + "_rollbackat_" + str(args.rollback_freq) + "_" + DATA_PATH.split("/")[-1].split(".")[0]
    hparams_name = args.hparams_dir.split("/")[-1]
    output_path += f"_hp_{hparams_name}_"
    
    all_results = []
    fd = None
    if output_path is not None:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        fd = open(output_path, "w", encoding='utf-8')
        # fd = open(output_path, "a+")

    
    if not RES_SIMPLIFIED:
        pre_res_path = args.metrics_save_dir  + model_name + "_" + DATA_PATH.split("/")[-1].split(".")[0] + "_prefile.json"
    else:
        pre_res_path = args.metrics_save_dir  + model_name + "_" + DATA_PATH.split("/")[-1].split(".")[0] + "_prefile_simplified.json"
        
    pre_results = []
    if os.path.exists(pre_res_path):
        try:
            with open(pre_res_path, "r") as pre_f:
                pre_results = json.load(pre_f)
        except Exception as e:
            print(e)
        # assert len(prompts) == len(pre_results)
    if len(datas) != len(pre_results):
        pre_results = exact_evaluate.generate_pre_results(datas, editor.tok, editor.model, model_name, all_evaluation_metrics, device, fd, simplified=RES_SIMPLIFIED)
        with open(pre_res_path, "w") as pre_f:
            json.dump(pre_results, pre_f)
        assert len(datas) == len(pre_results)

     
    all_results = []
    roll_weights_copy = None
    back_roll_weights_copy = None
    all_roll_weights = []
    edited_model = None

    
    for i in range(len(datas)):

        start_time = time()
        # edit i-th data
        prompt = datas[i]['prompt']
        target_new = datas[i]['target_new']
        subject = datas[i]['subject']
        rephrase_prompt = datas[i]['rephrase']
        
        print(f"start edit {prompt} {target_new} -----")
        

        if 'relation' in datas[i] and datas[i]['relation'] is not None:
            kwargs['relation'] = datas[i]['relation']

        _, edited_model, weights_copy = editor.single_edit(
            prompt=prompt,
            target_new=target_new,
            subject=subject,
            keep_original_weight=args.rollback,
            epoch=5,
            **kwargs
        )
        if edited_model is None:
            continue
        all_roll_weights.append(weights_copy)
        # edited_model = edited_model.to(device)
        if edited_model is None:
            continue
        # evaluate this edit 
        result_dict = {}
        if fd is not None:
            print(file=fd)
            print(file=fd)
            print("-"*30 + "New Edit Eval" + "-"*30,file=fd)
        if args.editing_method == 'Z-ROME':
            edited_model.model_name = model_name
            edited_model.pre_forward(prompt, subject)
        # Need to completely simplify evaluation to not require previous model. Only calculate match
        if RES_SIMPLIFIED:
            res = exact_evaluate.evaluate_a_sample_post_simplified(model_name,editor.tok, edited_model, 
                                                    prompt=prompt, target_new=target_new, pre_res = pre_results[i]['efficiency'][0],device=device, fd=fd)
        else:
            res = exact_evaluate.evaluate_a_sample_post(model_name, editor.tok, edited_model, 
                                                    prompt=prompt, target_new=target_new, pre_res = pre_results[i]['efficiency'][0],device=device, fd=fd)
        if fd is not None:
            print(file=fd)
            print(file=fd)
            print("-"*30 + "rephrase" + "-"*30,file=fd)
        if "rephrase" in pre_results[i]:
            # Handle data without rephrase
            if isinstance(rephrase_prompt, list):
                rephrase_prompt = rephrase_prompt[0]  # TODO: For counterfact paraphrase list, temporarily only use the first one for testing
            if RES_SIMPLIFIED:
                rephrase_res = exact_evaluate.evaluate_a_sample_post_simplified(model_name,editor.tok, edited_model, 
                                                        prompt=rephrase_prompt, target_new=target_new, pre_res = pre_results[i]['rephrase'][0],device=device, fd=fd)
            else:
                rephrase_res = exact_evaluate.evaluate_a_sample_post(model_name,editor.tok, edited_model, 
                                                        prompt=rephrase_prompt, target_new=target_new, pre_res = pre_results[i]['rephrase'][0],device=device, fd=fd)
        # res = exact_evaluate.evaluate_a_sample(model_name,tokenizer,ori_model, edited_model, prompt=prompt, target_new=target_new,device=device, fd=fd)
        if args.editing_method == 'Z-ROME':
            edited_model.clean_hooks()
        result_dict["prompt"] = res["prompt"]
        result_dict["target_new"] = res["target_new"]
        result_dict["edit_match"] = res["exact_matching"] == "Edited" or res["exact_matching"] == "Both"
        result_dict["edit_ratio"] = res["correct_prediction_ratio_edited"]
        result_dict["prompt_target_edited"] = res["prompt_target_edited"]
        result_dict["prompt_target_ori"] = res["prompt_target_ori"]
        result_dict["fluency"] = res["ngram_entropy_edited"] if "ngram_entropy_edited" in res else 0
        if "rephrase" in pre_results[i]:
            result_dict["rephrase_fluency"] = rephrase_res["ngram_entropy_edited"] if "ngram_entropy_edited" in res else 0
            result_dict["rephrase_match"] = rephrase_res["exact_matching"] == "Edited" or rephrase_res["exact_matching"] == "Both"
            result_dict["rephrase_ratio"] = rephrase_res["correct_prediction_ratio_edited"]
        for evaluation_metric in all_evaluation_metrics:
            ress = exact_evaluate.single_metric_evaluate_post(evaluation_metric, datas[i]
                    , model_name,editor.tok, edited_model,pre_res = pre_results[i][evaluation_metric] 
                    , device=device, fd = fd, editing_method=args.editing_method, subject=subject, simplified=RES_SIMPLIFIED)
            matches_count = 0.
            ratio_count = 0.
            for res in ress:
                if "locality" in evaluation_metric: # Using metric name characters to judge, might be dangerous
                    matches_count += int(res["exact_matching"] == "Original" or res["exact_matching"] == "Both") 
                    ratio_count += res["unchange_prediction_ratio"]
                else:
                # if "portability" in evaluation_metric:
                    matches_count += int(res["exact_matching"] == "Edited" or res["exact_matching"] == "Both")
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
            print(f"Time consume of Method {args.editing_method} on data {i}: {one_time_consume}", file=fd)
        if i % 100 == 0 and i != 0:
            # Save every 100 data items
            result_df = pd.DataFrame.from_records(all_results)
            result_df.to_csv(output_path + "_df.tsv", index=False, sep="\t")

        if args.rollback and (i+1) % args.rollback_freq == 0:
            for roll_weights in reversed(all_roll_weights):
                editor.rollback(roll_weights, edited_model)
            all_roll_weights = []

    
    if fd is not None:
        print("|\n"*30, file=fd)
    result_df = pd.DataFrame.from_records(all_results)

    result_df.to_csv(output_path + "_df.tsv", index=False, sep="\t")
    
    # edited_model.save_pretrained(args.model_save_dir  + save_sub_dir + model_name + "/" + args.editing_method + "_rollbackat_" + str(args.rollback_freq) + "_" + DATA_PATH.split("/")[-1].split(".")[0], return_pt=True)


    # if fd is not None:
    #     print(f"Total time consume of Method {args.editing_method}: {total_time_consume}", file=fd)
    print(f"result saved to {output_path}")
    if output_path is not None:
        fd.close()

if __name__ == "__main__":
    main()
