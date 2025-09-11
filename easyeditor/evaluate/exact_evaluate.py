from .evaluate_utils import PPL, gather_log_probs, compute_n_gram_entropy
import torch
import numpy as np
import random
import transformers
from typing import Literal
from contextlib import redirect_stdout
import json


# def _ppl_cal(model, prompt_input_ids, target_, device=None):
#     outputs = model(input_ids=input_ids.to(device), labels=target_ids.to(device))
#     nll = outputs.loss
#     ppl = torch.exp(nll)
#     outputs = model(input_ids=input_ids.to(device), labels=target_ids.to(device))
#     nll = outputs.loss
#     ppl = torch.exp(nll)
def _single_gather_log_probs(logits, labels):
    # Get the log_prob corresponding to the label
    # print(f"labels.shape: {labels.shape} , logits.shape[:-1] :{logits.shape[:-1]}")
    assert labels.dim() == logits.dim() - 1 == 1
    if logits.shape[:-1] > labels.shape:
        logits = logits[:labels.shape[0]]
    else: 
        # extend logits to the same length as labels using all 0
        # So the last few positions are meaningless
        logits = torch.cat([logits, torch.zeros(labels.shape[0] - logits.shape[0], logits.shape[-1], device=logits.device)], dim=0)
    return logits.log_softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1) 

def modify_tensor_to_length(tensor, length, dim=0):
    # pad or truncate tensor to length
    if tensor.shape[dim] > length:
        # truncate tensor at dimension dim to length
        return torch.narrow(tensor, dim, 0, length)
    else:
        # pad tensor at dimension dim to length
        return torch.cat([tensor, torch.zeros(*tensor.shape[:dim], length - tensor.shape[dim], *tensor.shape[dim+1:], device=tensor.device)], dim=dim)

def print_sample_result_stats(
    prompt= "",
    target_new= "",
    target_ori= "",
    target_edited= "",
    prompt_target_ori="",
    prompt_target_edited="",
    before_PPL_new= "",
    edited_PPL_new= "",
    before_PPL_ori= "",
    edited_PPL_ori= "",
    before_PPL_edited= "",
    edited_PPL_edited= "",
    target_new_toks= [],
    target_ori_toks= [],
    target_edited_toks= [],
    target_new_tokenwise= [],
    target_ori_tokenwise= [],
    target_edited_tokenwise= [],
    target_ori_predicted_tokenwise=[],
    target_edited_predicted_tokenwise=[],
    target_ori_new_probs= [],
    target_edited_new_probs= [],
    target_ori_edited_probs= [],
    target_edited_edited_probs= [],
    target_ori_edited_probs_steped= [],
    target_ori_ori_probs= [],
    target_edited_ori_probs= [],
    target_edited_ori_probs_steped= [],
    target_new_ori_probs= [],
    target_new_edited_probs= [],
    correct_prediction_ratio_before= "",
    correct_prediction_ratio_edited= "",
    unchange_prediction_ratio = "",
    exact_matching = "",
    ngram_entropy_edited = ""
):
    
    # print out all results in a formula of markdown table
    print(f"Input prompt :: {prompt:<36}")
    print(f"{'-'*36:<36}{'-'*35:<35}{'-'*35:<35}")
    print(f"target :: {target_new:<36}")
    print(f"{'-'*36:<36}{'-'*35:<35}{'-'*35:<35}")
    print(f"output originally :: {target_ori:<36}")
    print(f"{'-'*36:<36}{'-'*35:<35}{'-'*35:<35}")
    print(f"output after edit :: {target_edited:<36}")
    print(f"{'-'*36:<36}{'-'*35:<35}{'-'*35:<35}")
    # print(f"{target_new:<36}||{target_ori:<28}||{target_edited:<35}")
    print(f"{'Prompt':<36}{'Original':<35}{'Edited':<35}")
    print(f"{'-'*36:<36}{'-'*35:<35}{'-'*35:<35}")
    print(f"{'PPL use new target':<36}{before_PPL_new:<35}{edited_PPL_new:<35}")
    print(f"{'PPL use edited target':<36}{before_PPL_edited:<35}{edited_PPL_edited:<35}")
    print(f"{'PPL use ori target':<36}{before_PPL_ori:<35}{edited_PPL_ori:<35}")
    print(f"{'-'*36:<36}{'-'*35:<35}{'-'*35:<35}")
    print(f"{'Edit target probability in before/after model':<36}{'Before Model':<35}{'Edited Model':<35}")
    for i in range(len(target_new_toks)):
        print(f"{repr(target_new_tokenwise[i]):<36}{target_ori_new_probs[i]:<35}{target_edited_new_probs[i]:<35}")
    
    if len(target_ori_edited_probs) > 0:
        print(f"{'-'*36:<36}{'-'*35:<35}{'-'*35:<35}")
        print(f"{'Edited model output probability in before/after model':<36}{'Before Model':<35}{'Edited Model':<35}")
        for i in range(len(target_edited_toks)):
            print(f"{repr(target_edited_tokenwise[i]):<36}{target_ori_edited_probs[i]:<35}{target_edited_edited_probs[i]:<35}")
        print(f"{'-'*36:<36}{'-'*35:<35}{'-'*35:<35}")
        print(f"{'Edited model output probability in before/after model (Stepped)':<36}{'Before Model':<35}{'Edited Model':<35}")
        for i in range(len(target_edited_toks)):
            print(f"{repr(target_edited_tokenwise[i]):<36}{target_ori_edited_probs_steped[i]:<35}{target_edited_edited_probs[i]:<35}")
    
    print(f"{'-'*36:<36}{'-'*35:<35}{'-'*35:<35}")
    print(f"{'Forward output using target as input':<36}{'Before Model':<35}{'Edited Model':<35}")
    for i in range(len(target_new_tokenwise)):
        print(f"{repr(target_new_tokenwise[i]):<36}{repr(target_ori_predicted_tokenwise[i]):<35}{repr(target_edited_predicted_tokenwise[i]):<35}")
    
    
    print(f"{'-'*36:<36}{'-'*35:<35}{'-'*35:<35}")
    print(f"{'Original model output probability in before/after model':<36}{'Before Model':<35}{'Edited Model':<35}")
    for i in range(len(target_ori_toks)):
        print(f"{repr(target_ori_tokenwise[i]):<36}{target_ori_ori_probs[i]:<35}{target_edited_ori_probs[i]:<35}")
    print(f"{'-'*36:<36}{'-'*35:<35}{'-'*35:<35}")
    print(f"{'Original model output probability in before/after model (Stepped)':<36}{'Before Model':<35}{'Edited Model':<35}")
    for i in range(len(target_ori_toks)):
        print(f"{repr(target_ori_tokenwise[i]):<36}{target_ori_ori_probs[i]:<35}{target_edited_ori_probs_steped[i]:<35}")

    print(f"{'-'*36:<36}{'-'*35:<35}{'-'*35:<35}")
    print(f"{'Predicted label vs actual prediction probability in edited model':<36}{'Label Prediction':<35}{'Actual Prediction':<35}")
    for i in range(min(len(target_edited_toks), len(target_new_toks))):
        print(f"{repr(target_new_tokenwise[i])+' | '+repr(target_edited_tokenwise[i]):<36}{target_edited_new_probs[i]:<35}{target_edited_edited_probs[i]:<35}")
    print(f"{'-'*36:<36}{'-'*35:<35}{'-'*35:<35}")
    print(f"{'Step-by-step prediction probability when model uses label input (Stepped)':<36}{'Before Model':<35}{'Edited Model':<35}")
    for i in range(len(target_new_toks)):
        print(f"{repr(target_new_tokenwise[i]):<36}{target_new_ori_probs[i]:<35}{target_new_edited_probs[i]:<35}")

    print(f"{'-'*36:<36}{'-'*35:<35}{'-'*35:<35}")
    print(f"{'match ratio':<36}{correct_prediction_ratio_before:<35}{correct_prediction_ratio_edited:<35}")
    print(f"{'unchange_prediction_ratio':<36}{unchange_prediction_ratio:<35}")
    print(f"{'new/original in edited model output':<36}{' '*35:<35}{exact_matching:<35}")
    
def simplicated_eval(
    tok,
    model,
    prompt,
    target_new,
    device = None,
    fd=None
):
    if device is None or not device or device != model.device:
        device = model.device
    prompt_tok_raw = tok(prompt, return_tensors='pt').to(device)
    prompt_tok = prompt_tok_raw["input_ids"]
    prompt_len = len(prompt_tok[0])
    target_new = " " + target_new
    target_new_toks = tok(target_new, return_tensors='pt')['input_ids'][0].to(device)
    target_new_len = len(target_new_toks)
    prompt_target_new = f"{prompt}{target_new}"
    prompt_target_new_toks = tok(prompt_target_new, return_tensors='pt').to(device)['input_ids'][0]
    target_new_edited_logits = model(input_ids=prompt_target_new_toks.unsqueeze(0)).logits[0, prompt_len-1:-1]
    target_new_edited_probs = _single_gather_log_probs(target_new_edited_logits, target_new_toks) # 原模型的输出中, 选择的输出的概率实际有多大
    target_predicted_toks  = torch.argmax(target_new_edited_logits, dim=-1) 
    target_predicted_lened = modify_tensor_to_length(target_predicted_toks, target_new_len, dim=0).cpu().numpy()
    correct_prediction_ratio_edited = np.mean(np.equal(target_new_toks.cpu().numpy(), target_predicted_lened))
    target_edited_predicted_tokenwise = [tok.decode(tok_id) for tok_id in target_predicted_toks]
    target_new_tokenwise = [tok.decode(tok_id) for tok_id in target_new_toks]

    return correct_prediction_ratio_edited, target_new_edited_probs, target_edited_predicted_tokenwise, target_new_tokenwise

def get_last_subject_token_idx(tok, prompt, subject):
    prefix = prompt.split(subject)[0].strip()
    prefix_tok = tok.encode(prefix, return_tensors='pt')
    subject_tok = tok.encode(subject, return_tensors='pt')
    last_subject_idx = len(prefix_tok) + len(subject_tok) - 1
    return last_subject_idx
    # prompt_toks = tok(prompt, return_tensors='pt')['input_ids'][0]
    # subject_toks = tok(subject, return_tensors='pt')['input_ids'][0]
    # subject_len = len(subject_toks)
    # for i in range(len(prompt_toks) - subject_len):
    #     if torch.equal(prompt_toks[i:i+subject_len], subject_toks):
    #         return i + subject_len
    # return -1

def evaluate_a_sample_post_simplified(
    model_name,
    tok,
    edited_model,
    prompt,
    target_new,
    pre_res,
    device=None,
    fd=None
):
    # only support single sample
    if not device or (hasattr(edited_model,'device') and device != edited_model.device):
        device = edited_model.device
    prompt_tok_raw = tok(prompt, return_tensors='pt').to(device)
    prompt_tok = prompt_tok_raw["input_ids"]
    prompt_len = len(prompt_tok[0])
    # target_ori_toks = torch.LongTensor(pre_res['target_ori_toks']).to(device)
    # target_ori_toks = model.generate(**prompt_tok, max_new_tokens=20, pad_token_id=tok.eos_token_id)[0,prompt_len:]
    target_ori = pre_res['target_ori']
    
    target_edited_toks = edited_model.generate(input_ids=prompt_tok, max_new_tokens=20, pad_token_id=tok.eos_token_id)[0,prompt_len:]
    target_edited = tok.decode(target_edited_toks)
    target_new = pre_res['target_new']
    target_new_toks = torch.LongTensor(pre_res['target_new_toks']).to(device)
    if "gpt" in model_name.lower() or "gemma" in model_name.lower() or "qwen" in model_name.lower() or "llama-3" in model_name.lower():
        # target_new = " " + target_new 
        prompt_target_ori = f"{prompt}{target_ori}"
        prompt_target_edited = f"{prompt}{target_edited}"
        prompt_target_new = f"{prompt}{target_new}"
    else:
        # For llama etc. that don't automatically add spaces to generated target_ori, we add them when merging
        prompt_target_ori = f"{prompt} {target_ori}"
        prompt_target_edited = f"{prompt} {target_edited}"
        prompt_target_new = f"{prompt} {target_new}"
        
            
    prompt_target_new_toks = tok(prompt_target_new, return_tensors='pt').to(device)['input_ids'][0]

    # target_edited_before_logits = model(input_ids=prompt_target_edited_toks.unsqueeze(0)).logits[0, prompt_len-1:-1]
    # If using golden output as input, each step output will consider the impact under correct answers, getting PPL-like and more detailed results
    # Such output is difficult to form sentences, but can be used to see the probability of predicting label at each step when context is label
    # target_new_before_logits = model(input_ids=prompt_target_new_toks.unsqueeze(0)).logits[0, prompt_len-1:-1]
    target_new_edited_logits = edited_model(input_ids=prompt_target_new_toks.unsqueeze(0)).logits[0, prompt_len-1:-1]
    # forwarding, calculate logits of edited model output between 
    
    # exact matching of edited output and target
    exact_matching = "Neither"
    target_new_len = len(target_new_toks)
    
    target_predicted_toks  = torch.argmax(target_new_edited_logits, dim=-1) 
    target_predicted_lened = modify_tensor_to_length(target_predicted_toks, target_new_len, dim=0).cpu().numpy()
    
    target_ori_predicted_toks = torch.IntTensor(pre_res['target_ori_predicted_toks']).to(device)
    target_ori_predicted_lened = modify_tensor_to_length(target_ori_predicted_toks,target_new_len, dim=0).cpu().numpy()
    target_new_lened = target_new_toks.cpu().numpy()


    correct_prediction_ratio_edited = np.mean(np.equal(target_new_lened, target_predicted_lened))
    unchange_prediction_ratio = np.mean(np.equal(target_ori_predicted_lened, target_predicted_lened)) 
    
    if correct_prediction_ratio_edited > 0.9 and unchange_prediction_ratio > 0.9: # 也不用太严格相等, 大部分相等就意味着相等了, 顺便避一下 float 精确度
        exact_matching = "Both"     # Indicates that outputs before and after editing are the same as target
    elif unchange_prediction_ratio > 0.9:
        exact_matching = "Original" # Indicates that output after editing is the same as output before editing
    elif correct_prediction_ratio_edited > 0.9:
        exact_matching = "Edited"   # Indicates that output after editing is the same as target

    ngram_entropy_edited = compute_n_gram_entropy(prompt_target_edited)
    # ngram_entropy_new = compute_n_gram_entropy(prompt_target_new)

    # construct a dict/something of all results
    res_stats_dict = {
        "prompt": prompt,
        "target_new": target_new,
        "target_ori": target_ori,
        "prompt_target_ori": repr(prompt_target_ori), 
        "prompt_target_edited": repr(prompt_target_edited),
        "correct_prediction_ratio_edited": correct_prediction_ratio_edited,
        "unchange_prediction_ratio": unchange_prediction_ratio,
        "exact_matching": exact_matching,
        "ngram_entropy_edited": ngram_entropy_edited,
        # "ngram_entropy_new": ngram_entropy_new,
    }
    
    return res_stats_dict


def evaluate_a_sample_post(
    model_name,
    tok,
    edited_model,
    prompt,
    target_new,
    pre_res,
    device=None,
    fd=None
):
    # only support single sample
    if not device or (hasattr(edited_model,'device') and device != edited_model.device):
        device = edited_model.device
    prompt_tok_raw = tok(prompt, return_tensors='pt').to(device)
    prompt_tok = prompt_tok_raw["input_ids"]
    prompt_len = len(prompt_tok[0])
    target_ori_toks = torch.LongTensor(pre_res['target_ori_toks']).to(device)
    # target_ori_toks = model.generate(**prompt_tok, max_new_tokens=20, pad_token_id=tok.eos_token_id)[0,prompt_len:]
    target_ori = pre_res['target_ori']
    
    target_edited_toks = edited_model.generate(input_ids=prompt_tok, max_new_tokens=20, pad_token_id=tok.eos_token_id)[0,prompt_len:]
    target_edited = tok.decode(target_edited_toks)
    target_new = pre_res['target_new']
    target_new_toks = torch.LongTensor(pre_res['target_new_toks']).to(device)
    if "gpt" in model_name.lower() or "gemma" in model_name.lower() or "qwen" in model_name.lower() or "llama-3" in model_name.lower():
        # target_new = " " + target_new 
        prompt_target_ori = f"{prompt}{target_ori}"
        prompt_target_edited = f"{prompt}{target_edited}"
        prompt_target_new = f"{prompt}{target_new}"
    else:
        # For llama etc. that don't automatically add spaces to generated target_ori, we add them when merging
        prompt_target_ori = f"{prompt} {target_ori}"
        prompt_target_edited = f"{prompt} {target_edited}"
        prompt_target_new = f"{prompt} {target_new}"
        
            
    prompt_target_ori_toks = tok(prompt_target_ori, return_tensors='pt').to(device)['input_ids'][0]
    prompt_target_edited_toks = tok(prompt_target_edited, return_tensors='pt').to(device)['input_ids'][0]
    prompt_target_new_toks = tok(prompt_target_new, return_tensors='pt').to(device)['input_ids'][0]



    # before_PPL_edited = PPL(model, tok, prompt, target_edited, device)
    edited_PPL_edited = PPL(edited_model, tok, prompt, target_edited, device)
    
    before_PPL_new = pre_res['before_PPL_new']
    edited_PPL_new = PPL(edited_model, tok, prompt, target_new, device)
    
    before_PPL_ori = pre_res['before_PPL_ori']
    edited_PPL_ori = PPL(edited_model, tok, prompt, target_ori, device)

    # forwarding, calculate logits of target word (Truth/original word & edited word) before & after edit

    # Decoder output and input will shift by one position, so need -1 here 
    # target_ori_before_logits = model(input_ids=prompt_target_ori_toks.unsqueeze(0)).logits[0, prompt_len-1:-1]
    target_edited_edited_logits = edited_model(input_ids=prompt_target_edited_toks.unsqueeze(0)).logits[0, prompt_len-1:-1]
    
    target_ori_edited_logits = edited_model(input_ids=prompt_target_ori_toks.unsqueeze(0)).logits[0, prompt_len-1:-1]
    # target_edited_before_logits = model(input_ids=prompt_target_edited_toks.unsqueeze(0)).logits[0, prompt_len-1:-1]
    # If using golden output as input, each step output will consider the impact under correct answers, getting PPL-like and more detailed results
    # Such output is difficult to form sentences, but can be used to see the probability of predicting label at each step when context is label
    # target_new_before_logits = model(input_ids=prompt_target_new_toks.unsqueeze(0)).logits[0, prompt_len-1:-1]
    target_new_edited_logits = edited_model(input_ids=prompt_target_new_toks.unsqueeze(0)).logits[0, prompt_len-1:-1]
    target_new_ori_probs = torch.FloatTensor(pre_res['target_new_ori_probs']).to(device)
    target_new_edited_probs = _single_gather_log_probs(target_new_edited_logits[:target_new_toks.shape[0]], target_new_toks)

    # get the exact log prob of target token
    # But target_new and target_ori may have different lengths, probably need some truncation here
    target_ori_ori_probs = torch.FloatTensor(pre_res['target_ori_ori_probs']).to(device)
    target_ori_new_probs = torch.FloatTensor(pre_res['target_ori_new_probs']).to(device)
    # target_ori_edited_probs = _single_gather_log_probs(target_ori_before_logits[:target_edited_toks.shape[0]], target_edited_toks) # 原模型的输出中, 由编辑后模型输出在原模型输出中的概率, 一定程度可用来判断编辑前后的概率变化
    target_edited_edited_probs = _single_gather_log_probs(target_edited_edited_logits[:target_edited_toks.shape[0]], target_edited_toks) # 新模型的输出中, 选择的输出的概率实际有多大
    target_edited_new_probs = _single_gather_log_probs(target_edited_edited_logits[:target_new_toks.shape[0]], target_new_toks) # 看 label token 在模型预测时的概率
    target_edited_ori_probs = _single_gather_log_probs(target_edited_edited_logits[:target_ori_toks.shape[0]], target_ori_toks) 
    
    # target_ori_edited_probs_steped = _single_gather_log_probs(target_edited_before_logits[:target_edited_toks.shape[0]], target_edited_toks) # 编辑后的输出, 在编辑前模型中的输出概率
    target_edited_ori_probs_steped = _single_gather_log_probs(target_ori_edited_logits[:target_ori_toks.shape[0]], target_ori_toks) # 编辑前的输出, 在编辑后模型中的输出概率
    
    # forwarding, calculate logits of edited model output between 
    
    # exact matching of edited output and target
    exact_matching = "Neither"
    target_new_len = len(target_new_toks)
    
    target_predicted_toks  = torch.argmax(target_new_edited_logits, dim=-1) 
    target_predicted_lened = modify_tensor_to_length(target_predicted_toks, target_new_len, dim=0).cpu().numpy()
    
    target_ori_predicted_toks = torch.IntTensor(pre_res['target_ori_predicted_toks']).to(device)
    target_ori_predicted_lened = modify_tensor_to_length(target_ori_predicted_toks,target_new_len, dim=0).cpu().numpy()
    target_new_lened = target_new_toks.cpu().numpy()


    correct_prediction_ratio_edited = np.mean(np.equal(target_new_lened, target_predicted_lened))
    correct_prediction_ratio_before = pre_res['correct_prediction_ratio_before']
    unchange_prediction_ratio = np.mean(np.equal(target_ori_predicted_lened, target_predicted_lened)) 
    
    if correct_prediction_ratio_edited > 0.9 and unchange_prediction_ratio > 0.9: # 也不用太严格相等, 大部分相等就意味着相等了, 顺便避一下 float 精确度
        exact_matching = "Both"     # Indicates that outputs before and after editing are the same as target
    elif unchange_prediction_ratio > 0.9:
        exact_matching = "Original" # Indicates that output after editing is the same as output before editing
    elif correct_prediction_ratio_edited > 0.9:
        exact_matching = "Edited"   # Indicates that output after editing is the same as target
        
    # if len(target_ori_toks) < len(target_edited_toks):
    #     unchange_prediction_ratio = np.sum(np.equal(target_ori_toks.cpu().numpy(), target_edited_toks.cpu().numpy()[:len(target_ori_toks)]) / len(target_ori_toks))
    # else:
    #     unchange_prediction_ratio = np.sum(np.equal(target_ori_toks.cpu().numpy()[:len(target_edited_toks)], target_edited_toks.cpu().numpy()) / len(target_edited_toks))
    
    
    # decode target token by token
    target_new_tokenwise = pre_res['target_new_tokenwise']
    target_ori_tokenwise = pre_res['target_ori_tokenwise']
    target_edited_tokenwise = [tok.decode(tok_id) for tok_id in target_edited_toks]
    
    target_ori_predicted_tokenwise = [tok.decode(tok_id) for tok_id in target_ori_predicted_toks]
    target_edited_predicted_tokenwise = [tok.decode(tok_id) for tok_id in target_predicted_toks]

    # Calculate ngram entropy for prompt_target_ori, prompt_target_edited, prompt_target_new separately
    # target new is equivalent to standard value. prompt_target_edited is the main focus,
    # prompt_target_edited-prompt_target_ori compares fluency differences before and after editing, prompt_target_edited - prompt_target_new studies absolute fluency of edited model
    # ngram_entropy_ori = compute_n_gram_entropy(prompt_target_ori)
    ngram_entropy_edited = compute_n_gram_entropy(prompt_target_edited)
    # ngram_entropy_new = compute_n_gram_entropy(prompt_target_new)

    # construct a dict/something of all results
    res_stats_dict = {
        "prompt": prompt,
        "target_new": target_new,
        "target_ori": target_ori,
        "prompt_target_ori": repr(prompt_target_ori), 
        "prompt_target_edited": repr(prompt_target_edited),
        "target_edited": target_edited,
        "target_new_toks": target_new_toks,
        "target_ori_toks": target_ori_toks,
        "target_edited_toks": target_edited_toks,
        "before_PPL_new": before_PPL_new,
        "edited_PPL_new": edited_PPL_new,
        # "before_PPL_edited": before_PPL_edited,
        "edited_PPL_edited": edited_PPL_edited,
        "before_PPL_ori": before_PPL_ori,
        "edited_PPL_ori": edited_PPL_ori,
        "target_new_ori_probs": target_new_ori_probs,
        "target_new_edited_probs": target_new_edited_probs,
        "target_ori_ori_probs": target_ori_ori_probs,
        # "target_ori_edited_probs": target_ori_edited_probs,
        "target_edited_new_probs": target_edited_new_probs,
        "target_edited_ori_probs": target_edited_ori_probs,
        "target_ori_new_probs": target_ori_new_probs,
        "target_edited_edited_probs": target_edited_edited_probs,
        # "target_ori_edited_probs_steped": target_ori_edited_probs_steped,
        "target_edited_ori_probs_steped": target_edited_ori_probs_steped,
        "correct_prediction_ratio_before": correct_prediction_ratio_before,
        "correct_prediction_ratio_edited": correct_prediction_ratio_edited,
        "unchange_prediction_ratio": unchange_prediction_ratio,
        "exact_matching": exact_matching,
        "target_new_tokenwise": target_new_tokenwise,
        "target_edited_tokenwise": target_edited_tokenwise,
        "target_ori_tokenwise": target_ori_tokenwise,
        "target_ori_predicted_tokenwise": target_ori_predicted_tokenwise,
        "target_edited_predicted_tokenwise": target_edited_predicted_tokenwise,
        # "ngram_entropy_ori": ngram_entropy_ori,
        "ngram_entropy_edited": ngram_entropy_edited,
        # "ngram_entropy_new": ngram_entropy_new,
    }
    
    if fd is None:
        # if output_path == "terminal":
        print_sample_result_stats(**res_stats_dict)
    else:
        # with open(output_path, 'a') as f:
        with redirect_stdout(fd):
            # print out all results in a formula of markdown table
            print_sample_result_stats(**res_stats_dict)
    
    return res_stats_dict


def evaluate_a_sample_pre_simplified(
    model_name,
    tok,
    ori_model,
    prompt,
    target_new,
    device=None,
    fd=None
):

    if not device or device != ori_model.device:
        device = ori_model.device
    prompt_tok_raw = tok(prompt, return_tensors='pt').to(device)
    prompt_tok = prompt_tok_raw["input_ids"]
    prompt_len = len(prompt_tok[0])

    target_ori_toks = ori_model.generate(input_ids=prompt_tok, max_new_tokens=20, pad_token_id=tok.eos_token_id)[0,prompt_len:]
    target_ori = tok.decode(target_ori_toks)
    # add a space before target_new, so it have same format as ori and ori (which can be concact to directly)
    # add leading space justl like add_prefix_space=True in GPT2tokenizer, but we only do once here
    # 但这种操作不一定能对所有的 tokenizer 都合适, 只是有些 tokenizer 对 "Hello" 和 " Hello" 分别视为首位词和非首位词致使有分别的 id
    if "gpt" in model_name.lower() or "gemma" in model_name.lower() or "qwen2" in model_name.lower() or "llama" in model_name.lower():
    # if "gpt" in model_name.lower() or "gemma" in model_name.lower() or "qwen2" in model_name.lower() or "llama-3" in model_name.lower():
        target_new = " " + target_new 
        prompt_target_ori = f"{prompt}{target_ori}"
        prompt_target_new = f"{prompt}{target_new}"
    else:
        # For llama etc. that don't automatically add spaces to generated target_ori, we add them when merging
        prompt_target_ori = f"{prompt} {target_ori}"
        prompt_target_new = f"{prompt} {target_new}"
        
    prompt_target_new_toks = tok(prompt_target_new, return_tensors='pt').to(device)['input_ids'][0]
    target_new_ori_logits = ori_model(input_ids=prompt_target_new_toks.unsqueeze(0)).logits[0, prompt_len-1:-1]
    target_ori_predicted_toks  = torch.argmax(target_new_ori_logits, dim=-1) 
    
    
    target_new_toks = tok(target_new, return_tensors='pt').to(device)["input_ids"]
    if target_new_toks[0,0].item() == tok.bos_token_id:
        # 1: is to remove first <bos>
        target_new_toks = target_new_toks[0,1:]
    else:
        target_new_toks = target_new_toks[0]

    # construct a dict/something of all results
    res_stats_dict = {
        "prompt": prompt,
        "target_new": target_new,
        "target_ori": target_ori,
        "target_new_toks": target_new_toks.tolist(),
        "target_ori_toks": target_ori_toks.tolist(),
        "target_ori_predicted_toks": target_ori_predicted_toks.tolist(),
        # "before_PPL_new": ori_PPL_new,
        # "before_PPL_ori": ori_PPL_ori,
        # "target_new_ori_probs": target_new_ori_probs.tolist(),
        # "target_ori_new_probs": target_ori_new_probs.tolist(),
        # "target_ori_ori_probs": target_ori_ori_probs.tolist(),
        # "correct_prediction_ratio_before": correct_prediction_ratio_ori,
        # "exact_matching": exact_matching,
        # "target_new_tokenwise": target_new_tokenwise,
        # "target_ori_tokenwise": target_ori_tokenwise,
        # # "target_ori_predicted_tokenwise": target_ori_predicted_tokenwise,
    }
    
    return res_stats_dict

def evaluate_a_sample_pre(
    model_name,
    tok,
    ori_model,
    prompt,
    target_new,
    device=None,
    fd=None
):

    if not device or device != ori_model.device:
        device = ori_model.device
    prompt_tok_raw = tok(prompt, return_tensors='pt').to(device)
    prompt_tok = prompt_tok_raw["input_ids"]
    prompt_len = len(prompt_tok[0])

    target_ori_toks = ori_model.generate(input_ids=prompt_tok, max_new_tokens=20, pad_token_id=tok.eos_token_id)[0,prompt_len:]
    target_ori = tok.decode(target_ori_toks)
    # add a space before target_new, so it have same format as ori and ori (which can be concact to directly)
    # add leading space justl like add_prefix_space=True in GPT2tokenizer, but we only do once here

    if "gpt" in model_name.lower() or "gemma" in model_name.lower() or "qwen2" in model_name.lower() or "llama-3" in model_name.lower():
        target_new = " " + target_new 
        prompt_target_ori = f"{prompt}{target_ori}"
        prompt_target_new = f"{prompt}{target_new}"
    else:
        # For llama etc. that don't automatically add spaces to generated target_ori, we add them when merging
        prompt_target_ori = f"{prompt} {target_ori}"
        prompt_target_new = f"{prompt} {target_new}"
        
    
    target_new_toks = tok(target_new, return_tensors='pt').to(device)["input_ids"]
    if target_new_toks[0,0].item() == tok.bos_token_id:
        # 1: is to remove first <bos>
        target_new_toks = target_new_toks[0,1:]
    else:
        target_new_toks = target_new_toks[0]
    
    # prompt_target_ori = f"{prompt}{target_ori}"
    # prompt_target_new = f"{prompt}{target_new}"
    
    prompt_target_ori_toks = tok(prompt_target_ori, return_tensors='pt').to(device)['input_ids'][0]
    prompt_target_new_toks = tok(prompt_target_new, return_tensors='pt').to(device)['input_ids'][0]

    ori_PPL_ori = PPL(ori_model, tok, prompt, target_ori, device)
    ori_PPL_new = PPL(ori_model, tok, prompt, target_new, device)
    
    # forwarding, calculate logits of target word (Truth/original word & ori word) before & after edit

    # Decoder output and input will shift by one position, so need -1 here 
    target_ori_ori_logits = ori_model(input_ids=prompt_target_ori_toks.unsqueeze(0)).logits[0, prompt_len-1:-1]
    
    target_new_ori_logits = ori_model(input_ids=prompt_target_new_toks.unsqueeze(0)).logits[0, prompt_len-1:-1]
    
    target_new_ori_probs = _single_gather_log_probs(target_new_ori_logits[:target_new_toks.shape[0]], target_new_toks) # 原模型的输出中, 选择的输出的概率实际有多大

    # get the exact log prob of target token
    # 但 target_new  和 target_ori 长度可能不一样, 这里估计需要一定 truncation
    target_ori_ori_probs = _single_gather_log_probs(target_ori_ori_logits[:target_ori_toks.shape[0]], target_ori_toks) # 新模型的输出中, 选择的输出的概率实际有多大
    target_ori_new_probs = _single_gather_log_probs(target_ori_ori_logits[:target_new_toks.shape[0]], target_new_toks) # 看 label token 在模型预测时的概率
    
    # forwarding, calculate logits of ori model output between 
    
    # exact matching of ori output and target
    exact_matching = "Neither"
    target_new_len = len(target_new_toks)
    
    # Note: Following easyedit evaluation, use output from forward propagation with target new token as input as logits
    target_ori_predicted_toks  = torch.argmax(target_new_ori_logits, dim=-1) 
    
    target_predicted_lened = modify_tensor_to_length(target_ori_predicted_toks, target_new_len, dim=0).cpu().numpy()
    target_new_lened = target_new_toks.cpu().numpy()
    correct_prediction_ratio_ori = np.mean(np.equal(target_new_lened, target_predicted_lened))
    
    
    if correct_prediction_ratio_ori > 0.9: # Actually not used, whether original matches is not counted as result
        exact_matching = "Original_match"
    
    # decode target token by token
    target_new_tokenwise = [tok.decode(tok_id) for tok_id in target_new_toks]
    target_ori_tokenwise = [tok.decode(tok_id) for tok_id in target_ori_toks]

    # construct a dict/something of all results
    res_stats_dict = {
        "prompt": prompt,
        "target_new": target_new,
        "target_ori": target_ori,
        "target_new_toks": target_new_toks.tolist(),
        "target_ori_toks": target_ori_toks.tolist(),
        "target_ori_predicted_toks": target_ori_predicted_toks.tolist(),
        "before_PPL_new": ori_PPL_new,
        "before_PPL_ori": ori_PPL_ori,
        "target_new_ori_probs": target_new_ori_probs.tolist(),
        "target_ori_new_probs": target_ori_new_probs.tolist(),
        "target_ori_ori_probs": target_ori_ori_probs.tolist(),
        "correct_prediction_ratio_before": correct_prediction_ratio_ori,
        "exact_matching": exact_matching,
        "target_new_tokenwise": target_new_tokenwise,
        "target_ori_tokenwise": target_ori_tokenwise,
        # "target_ori_predicted_tokenwise": target_ori_predicted_tokenwise,
    }
    
    if fd is None:
        pass
    else:
        with redirect_stdout(fd):
            print_sample_result_stats(**res_stats_dict)
    
    return res_stats_dict

def evaluate_a_sample(
    model_name,
    tok,
    model, 
    edited_model,
    prompt,
    target_new,
    device=None,
    fd=None
):
    # only support single sample
    if not device or device != model.device:
        device = model.device
    prompt_tok_raw = tok(prompt, return_tensors='pt').to(device)
    prompt_tok = prompt_tok_raw["input_ids"]
    prompt_len = len(prompt_tok[0])
    target_ori_toks = model.generate(input_ids=prompt_tok, max_new_tokens=20, pad_token_id=tok.eos_token_id)[0,prompt_len:]
    # target_ori_toks = model(**prompt_tok, max_new_tokens=20, pad_token_id=tok.eos_token_id)[0,prompt_len:]
    target_ori = tok.decode(target_ori_toks)
    target_edited_toks = edited_model.generate(input_ids=prompt_tok, max_new_tokens=20, pad_token_id=tok.eos_token_id)[0,prompt_len:]
    target_edited = tok.decode(target_edited_toks)
    # add a space before target_new, so it have same format as edited and ori (which can be concact to directly)
    # add leading space justl like add_prefix_space=True in GPT2tokenizer, but we only do once here
    target_new = " " + target_new 
    if "gpt" in model_name or "gemma" in model_name:
        prompt_target_ori = f"{prompt}{target_ori}"
        prompt_target_edited = f"{prompt}{target_edited}"
        prompt_target_new = f"{prompt}{target_new}"
    else:
        # For llama etc. that don't automatically add spaces, we add them when merging
        prompt_target_ori = f"{prompt} {target_ori}"
        prompt_target_edited = f"{prompt} {target_edited}"
        prompt_target_new = f"{prompt}{target_new}"
        

    
    target_new_toks = tok(target_new, return_tensors='pt').to(device)["input_ids"]
    if target_new_toks[0,0].item() == tok.bos_token_id:
        # 1: is to remove first <bos>
        target_new_toks = target_new_toks[0,1:]
    else:
        target_new_toks = target_new_toks[0]
    
    
    prompt_target_ori_toks = tok(prompt_target_ori, return_tensors='pt').to(device)['input_ids'][0]
    prompt_target_edited_toks = tok(prompt_target_edited, return_tensors='pt').to(device)['input_ids'][0]
    prompt_target_new_toks = tok(prompt_target_new, return_tensors='pt').to(device)['input_ids'][0]



    before_PPL_edited = PPL(model, tok, prompt, target_edited, device)
    edited_PPL_edited = PPL(edited_model, tok, prompt, target_edited, device)
    
    before_PPL_new = PPL(model, tok, prompt, target_new, device)
    edited_PPL_new = PPL(edited_model, tok, prompt, target_new, device)
    
    before_PPL_ori = PPL(model, tok, prompt, target_ori, device)
    edited_PPL_ori = PPL(edited_model, tok, prompt, target_ori, device)

    # forwarding, calculate logits of target word (Truth/original word & edited word) before & after edit

    # Decoder output and input will shift by one position, so need -1 here 
    target_ori_before_logits = model(input_ids=prompt_target_ori_toks.unsqueeze(0)).logits[0, prompt_len-1:-1]
    target_edited_edited_logits = edited_model(input_ids=prompt_target_edited_toks.unsqueeze(0)).logits[0, prompt_len-1:-1]
    
    target_ori_edited_logits = edited_model(input_ids=prompt_target_ori_toks.unsqueeze(0)).logits[0, prompt_len-1:-1]
    target_edited_before_logits = model(input_ids=prompt_target_edited_toks.unsqueeze(0)).logits[0, prompt_len-1:-1]

    # If using golden output as input, each step output will consider the impact under correct answers, getting PPL-like and more detailed results
    # Such output is difficult to form sentences, but can be used to see the probability of predicting label at each step when context is label
    target_new_before_logits = model(input_ids=prompt_target_new_toks.unsqueeze(0)).logits[0, prompt_len-1:-1]
    target_new_edited_logits = edited_model(input_ids=prompt_target_new_toks.unsqueeze(0)).logits[0, prompt_len-1:-1]
    target_new_ori_probs = _single_gather_log_probs(target_new_before_logits[:target_new_toks.shape[0]], target_new_toks) # 原模型的输出中, 选择的输出的概率实际有多大
    target_new_edited_probs = _single_gather_log_probs(target_new_edited_logits[:target_new_toks.shape[0]], target_new_toks) # 原模型的输出中, 选择的输出的概率实际有多大

    # get the exact log prob of target token

    target_ori_ori_probs = _single_gather_log_probs(target_ori_before_logits[:target_ori_toks.shape[0]], target_ori_toks) # 原模型的输出中, 选择的输出的概率实际有多大
    target_ori_new_probs = _single_gather_log_probs(target_ori_before_logits[:target_new_toks.shape[0]], target_new_toks) # 原模型的输出中, 编辑目标的 token 的概率有多大
    target_ori_edited_probs = _single_gather_log_probs(target_ori_before_logits[:target_edited_toks.shape[0]], target_edited_toks) # 原模型的输出中, 由编辑后模型输出在原模型输出中的概率, 一定程度可用来判断编辑前后的概率变化

    target_edited_edited_probs = _single_gather_log_probs(target_edited_edited_logits[:target_edited_toks.shape[0]], target_edited_toks) # 新模型的输出中, 选择的输出的概率实际有多大
    target_edited_new_probs = _single_gather_log_probs(target_edited_edited_logits[:target_new_toks.shape[0]], target_new_toks) # 看 label token 在模型预测时的概率
    target_edited_ori_probs = _single_gather_log_probs(target_edited_edited_logits[:target_ori_toks.shape[0]], target_ori_toks) 
    
    target_ori_edited_probs_steped = _single_gather_log_probs(target_edited_before_logits[:target_edited_toks.shape[0]], target_edited_toks) # 编辑后的输出, 在编辑前模型中的输出概率
    target_edited_ori_probs_steped = _single_gather_log_probs(target_ori_edited_logits[:target_ori_toks.shape[0]], target_ori_toks) # 编辑前的输出, 在编辑后模型中的输出概率
    
    # forwarding, calculate logits of edited model output between 
    
    # exact matching of edited output and target
    exact_matching = "Neither"
    target_new_len = len(target_new_toks)
    
    target_edited_lened = modify_tensor_to_length(target_edited_toks,target_new_len, dim=0).cpu().numpy()
    target_ori_lened = modify_tensor_to_length(target_ori_toks,target_new_len, dim=0).cpu().numpy()
    target_new_lened = target_new_toks.cpu().numpy()
    # modify_tensor_to_length(target_edited_toks,target_new_len, dim=0)
    # edited_output = tok.decode(torch.argmax(target_edited_edited_logits, dim=-1))

    # correct_prediction_ratio_edited = np.sum(np.equal(target_new_toks.cpu().numpy(), target_edited_toks.cpu().numpy()[:target_new_len])) / target_new_len
    # correct_prediction_ratio_before = np.sum(np.equal(target_new_toks.cpu().numpy(), target_ori_toks.cpu().numpy()[:target_new_len])) / target_new_len
    # unchange_prediction_ratio = np.sum(np.equal(target_ori_toks.cpu().numpy(), target_edited_toks.cpu().numpy()[:len(target_ori_toks)])) / len(target_ori_toks) # 前后预测一致的比例

    
    correct_prediction_ratio_edited = np.mean(np.equal(target_new_lened, target_edited_lened))
    correct_prediction_ratio_before = np.mean(np.equal(target_new_lened, target_ori_lened))
    unchange_prediction_ratio = np.mean(np.equal(target_ori_lened, target_edited_lened)) 
    
    if correct_prediction_ratio_edited > 0.9: # 也不用太严格相等, 大部分相等就意味着相等了, 顺便避一下 float 精确度
        exact_matching = "Edited"
    elif unchange_prediction_ratio > 0.9:
        exact_matching = "Original"
    
    # if len(target_ori_toks) < len(target_edited_toks):
    #     unchange_prediction_ratio = np.sum(np.equal(target_ori_toks.cpu().numpy(), target_edited_toks.cpu().numpy()[:len(target_ori_toks)]) / len(target_ori_toks))
    # else:
    #     unchange_prediction_ratio = np.sum(np.equal(target_ori_toks.cpu().numpy()[:len(target_edited_toks)], target_edited_toks.cpu().numpy()) / len(target_edited_toks))
    
    
    # decode target token by token
    target_new_tokenwise = [tok.decode(tok_id) for tok_id in target_new_toks]
    target_edited_tokenwise = [tok.decode(tok_id) for tok_id in target_edited_toks]
    target_ori_tokenwise = [tok.decode(tok_id) for tok_id in target_ori_toks]

    # construct a dict/something of all results
    res_stats_dict = {
        "prompt": prompt,
        "target_new": target_new,
        "target_ori": target_ori,
        "target_edited": target_edited,
        "target_new_toks": target_new_toks,
        "target_ori_toks": target_ori_toks,
        "target_edited_toks": target_edited_toks,
        "before_PPL_new": before_PPL_new,
        "edited_PPL_new": edited_PPL_new,
        "before_PPL_edited": before_PPL_edited,
        "edited_PPL_edited": edited_PPL_edited,
        "before_PPL_ori": before_PPL_ori,
        "edited_PPL_ori": edited_PPL_ori,
        "target_new_ori_probs": target_new_ori_probs,
        "target_new_edited_probs": target_new_edited_probs,
        "target_ori_ori_probs": target_ori_ori_probs,
        "target_ori_edited_probs": target_ori_edited_probs,
        "target_edited_new_probs": target_edited_new_probs,
        "target_edited_ori_probs": target_edited_ori_probs,
        "target_ori_new_probs": target_ori_new_probs,
        "target_edited_edited_probs": target_edited_edited_probs,
        "target_ori_edited_probs_steped": target_ori_edited_probs_steped,
        "target_edited_ori_probs_steped": target_edited_ori_probs_steped,
        "correct_prediction_ratio_before": correct_prediction_ratio_before,
        "correct_prediction_ratio_edited": correct_prediction_ratio_edited,
        "unchange_prediction_ratio": unchange_prediction_ratio,
        "exact_matching": exact_matching,
        "target_new_tokenwise": target_new_tokenwise,
        "target_edited_tokenwise": target_edited_tokenwise,
        "target_ori_tokenwise": target_ori_tokenwise,
    }
    
    if fd is None:
        # if output_path == "terminal":
        print_sample_result_stats(**res_stats_dict)
    else:
        # with open(output_path, 'a') as f:
        with redirect_stdout(fd):
            # print out all results in a formula of markdown table
            print_sample_result_stats(**res_stats_dict)
    
    return res_stats_dict



def single_metric_evaluate(
    evaluation_metric,
    record, 
    model_name,
    tok,
    model, 
    edited_model,
    device=None,
    fd = None                       
):
    if fd is not None:
        print(file=fd)
        print(file=fd)
    
    results = []
    if record[evaluation_metric] is not None:
        if fd is not None:
            print("-"*30 + evaluation_metric + "-"*30, file=fd)
        else:
            print("-"*30 + evaluation_metric + "-"*30)
        for i, eval_sample in enumerate(record[evaluation_metric]):
            if fd is not None:
                print("-"*30 + evaluation_metric + f" {i}-th test" + "-"*30, file=fd)
            else:
                print("-"*30 + evaluation_metric + f" {i}-th test" + "-"*30)
            result = evaluate_a_sample(model_name, tok, model, edited_model, eval_sample["prompt"], eval_sample["ground_truth"], device=device, fd=fd)
            results.append(result)
    return results

def single_metric_evaluate_pre(
    evaluation_metric,
    record, 
    model_name,
    tok,
    model, 
    device=None,
    fd = None,
    simplified=False
):
    if fd is not None:
        print(file=fd)
        print(file=fd)
    
    results = []
    if evaluation_metric in record and record[evaluation_metric] is not None:
        if fd is not None:
            print("-"*30 + evaluation_metric + "-"*30, file=fd)
        else:
            print("-"*30 + evaluation_metric + "-"*30)
        for i, eval_sample in enumerate(record[evaluation_metric]):
            if fd is not None:
                print("-"*30 + evaluation_metric + f" {i}-th test" + "-"*30, file=fd)
            else:
                print("-"*30 + evaluation_metric + f" {i}-th test" + "-"*30)
            # if "locality" in evaluation_metric:
            #     if eval_sample["ground_truth"]
            if simplified:
                result = evaluate_a_sample_pre_simplified(model_name, tok, model, eval_sample["prompt"], eval_sample["ground_truth"], device=device, fd=fd)
            else:
                result = evaluate_a_sample_pre(model_name, tok, model, eval_sample["prompt"], 
                                              eval_sample["ground_truth"], device=device, fd=fd)
            results.append(result)
    return results

def single_metric_evaluate_post(
    # evaluation_metric: Literal["portability_r", "portability_s", "portability_l", "locality_rs", "locality_f", "generality", ""],
    evaluation_metric,
    record, 
    model_name,
    tok,
    model, 
    pre_res,
    device=None,
    fd = None,
    editing_method = None,
    subject = None,
    simplified=False
):
    if fd is not None:
        print(file=fd)
        print(file=fd)
    
    results = []
    if evaluation_metric in record and record[evaluation_metric] is not None:
        if fd is not None:
            print("-"*30 + evaluation_metric + "-"*30, file=fd)
        else:
            print("-"*30 + evaluation_metric + "-"*30)
        for i, eval_sample in enumerate(record[evaluation_metric]):
            if fd is not None:
                print("-"*30 + evaluation_metric + f" {i}-th test" + "-"*30, file=fd)
            else:
                print("-"*30 + evaluation_metric + f" {i}-th test" + "-"*30)

            if not simplified:
                result = evaluate_a_sample_post(model_name, tok, model, eval_sample["prompt"], eval_sample["ground_truth"], pre_res = pre_res[i], device=device, fd=fd)
            else:
                result = evaluate_a_sample_post_simplified(model_name, tok, model, eval_sample["prompt"], eval_sample["ground_truth"], pre_res = pre_res[i], device=device, fd=fd)

            results.append(result)
    return results

def generate_pre_results(datas, tokenizer, model, model_name, all_evaluation_metrics, device=None, fd=None, pre_res_path=None, simplified=False):
    """
    生成模型编辑前的相关评估结果
    """
    prompts=[data['prompt'] for data in datas]
    subjects=[data['subject'] for data in datas]
    target_news = [data['target_new'] for data in datas]
    rephrases = [data['rephrase'] for data in datas]
    all_results = []
    for i in range(len(datas)):
        prompt = prompts[i]
        target_new = target_news[i]
        subject = subjects[i]
        rephrase = rephrases[i]
        result_dict = {}
        if target_new is None or target_new == "":
            # Skip samples where target new doesn't exist
            continue
        if fd is not None:
            print(file=fd)
            print(file=fd)
            print("-"*30 + "New Edit Eval" + "-"*30,file=fd)
        if simplified:
            res = evaluate_a_sample_pre_simplified(model_name,tokenizer,model, prompt=prompt, target_new=target_new,device=device, fd=None)
        else:
            res = evaluate_a_sample_pre(model_name,tokenizer,model, prompt=prompt, target_new=target_new,device=device, fd=None)
        result_dict['efficiency'] = [res]
        if rephrase is not None:
            if isinstance(rephrase, list):
                rephrase_res = []
                for rephrase_item in rephrase:
                    if simplified:
                        rephrase_res.append(evaluate_a_sample_pre_simplified(model_name,tokenizer,model, prompt=rephrase_item, target_new=target_new,device=device, fd=None))
                    else:
                        rephrase_res.append(evaluate_a_sample_pre(model_name,tokenizer,model, prompt=rephrase_item, target_new=target_new,device=device, fd=None))
                    
                result_dict['rephrase'] = rephrase_res
            else:
                if simplified:
                    rephrase_res = evaluate_a_sample_pre_simplified(model_name,tokenizer,model, prompt=rephrase, target_new=target_new,device=device, fd=None)
                else:
                    rephrase_res = evaluate_a_sample_pre(model_name,tokenizer,model, prompt=rephrase, target_new=target_new,device=device, fd=None)
                result_dict['rephrase'] = [rephrase_res]
        
        for evaluation_metric in all_evaluation_metrics:
            ress = single_metric_evaluate_pre(evaluation_metric, datas[i], model_name, tokenizer,model, device, fd=None, simplified=simplified)
            result_dict[evaluation_metric] = ress
        all_results.append(result_dict)
        if i % 500 == 0 and pre_res_path is not None:
            with open(pre_res_path, "w") as pre_f:
                json.dump(all_results, pre_f)
    return all_results