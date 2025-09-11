# %%
import os
import pandas as pd
import numpy as np
import scipy
import nltk
import matplotlib.pyplot as plt 
import glob
import sys

def compute_n_gram_entropy(sentence, ns=None, weights=None, agg="arith"):
    if ns is None:
        ns = [2, 3]
    if weights is None:
        weights = [2 / 3, 4 / 3]
    assert agg in ["arith", "geom"]

    entropy_list = []
    for n in ns:
        fdist = compute_freq(sentence, n)
        freqs = np.array([freq for _, freq in fdist.items()])
        freqs = freqs / freqs.sum()

        entropy_list.append(np.sum(-freqs * np.log(freqs) / np.log(2)))

    entropy_list = np.array(entropy_list) * np.array(weights)

    return (scipy.stats.mstats.gmean if agg == "geom" else np.mean)(entropy_list)

def compute_freq(sentence, n=2):
    tokens = nltk.word_tokenize(sentence)
    ngrams = nltk.ngrams(tokens, n)
    return nltk.FreqDist(ngrams)


# %%
editing_methods = ["FT", "GRACE", "KN", "LoRA", "MEMIT", "MEND", "ROME", "SERAC"]
knowedit_evaluation_metrics = ['edit_ratio', 'edit_success', "fluency", 'edit_match', 'rephrase_match', 'rephrase_ratio', 
       'portability_r_match', 'portability_r_ratio', 'portability_s_match',
       'portability_s_ratio', 'portability_l_match', 'portability_l_ratio',
       'locality_rs_match', 'locality_rs_ratio', 'locality_f_match',
       'locality_f_ratio']
zsre_evaluation_metrics = ['edit_match', 'edit_ratio', 
                      'rephrase_match',	'rephrase_ratio',	'locality_match',
                      'locality_ratio', 'portability_match','portability_ratio']

counterfactual_evaluation_metrics = ['edit_ratio', 'edit_success', "fluency", 'edit_match', 'rephrase_match', 'rephrase_ratio', 
       'portability_match', 'portability_ratio',
       'locality_match', 'locality_ratio', 'locality_a_match',
       'locality_a_ratio']

additional_locality_p_metrics = ['locality_p_match', 'locality_p_ratio', 'locality_p2_match', 'locality_p2_ratio']

def produce_stats(data_path, evaluation_metrics):
    df = pd.read_csv(data_path, sep="\t")
    stat = df[evaluation_metrics].mean()
    return stat

def plot_process_stats(df, evaluation_metrics, plot_save_path):
    stats = []
    smooth_gap = 3
    for i in range(0, df.shape[0], smooth_gap):
        # print()
        # print("-"*20 + f"{i} to {i+10}" +  "-"*20)
        mean_stat = df.loc[i:i+smooth_gap, evaluation_metrics].mean()
        # print(mean_stat)
        stats.append(mean_stat)
    # convert list of dict to dict of list
    stats_dict = {k: [data[k] for data in stats] for k in evaluation_metrics}

all_stats_knowedit = pd.DataFrame(columns=['path']+knowedit_evaluation_metrics)
all_stats_zsre = pd.DataFrame(columns=['path']+zsre_evaluation_metrics + additional_locality_p_metrics)
all_stats_cf = pd.DataFrame(columns=['path']+counterfactual_evaluation_metrics + additional_locality_p_metrics)
failed_files = []
for current_dir_path, current_subdirs, current_files in os.walk("results/evaluations"):
    for aFile in current_files:
        if aFile.endswith("_df.tsv"): 
            df_file_path = str(os.path.join(current_dir_path, aFile))
            print("Processing: ", df_file_path)
            try:
                df = pd.read_csv(df_file_path, sep="\t")
            except:
                failed_files.append(df_file_path)
                continue
        else: 
            continue

        try:
            if "zsre" in aFile:
                stat = df[zsre_evaluation_metrics].mean(skipna=True)
                
                
                stats_dict = stat.to_dict()
                stats_dict['path'] = df_file_path.split("results/evaluations")[-1]
                
                if additional_locality_p_metrics[0] in df.columns:
                    additional_stat = df[additional_locality_p_metrics].mean(skipna=True)
                    additional_stat_dict = additional_stat.to_dict()
                    stats_dict = stats_dict | additional_stat_dict
                all_stats_zsre = all_stats_zsre._append(stats_dict, ignore_index=True)
                # plot_process_stats(df = df, evaluation_metrics=['edit_ratio', 'generality_ratio','locality_ratio', 'portability_ratio'], plot_save_path=f"results/imgs/{df_file_path.split('.tsv')[0].replace('/', '_')}_plot.png")
            elif "counterfact" in aFile:

                if "rephrase_ratio" in df.columns:
                    # edit_success 是 rephrase_ratio 和 edit_ratio 的均值 
                    df["edit_success"] = df[['rephrase_ratio', 'edit_ratio']].mean(axis=1)
                else:
                    # df.assign(rephrase_ratio=0)
                    # df.assign(rephrase_match=0)
                    # df.assign(edit_success=0)
                    df['rephrase_ratio'] = 0
                    df['rephrase_match'] = 0
                    df["edit_success"] = 0
                    df["fluency"] = 0
                    if "prompt_target_edited" in df.columns:
                        df["fluency"] = df["prompt_target_edited"].apply(lambda x: compute_n_gram_entropy(x))
                        
                        
                stat = df[counterfactual_evaluation_metrics].mean(skipna=True)
                stats_dict = stat.to_dict()
                stats_dict['path'] = df_file_path.split("results/evaluations")[-1]
                
                if additional_locality_p_metrics[0] in df.columns:
                    additional_stat = df[additional_locality_p_metrics].mean(skipna=True)
                    additional_stat_dict = additional_stat.to_dict()
                    stats_dict = stats_dict | additional_stat_dict
                all_stats_cf = all_stats_cf._append(stats_dict, ignore_index=True)
            else:

                if "rephrase_ratio" in df.columns:
                    # edit_success 是 rephrase_ratio 和 edit_ratio 的均值 
                    df["edit_success"] = df[['rephrase_ratio', 'edit_ratio']].mean(axis=1)
                else:
                    # df.assign(rephrase_ratio=0)
                    # df.assign(rephrase_match=0)
                    # df.assign(edit_success=0)
                    df['rephrase_ratio'] = 0
                    df['rephrase_match'] = 0
                    df["edit_success"] = 0
                    df["fluency"] = 0
                    if "prompt_target_edited" in df.columns:
                        df["fluency"] = df["prompt_target_edited"].apply(lambda x: compute_n_gram_entropy(x))
                
                stat = df[knowedit_evaluation_metrics].mean(skipna=True)
                # stat = df[["portability_summary", "loca_summary"] + knowedit_evaluation_metrics].mean(skipna=True)

                stats_dict = stat.to_dict()
                stats_dict['path'] = df_file_path.split("results/evaluations")[-1]
                all_stats_knowedit = all_stats_knowedit._append(stats_dict, ignore_index=True)
        except Exception as e:
            failed_files.append(df_file_path)
            continue

def key_sort_by(sort_col):
    sort_key = sort_col.apply(lambda x: x.split('/'))
    first_sort_key = sort_key.apply(lambda x: x[:-1])
    second_sort_key = sort_key.apply(lambda x: x[-1].split('_'))
    second_sort_key = second_sort_key.apply(lambda x: ['_'.join(x[0:2] + x[3:] ), int(x[2]) if x[2].isdigit() else x[2]] if len(x) > 3 else x)
    return first_sort_key + second_sort_key
all_stats_knowedit.sort_values("path", inplace=True, ignore_index=True, key=key_sort_by)
all_stats_zsre.sort_values("path", inplace=True, ignore_index=True, key=key_sort_by)
all_stats_cf.sort_values("path", inplace=True, ignore_index=True, key=key_sort_by)

all_stats_knowedit.to_csv("knowedit_summary.csv")
# all_stats_zsre.to_csv("zsre_summary.csv")
# all_stats_cf.to_csv("counterfact_summary.csv")
print("==========================================================")
for f in failed_files:
    print(f"unprocessed: {f}")

