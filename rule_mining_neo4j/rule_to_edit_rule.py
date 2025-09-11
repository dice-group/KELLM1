"""
Convert logical rules to rules applied during editing

Logical rules: R <- R1, R2, R3
Editing rules: 
- rule 1
	- c: X R1
	- t: X ;; R
	- o: X R1 | R2 | R3
- rule 2
	- c: X R2
	- t: R1 X ;; R
	- o: X R2 | R3
- rule 3
	- c: X R3
	- t: R1 | R2 X ;; R
	- o: X R3

- rule general (This is not generated from logical rules, but a general structure for explicit multi-hop usage)
    - c: X R1
    - t: X ;; R1 | R2 (the R2 of R1 of X)
    - o: X R1 | R2
    
    - c: X R1
    - t: X R1 ;; R2 (the R2 of B (B is R1 of X obtained from LLM, but not explicitly expressed in editing)) 
    - o: X R1 | R2
"""
import os 
from glob import glob
from pathlib import Path
import re
import json
import pandas as pd
from collections import defaultdict
import argparse

if __name__ == "__main__":
    MQUAKE_RELATION_SET = {'P40', 'P276', 'P17', 'P169', 'P1037', 'P449', 'P1412', 'P37', 'P69', 'P488', 'P175', 'P35', 'P30', 'P136', 'P112', 'P159', 'P50', 'P19', 'P740', 
    'P190', 'P27', 'P20', 'P286', 'P1308', 'P170', 'P800', 'P413', 'P106', 'P364', 'P178', 'P26', 'P463', 'P176', 'P131', 'P495', 'P264', 'P6', 'P36', 
    'P140', 'P407', 'P108', 'P937', 'P641', 'P127'}

    RIPPLEEFFECT_RELATION_SET = {'P1340', 'P20', 'P43', 'P569', 'P1376', 'P36', 'P155', 'P101', 'P26', 'P108', 'P27', 'P140', 'P86', 'P84', 'P7', 'P119', 'P35', 'P57',
    'P1971', 'P39', 'P85', 'P9', 'P21', 'P91', 'P172', 'P69', 'P570', 'P112', 'P25', 'P37', 'P3373', 'P30', 'P103', 'P106', 'P54',
    'P161', 'P44', 'P98', 'P22', 'P166', 'P6', 'P58', 'P40', 'P17', 'P38', 'P50', 'P118', 'P156', 'P19'}
    dataset_relset = {"RIPPLE": RIPPLEEFFECT_RELATION_SET, "MQUAKE": MQUAKE_RELATION_SET}
    
    with open("pid_name_map.json", "r") as fd:
        pid_name_map = json.load(fd)
    
        
    parser = argparse.ArgumentParser()
    parser.add_argument("--file_path", type=str, default="twohop_formatted_rules.tsv", help="input file path")
    parser.add_argument("--dataset_type", type=str, default="RIPPLE", help="dataset type")
    parser.add_argument("--edit_file_path", type=str, default="edit_rules.tsv", help="output file path")
    parser.add_argument("--named_edit_file_path", type=str, default="named_edit_rules_2hop.tsv", help="output file path")
    args = parser.parse_args()
    # DATASET_TYPE = "MQUAKE"
    DATASET_TYPE = args.dataset_type
    
    # format
    PCA_THRESHOLD = 0.5 # THRESHOLD = 0 则无 threshold
    # TWO_HOP = True
    # THREE_HOP = False

    FORWARD_INFER = True
    REVERSE = False
    RULE_BODY_RELATION_FILTER = True # 根据数据集的relation, 排除掉包含无关 relation 的规则



    formatted_rule_path = args.file_path
    # three_hop_path = "threehop_formatted_rules.tsv"
    with open("pid_name_map.json", "r") as fd:
        pid_name_map = json.load(fd)

    reverse_relation_filtered = defaultdict(list)
    with open("rule_mining_neo4j/reverse_relation_mining_result.json", "r") as fd:
        reverse_relation_total = json.load(fd)
        for pID in reverse_relation_total.keys():
            for r1, (match_num, total_num) in reverse_relation_total[pID].items():
                if total_num > 1000 and match_num / total_num > 0.9:
                    reverse_relation_filtered[pID].append(r1)
    # process_ls = [two_hop_path]
    # process_ls = [two_hop_path, three_hop_path]
    
    all_rules = []
    rule_set = set()
    edit_rules = []
    named_edit_rules = []
    with open(formatted_rule_path, "r") as fd:
        lines = fd.readlines()
        for rule_data in lines[1:]:
            line = rule_data.split("\t")
            path_count, total_match_count, total_count, total_head_count = map(int, line[:4])
            match_ratio = float(line[4])
            
            # # support, coverage, confidence, pca_confidence = float(line[0]), float(line[1]), float(line[2]), float(line[3])

            rule = line[-1]
            if rule in rule_set:
                continue
            rule_set.add(rule)
            # match pattern like P4552 <-- P3137, P3137, P706
            rels = re.findall(r"PI?\d+", rule)
            if len(rels) <= 2:
                # Skip 1-hop, i.e., one-to-one rules
                continue 
            skip_rule = False
            if RULE_BODY_RELATION_FILTER:
                for rel in rels:
                    if rel not in dataset_relset[DATASET_TYPE]:
                        skip_rule = True
                        break
            if skip_rule:
                continue
            
            # Remove duplicates caused by reverse relations
            reverse_relation_filtered[pID]
            prev = rels[1]
            for rel in rels[2:]:
                if rel in reverse_relation_filtered[prev]:
                    skip_rule = True
                    break
                prev = rel
            if skip_rule:
                continue
            # if rels[0] in rels[1:]:
            #     # Skip rules where rulehead appears in rulebody
            #     continue
            rule_head = rels[0]
            rule_body = rels[1:]
            for i, rel in enumerate(rule_body):
                edit_rule = {
                    "condition": f"{rel}",
                    "subject_entity": f"{'|'.join([r for r in rule_body[:i]] + ['X'])}",
                    "relation": f"{rule_head}",
                    "object_entity": f"{'|'.join(['Y'] + [r for r in rule_body[i+1:]])}",
                    "path_count": path_count,
                    "total_match_count": total_match_count,
                    "total_count": total_count,
                    "total_head_count": total_head_count,
                    "match_ratio": match_ratio
                }
                edit_rules.append(edit_rule)
            named_rule_head = pid_name_map[rule_head]
            named_rule_body = [pid_name_map[rel] for rel in rule_body]
            for i, rel in enumerate(named_rule_body):
                named_edit_rule = {
                    "condition": f"{rel}",
                    "subject_entity": f"{'|'.join([r for r in named_rule_body[:i]] + ['X'])}",
                    "relation": f"{named_rule_head}",
                    "object_entity": f"{'|'.join(['Y'] + [r for r in named_rule_body[i+1:]])}",
                    "path_count": path_count,
                    "total_match_count": total_match_count,
                    "total_count": total_count,
                    "total_head_count": total_head_count,
                    "match_ratio": match_ratio
                }
                named_edit_rules.append(named_edit_rule)
                
            if FORWARD_INFER:
                # Entities with Y as relation often have many-to-one problems, currently all discarded
                edit_rule = {
                    "condition": f"{rule_head}",
                    "subject_entity": f"{'|'.join(['X'] + [r for r in rule_body[:-1]])}",
                    "relation": f"{rule_body[-1]}",
                    "object_entity": f"Y",
                    "path_count": path_count,
                    "total_match_count": total_match_count,
                    "total_count": total_count,
                    "total_head_count": total_head_count,
                    "match_ratio": match_ratio
                }
                edit_rules.append(edit_rule)
                named_edit_rule = {
                    "condition": f"{named_rule_head}",
                    "subject_entity": f"{'|'.join(['X'] + [r for r in named_rule_body[:-1]])}",
                    "relation": f"{named_rule_body[-1]}",
                    "object_entity": f"Y",
                    "path_count": path_count,
                    "total_match_count": total_match_count,
                    "total_count": total_count,
                    "total_head_count": total_head_count,
                    "match_ratio": match_ratio
                }
                named_edit_rules.append(named_edit_rule)
                    
    edit_rules_df = pd.DataFrame.from_records(edit_rules)
    named_edit_rules_df = pd.DataFrame.from_records(named_edit_rules)
    # Sort edit_rules_df by condition using numeric order, then path_num by descending order, and sort named_edit_rules_df following the order of edit_rules_df
    edit_rules_df["condition_idx"] = edit_rules_df["condition"].apply(lambda x: int(re.findall(r"\d+", x)[0]))
    edit_rules_df = edit_rules_df.sort_values(by=["condition_idx", "match_ratio"], ascending=[True, False])
    edit_rules_df = edit_rules_df.drop(columns=["condition_idx"])
    named_edit_rules_df = named_edit_rules_df.reindex(edit_rules_df.index)
    # Reindex by numeric index
    edit_rules_df = edit_rules_df.reset_index(drop=True)
    named_edit_rules_df = named_edit_rules_df.reset_index(drop=True)
    # save to file
    edit_rules_df.to_csv(args.edit_file_path, index=True, sep="\t")
    named_edit_rules_df.to_csv(args.named_edit_file_path, index=True, sep="\t")
    # edit_rules_df.to_csv("edit_rules.tsv", index=True, sep="\t")
    # named_edit_rules_df.to_csv("named_edit_rules.tsv", index=True, sep="\t")
    
    # edit_rules_df = pd.DataFrame(columns=["condition", "target", "object_entity", "path_num", "rel_num", "confidence"])

    # with open("formatted_rules.json", "w") as fd:
    #     json.dump(formatted_rules, fd, indent=4)                
    """
    Special handling for reverse rules
    """
    if REVERSE:
        with open ("reverse_relation_mining_result.json", "r") as fd:
            reverse_rules_res = json.load(fd)
        reverse_edit_rules = []
        reverse_named_edit_rules = []
        for rule_head, rev_rule_infos in reverse_rules_res.items():
            for rev_rel, rule_info in rev_rule_infos.items():
                    total_match_count, total_count = map(int, rule_info)
                    match_ratio = total_match_count / total_count
                    # formatted_rule = f"{total_match_count}\t{total_count}\t{match_ratio}\t{rule_head} <-- {rev_rel}"

                    edit_rule = {
                        "condition": f"{rule_head}",
                        "subject_entity": f"Y",
                        "relation": f"{rev_rel}",
                        "object_entity": f"X",
                        "total_match_count": total_match_count,
                        "total_count": total_count,
                        "match_ratio": match_ratio
                    }
                    reverse_edit_rules.append(edit_rule)
                    
                    reverse_named_edit_rule = {
                        "condition": f"{pid_name_map[rule_head]}",
                        "subject_entity": f"Y",
                        "relation": f"{pid_name_map[rev_rel]}",
                        "object_entity": f"X",
                        "total_match_count": total_match_count,
                        "total_count": total_count,
                        "match_ratio": match_ratio
                    }
                    reverse_named_edit_rules.append(reverse_named_edit_rule)
                    
            
        

        edit_rules_df = pd.DataFrame.from_records(reverse_edit_rules)
        named_edit_rules_df = pd.DataFrame.from_records(reverse_named_edit_rules)
        # Sort edit_rules_df by condition using numeric order, then path_num by descending order, and sort named_edit_rules_df following the order of edit_rules_df
        edit_rules_df["condition_idx"] = edit_rules_df["condition"].apply(lambda x: int(re.findall(r"\d+", x)[0]))
        edit_rules_df = edit_rules_df.sort_values(by=["condition_idx", "match_ratio"], ascending=[True, False])
        edit_rules_df = edit_rules_df.drop(columns=["condition_idx"])
        named_edit_rules_df = named_edit_rules_df.reindex(edit_rules_df.index)
        # Reindex by numeric index
        edit_rules_df = edit_rules_df.reset_index(drop=True)
        named_edit_rules_df = named_edit_rules_df.reset_index(drop=True)
        # save to file
        edit_rules_df.to_csv("edit_rules_reverse.tsv", index=True, sep="\t")
        named_edit_rules_df.to_csv("named_edit_rules_reverse.tsv", index=True, sep="\t")
