import json
from collections import defaultdict
import sys
# Temporarily add path
sys.path.append('..')
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # parse input file name, output path
    parser.add_argument("--input_file", type=str, default="twohop_rules.json", help="input file name")
    parser.add_argument("--hop_num", type=int, default=2)
    parser.add_argument("--formatted_output_path", type=str, default="twohop_formatted_rules.tsv", help="output path")
    parser.add_argument("--filtered_output_path", type=str, default="twohop_filtered_rules.tsv", help="output path")
    args = parser.parse_args()

    multihop_rules = []
    with open(args.input_file, "r") as f:
        multihop_rules = json.load(f)

    formatted_rules = []
    # for hop_idx, multihop_rules in enumerate(process_rules):
    filtered_rules = defaultdict(list)
    multihop_info_stats = {}
    multihop_info_stats["ratio_greater_0.5"] = 0
    for rule_head, rule_infos in multihop_rules.items():
        for rule_info in rule_infos:
            if int(rule_info[-1]) == -1:
                # Filter out unstatistical parts, i.e., rules with too few samples
                continue
            filtered_rules[rule_head].append(rule_info)
            if float(rule_info[-2]) > 0.5:
                multihop_info_stats["ratio_greater_0.5"] += 1
            
            """
            Filter rule information based on total_count and other data, output remaining rules in tsv format
            e.g.
            50	100	300	220	0.9	P3373 <-- P22, P40
            path_count	total_match_count	total_count	total_head_count	match_ratio(confidence)	P3373 <-- P22, P40
            """
            path_count, match_ratio, total_match_count, total_count, total_head_count = map(int, rule_info[-5:])
            match_ratio = float(rule_info[-4])
            rule_body = rule_info[:args.hop_num] # 2-hop takes two, 3-hop takes three
            formatted_rule = f"{path_count}\t{total_match_count}\t{total_count}\t{total_head_count}\t{match_ratio}\t{rule_head} <-- {', '.join(rule_body)}"
            formatted_rules.append(formatted_rule)
            
        with open(args.filtered_output_path, "w") as f:
            json.dump(filtered_rules, f)
        with open(args.formatted_output_path, "w") as f:
            f.write("path_count\ttotal_match_count\ttotal_count\ttotal_head_count\tmatch_ratio\trule\n")
            f.write("\n".join(formatted_rules))
        print("Filtered multi-hop rules saved.")
        print(multihop_info_stats)
        # else:
        #     with open("threehop_filtered_rules.json", "w") as f:
        #         json.dump(filtered_rules, f)
        #     with open("threehop_formatted_rules.tsv", "w") as f:
        #         f.write("path_count\ttotal_match_count\ttotal_count\ttotal_head_count\tmatch_ratio\trule\n")
        #         f.write("\n".join(formatted_rules))
        #     print("Filtered three-hop rules saved.")
        #     print(multihop_info_stats)