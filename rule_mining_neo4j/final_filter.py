# Final filtering of named_edit_rules.tsv
import pandas as pd

import argparse


"""
python final_filter.py --input_file=named_edit_rules_llmfiltered_23.tsv --output_file=named_edit_rules_llmfiltered_23_final.tsv --llm_filter=True

"""
parser = argparse.ArgumentParser()
parser.add_argument("--input_file", type=str, default="named_edit_rules.tsv", help="input file name")
parser.add_argument("--output_file", type=str, default="named_edit_rules_simple_filtered.tsv", help="output file name")
parser.add_argument("--llm_filter", type=bool, default=False, help="llm filter")
args = parser.parse_args()

if args.input_file.split(".")[-1] == "tsv":
    df = pd.read_csv(args.input_file, sep="\t", index_col=False )
elif args.input_file.split(".")[-1] == "json":
    df = pd.read_json(args.input_file)


MATCH_RATIO_THRESHOLD = 0.7
# MATCH_RATIO_THRESHOLD = 0.6
# PATH_COUNT_THRESHOLD = 1000
TOTAL_MATCH_COUNT_THRESHOLD = 500
# Filter out rows 

# df = df[df['judgement']!='false']
# df = df[(df['judgement']!='false') & (df['judgement']!='uncertain')]
# df = df[df['judgement'].astype(str).str.strip()!='false' & df['judgement'].astype(str).str.strip()!='uncertain']
# df = df[]
# if args.llm_filter:
#     df.query("judgement != 'false'", inplace=True)
#     df.query("judgement != 'uncertain'", inplace=True)
#     df.query("judgement != 'sometimes true'", inplace=True)
# else:
# # df.query('path_count >= @PATH_COUNT_THRESHOLD', inplace=True)
#     df.query('total_match_count >= 100 & match_ratio >= 0.9  | total_match_count >= 1000 & match_ratio >= 0.8', inplace=True)

# df.query('total_match_count >= 500 & match_ratio >= 0.8', inplace=True)
# df.query('total_match_count >= 1000 & match_ratio >= 0.6', inplace=True)
df.query('match_ratio >= @MATCH_RATIO_THRESHOLD', inplace=True)
# df.query('total_match_count >= @TOTAL_MATCH_COUNT_THRESHOLD', inplace=True)
df = df.reset_index(drop=True)
df = df[["condition","subject_entity","relation","object_entity"]]
df.to_csv(args.output_file, sep="\t", index=True)
# df = df.to_csv("named_edit_rules_reverse_filtered.tsv", sep="\t")
# df = df.to_csv("named_edit_rules_llmfiltered_final.tsv", sep="\t")


