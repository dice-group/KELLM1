import pandas as pd

"""
reorganize data/customized_edit_rules.tsv
"""
lines = []
toMerge_rule_path = "rule_mining_neo4j/named_edit_rules_llmfiltered_23_final.tsv"
with open(toMerge_rule_path, "r") as fd:
    lines += fd.readlines()[1:]

# simple_rule_path = "rule_mining_neo4j/named_edit_rules_simple_filtered.tsv"    
# with open(simple_rule_path, "r") as fd:
#     lines += fd.readlines()[1:]

reverse_rule_path = "rule_mining_neo4j/named_edit_rules_reverse_filtered.tsv"    
with open(reverse_rule_path, "r") as fd:
    lines += fd.readlines()[1:]
    
    
with open("data/customized_edit_rules_handwriting.tsv", "r") as fd:
    lines += fd.readlines()[1:]

all_res = []
for idx, line in enumerate(lines):
    if not line.strip():
        continue
    infols = line.strip().split("\t")[1:5]
    all_res.append(tuple(infols))
    # all_res.append([idx] + infols) 
all_res = list(set(all_res))

# sort res based on condition
all_res = sorted(all_res, key=lambda x: x[0])

cols = ["condition", "subject_entity", "relation", "object_entity"]
df = pd.DataFrame(all_res, columns = cols)

df.to_csv("data/customized_edit_rules.tsv", sep="\t")
