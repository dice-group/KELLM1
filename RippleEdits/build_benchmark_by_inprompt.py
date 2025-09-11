import json
from collections import defaultdict

"""
new format is 
    {
        "subject": "Leonardo DiCaprio",
        "prompt": "The name of the country of citizenship of Leonardo DiCaprio is",
        "target_new": "Syria",
        "ground_truth": "United States of America",
        "portability": {
            "Reasoning": [
                {
                    "prompt": "The name of the currency in the country of citizenship of Leonardo DiCaprio is",
                    "ground_truth": [
                        [
                            "Syrian pound",
                            "SYP",
                            "LS",
                            "Syrian lira"
                        ]
                    ]
                },

"""

def query_entity_from_wikidata(entity_id) -> str:
    # wikidata+get+entity+label+by+id
    return entity_id

INPUT_PATH = "RippleEdits/data/original/popular.json"
OUTPUT_PATH = "data/replaced_new/midknolwedge_nobadsubject_test_cf.json"

# TODO 把没有 logical generalization 的数据去掉做一版

# FILTEROUT_NOLOGICAL = True
FILTEROUT_NOLOGICAL = False
FILTEROUT_BADSUBJECT = True
with open(INPUT_PATH, "r") as fd:
    datas = json.load(fd)    

result_datas = []
for raw_data in datas:
    if FILTEROUT_NOLOGICAL and ("Logical_Generalization" not in raw_data or not raw_data["Logical_Generalization"]):
        # 把不包含 Logical_Generalization 的移除
        continue
    edit_data = raw_data["edit"]
    subject = query_entity_from_wikidata(edit_data["subject_id"])
    target_new = query_entity_from_wikidata(edit_data["target_id"])
    ground_truth = query_entity_from_wikidata(edit_data["original_fact"]["target_id"])
    prompt = edit_data["prompt"]
    # remove target id and period at the end of prompt
    prompt = prompt.rstrip(" .")
    prompt= prompt.removesuffix(target_new)
    prompt = prompt.rstrip(" ")
    
    # if target_new in prompt:
    #     print(f"{target_new} in sentence: {prompt}")
    if subject not in prompt:
        print(f"{subject} not in sentence: {prompt}")
        if FILTEROUT_BADSUBJECT:
            continue
    
    relation = " ".join(edit_data["relation"].split("_")).lower()
    test_keys = ["Logical_Generalization", "Compositionality_I", "Compositionality_II", "Subject_Aliasing", "Relation_Specificity", "Forgetfulness"]
    port_keys = ["Logical_Generalization", "Compositionality_I", "Compositionality_II", "Subject_Aliasing"]
    formatted_test_data = {
        "portability": defaultdict(list),
        "locality": defaultdict(list)
    }

    for test_key in test_keys:
        for test_data in raw_data[test_key]:
            # querys = 
            for query in test_data["test_queries"]:
                answers = [[ans["value"]] + ans["aliases"] for ans in query["answers"] if [ans["value"]] + ans["aliases"]]
                if not answers:
                    continue
                to_add_test = {
                    "prompt": query["prompt"],
                    "ground_truth": answers,
                    "relation": " ".join(query["relation"].split("_")).lower() if "second_relation" not in query else  " ".join(query["second_relation"].split("_")).lower()
                }
                if test_key in port_keys:
                    # add mid_knowledge to prompt
                    conditions = test_data["condition_queries"]
                    # to_add_prompt = ""
                    mid_knowledge_strs = []
                    for condition in conditions:
                        if len(condition["answers"]) == 0:
                            # print(f"answers not exist at {subject} at {test_key}")
                            continue
                        mid_knowledge_str = condition["prompt"] + " " + condition["answers"][0]["value"] + ". "
                        mid_knowledge_strs.append(mid_knowledge_str)
                    if mid_knowledge_strs:
                        new_prompt = f"Given the following information: {' '.join(mid_knowledge_strs)} ; Complete the following sentence: {to_add_test['prompt']}"
                        to_add_test["prompt"] = new_prompt
                    
                    if test_key == "Compositionality_I" or test_key == "Compositionality_II":
                        formatted_test_data["portability"]["Reasoning"].append(to_add_test)
                    else:
                        formatted_test_data["portability"][test_key].append(to_add_test)
                else:
                    formatted_test_data["locality"][test_key].append(to_add_test)       
    if FILTEROUT_NOLOGICAL and ("Logical_Generalization" not in formatted_test_data["portability"] or not formatted_test_data["portability"]["Logical_Generalization"]):
        # skip data if no lg test
        continue
    
    result_datas.append({
        "subject": subject,
        "prompt": prompt,
        "target_new": target_new,
        "relation": relation,
        "ground_truth": ground_truth,
        **formatted_test_data
    })
            
                    
with open(OUTPUT_PATH, "w") as fd:
    json.dump(result_datas, fd)