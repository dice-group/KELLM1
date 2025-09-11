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

INPUT_PATH = "RippleEdits/data/qwen2.5-1.5B-replaced/popular.json"
OUTPUT_PATH = "RippleEdits/data/qwen2.5-1.5B-replaced/replaced_test_cf.json"


with open(INPUT_PATH, "r") as fd:
    datas = json.load(fd)    

result_datas = []
for raw_data in datas:
    edit_data = raw_data["edit"]
    subject = query_entity_from_wikidata(edit_data["subject_id"])
    target_new = query_entity_from_wikidata(edit_data["target_id"])
    ground_truth = query_entity_from_wikidata(edit_data["original_fact"]["target_id"])
    prompt = edit_data["prompt"]
    # remove target id and period at the end of prompt
    prompt = prompt.rstrip(" .")
    prompt= prompt.removesuffix(target_new)
    prompt = prompt.rstrip(" ")
    
    if target_new in prompt:
        print(f"{target_new} in sentence: {prompt}")
    
    relation = " ".join(edit_data["relation"].split("_")).lower()
    test_keys = ["Logical_Generalization", "Compositionality_I", "Compositionality_II", "Subject_Aliasing", "Relation_Specificity", "Forgetfulness"]
    port_keys = ["Logical_Generalization", "Compositionality_I", "Compositionality_II", "Subject_Aliasing"]
    formatted_test_data = {
        "portability": defaultdict(list),
        "locality": defaultdict(list)
    }
    # port_data = {"Logical_Generalization":[], "Reasoning":[], "Subject_Aliasing": []}
    for test_key in test_keys:
        for test_data in raw_data[test_key]:
            if not test_data:
                continue
            # querys = 
            for query in test_data["test_queries"]:
                answers = []
                for ans in query["answers"]:
                    alias = [al for al in ans["aliases"] if al]
                    
                    if not ans["value"] and not alias:
                        continue
                    answers.append([ans["value"]] + alias)
                    # answers = [[ans["value"]] + ans["aliases"] for ans in query["answers"] if [ans["value"]] + ans["aliases"]]
                if not answers:
                    # skip empty set
                    continue
                to_add_test = {
                    "prompt": query["prompt"],
                    "ground_truth": answers,
                    "relation": " ".join(query["relation"].split("_")).lower() if "second_relation" not in query else  " ".join(query["second_relation"].split("_")).lower()
                }
                if test_key in port_keys:
                    if test_key == "Compositionality_I" or test_key == "Compositionality_II":
                        formatted_test_data["portability"]["Reasoning"].append(to_add_test)
                    else:
                        formatted_test_data["portability"][test_key].append(to_add_test)
                else:
                    formatted_test_data["locality"][test_key].append(to_add_test)       
    # if "Logical_Generalization" not in formatted_test_data["portability"] or not formatted_test_data["portability"]["Logical_Generalization"]:
    #     # skip data if no lg test
    #     continue
    # if "Logical_Generalization" in formatted_test_data["portability"] and 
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