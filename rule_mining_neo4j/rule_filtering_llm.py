# import pandas as pd
import json
import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline, AutoModel
import re


FEW_SHOTS_MESSAGE = [
    {"role": "system", "content": """You are a knowledgeable assistant. You are now asked to assess whether a rule has a high probability of being correct in reality,
     and adopt a relatively lenient standard for evaluation. Questions are not related to each other.
     You should give an logical rule that support or invaild this rule, followed by an answer within [`True`,`Usually True`, `Somtimes True`, `False`,  `Uncertain`].
     The answer format such as `Answer: True`.
     """},
    {"role": "user", "content": "When the father of X is Y, then the sibling of X is the child of Y."},
    {"role": "assistant", "content": "The sibling of an person is his father's child. Answer: True"},
    {"role": "user", "content": "When the country of X is Y, then the continent of X is the continent of Y"},
    {"role": "assistant", "content": "The continent of a location is usually the same as the continent of the country location belongs to. Answer: Usually True"},
]

"""
When the father of person X change to Y, the siblings of this person  X is change to the child of Y

From logical consistency perspective, whether it holds
Whether it generally holds true in normal circumstances
"""
RELATION_CONFIG = {
    "follows": {
        "sub_type": "person",
        "obj_type": "person",
        "rel_type": "verb"
    },
    "shares border with": {
        "sub_type": "country",
        "obj_type": "country",
        "rel_type": "verb"
    },
    "located in the administrative territorial entity": {
        "sub_type": "location",
        "obj_type": "location",
        "rel_type": "verb"
    },
    "educated at": {
        "sub_type": "person",
        "obj_type": "location",
        "rel_type": "passive voice"
    },
    "followed by": {
        "sub_type": "person",
        "obj_type": "person",
        "rel_type": "passive voice"
    },
    "drafted by":{
        "sub_type": "person",
        "obj_type": "organization",
        "rel_type": "passive voice"
    },
    "practiced by": {
        "sub_type": "person",
        "obj_type": "location",
        "rel_type": "passive voice"
    },
    
}

def format_raw_rule(raw_rule):
    condition, raw_subject_entity, relation, raw_object_entity = raw_rule
    # raw_subject_entity.split("|")
    res = []
    for raw_entity in [raw_subject_entity, raw_object_entity]:
        rels = raw_entity.split("|")
        MEET_KEY = False
        # entity_str = "{template}"
        template_ls = []
        core_entity = ""
        for rel in rels:
            if rel == "X" or rel == "Y":
                MEET_KEY = True
                core_entity = rel
                continue
            if MEET_KEY:
                if rel in RELATION_CONFIG.keys():
                    if RELATION_CONFIG[rel]["rel_type"] == "verb":
                        template_ls.append(f"the {RELATION_CONFIG[rel]['obj_type']} that {{template}} {rel}")
                    elif RELATION_CONFIG[rel]["rel_type"] == "passive voice":
                        template_ls.append(f"the {RELATION_CONFIG[rel]['obj_type']} that {{template}} is {rel}")
                else:                        
                    template_ls.append(f"the {rel} of {{template}}")
            else:
                if rel in RELATION_CONFIG.keys():
                    if RELATION_CONFIG[rel]["rel_type"] == "verb":
                        template_ls.append(f"the {RELATION_CONFIG[rel]['sub_type']} that {rel} {{template}}")
                    elif RELATION_CONFIG[rel]["rel_type"] == "passive voice":
                        template_ls.append(f"the {RELATION_CONFIG[rel]['sub_type']} that is {rel} {{template}}")
                else:
                    template_ls.append(f"the one whose {rel} is {{template}}")
        for templ in reversed(template_ls):
            core_entity = templ.format(template=core_entity)
        res.append(core_entity)    
    subject_entity, object_entity = res
    
    process_condition = True
    res = []
    sub_type = obj_type = ""
    for rel in [condition, relation]:
        condition_template = "the {relation} of {subject_entity} is {object_entity}"
        if rel in RELATION_CONFIG.keys():
            sub_type = RELATION_CONFIG[rel]["sub_type"]
            obj_type = RELATION_CONFIG[rel]["obj_type"]
            rel_type = RELATION_CONFIG[rel]["rel_type"]
            if rel_type == "verb":
                # relation 是动词时
                condition_template = "the {obj_type} that the {sub_type} {subject_entity} {relation} is {object_entity}"
            elif rel_type == "passive voice":
                condition_template = "the {obj_type} that the {sub_type} {subject_entity} is {relation} is {object_entity}"
        if process_condition:
            res.append(condition_template.format(relation=rel, subject_entity="X", object_entity="Y", sub_type=sub_type, obj_type=obj_type))
            process_condition = False
        else:
            res.append(condition_template.format(relation=rel, subject_entity=subject_entity, object_entity=object_entity, sub_type=sub_type, obj_type=obj_type))
    return f"When {res[0]}, then {res[1]}"

    
        
def construct_prompt_from_rule(rule):
    prompt = FEW_SHOTS_MESSAGE + [{"role": "user", "content": rule}]
    # job = {
    #     "model": model_name,
    #     "messages": [{"role": "user", "content": formula_prompt}], # few-shot 时还能加上 system 和 assistant
    #     "temperature": 0.0,
    #     "metadata": {"head": filename, "sample_time": idx},
    # }
    
    return prompt
    
if __name__ == "__main__":
    # prase arguments about LLM model
    parser = argparse.ArgumentParser()
    # parser.add_argument('--model_path', default='Qwen.Qwen2.5-1.5B-Instruct', type=str)
    parser.add_argument('--model_path', default="meta-llama.Meta-Llama-3-8B-Instruct", type=str)
    parser.add_argument('--rule_path', default="rule_mining_neo4j/named_edit_rules.tsv", type=str)
    parser.add_argument('--result_path', default="rule_mining_neo4j/named_edit_rules_llmfiltered_23_final.tsv", type=str)
    args = parser.parse_args()
    
    RULE_PATH = args.rule_path
    RESULT_PATH = args.result_path
    LLM_JUDGE = True
    # rules_info_df = pd.read_csv(RULE_PATH, sep="\t")
    # rules_info_df[""]
    all_raw_rules = []
    with open(RULE_PATH, "r") as fd:
        lines = fd.readlines()
        prompts = []
        for line in lines[1:]:
            elems = line.strip().split("\t")
            match_ratio = elems[-1]
            if float(match_ratio) < 0.1:
                # Although this is LLM filter, pre-exclude those that are truly invalid
                continue
            raw_rule = elems[1:5]
            all_raw_rules.append(raw_rule)
            rule = format_raw_rule(raw_rule)
            prompt = construct_prompt_from_rule(rule)
            prompts.append(prompt)
    with open("rule_prompts.jsonl", "w") as fd:
        for prompt in prompts:
            fd.write(json.dumps(prompt) + "\n")
    print("prompt saved")

    if not LLM_JUDGE:
        exit(0)
    

    
    MODEL_PATH = args.model_path
    DEVICE = "cuda"
    BATCH_SIZE = 50
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

    generator = pipeline('text-generation', model=MODEL_PATH, tokenizer=tokenizer, device=DEVICE)
    print("model loaded")
    # generate all result of prompts using generator
    
    llm_result_saved = []
    # Process prompts in batches of batch_size
    for i in range(0, len(prompts), BATCH_SIZE):
        batch_prompts = prompts[i:i+BATCH_SIZE]
        results = generator(batch_prompts, return_full_text=False, max_new_tokens=100, pad_token_id=generator.tokenizer.eos_token_id)
        for idx, result in enumerate(results):
            judgement = "None"
            result = result[0]["generated_text"]
            llm_result_saved.append(result)
            m = re.search("Answer: (.*)", result)
            if m:
                judgement = m.group(1)
            else:
                # Match "usually true" or "true" or "sometimes true" or "false" or "usually false" or "uncertain" in result
                # m = re.match(r"(usually true|true|)", result.lower())
                m = re.search("(usually true|sometimes true|true|usually false|sometimes false|false|uncertain)", result.lower())
                if m:
                    judgement = m.group(1)
                else:
                    print("fail to match: ", result)
            all_raw_rules[i+idx].append(judgement.lower())
        print(f"{i} prompts processed")
        
    

    print("processing done")
    # save llm output to file together with prompted rules
    save_json = []
    for i in range(len(prompts)):
        prompt_content = prompts[i][-1]["content"]
        res = llm_result_saved[i]
        save_json.append({"prompt": prompt_content, "llm_out": res})
        
    with open("llm_outputs.json", "w") as fd:
        json.dump(save_json, fd)

    with open(RESULT_PATH, "w") as fd:
        columns = "\t".join(["condition","subject_entity","relation","object_entity","judgement"]) + "\n"
        fd.write(columns)
        for raw_rule in all_raw_rules:
            fd.write("\t".join(raw_rule) + "\n")
        

