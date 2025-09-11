"""
Input data, extract triples, apply rules to generate new data

// edit: A mother B
// rule: grandmother <- father, mother
// augment: "who" grandmother B
// ask LLM: "who" father A => C
// result: "C grandmother B"
// rule: grandfather <- grandmother, husband
// ask LLM: "who" father A => C
// result: D grandfather B
"""
import os
import json
import argparse
import pandas as pd
import torch
from transformers import AutoTokenizer, pipeline
import difflib
from tqdm import tqdm
from collections import defaultdict
from nltk.corpus import wordnet as wn

NOUNS = {x.name().split('.', 1)[0] for x in wn.all_synsets('n')}

NOUNS.add("grandmother")
NOUNS.add("grandfather")
NOUNS.add("religion or worldview")


FEW_SHOTS_MESSAGE = [
    {"role": "system", "content": "You are a knowledge assistant. You always answer questions directly by a name without any explaination or reasoning. You shall never applogize or ask questions. If you don't know the answer, just say 'None'."},
    {"role": "user", "content": "What is the name of the entity whose husband is Donald Trump?"},
    {"role": "assistant", "content": "Melania"},
    {"role": "user", "content": "The occupation of Barack Obama is"},
    {"role": "assistant", "content": "president"},
]
# https://stanfordnlp.github.io/CoreNLP/openie.html#api
# Default value of openie.affinity_probability_cap was 1/3.

# export CORENLP_HOME=.stanfordnlp_resources/stanford-corenlp-4.5.3
def similar_diff_qk_ratio(str1, str2):
    return difflib.SequenceMatcher(None, str1, str2).quick_ratio()

def ratio(a, b):
    return round(difflib.SequenceMatcher(None, a, b).ratio(), 2)

def query_LLM(generator, entity, relation, edit_memory, inverse=False):
    """
    inverse: if False, query 'entity' as subject of 'relation'. otherwise entity is object
    """
    if entity + "__" + relation in edit_memory:
        return edit_memory[entity + "__" + relation]
        
    isnoun = False
    if relation in NOUNS:
        isnoun= True
    if not inverse:
        # Generate fixed format for extended words
        if isnoun:
            query_str = f"The {relation} of {entity} is " # the occupation of Vladimir Titenko is director
        else:
            query_str = f"{entity} {relation} " # WW2 follows WW1
    else:

        if isnoun:
            query_str = f"What is the name of the entity whose {relation} is {entity}?"
        else:
            query_str = f"What is the name of the entity that {relation} {entity}?"

    formatted_queries = FEW_SHOTS_MESSAGE +  [{"role": "user", "content": query_str}]
    retrived_entity = generator(formatted_queries, **generation_args)[0]['generated_text']
    if 'None' in retrived_entity:
        return None
    edit_memory[entity + "__" + relation] = retrived_entity
    return retrived_entity

def sequential_query(s_ls, ent_index, temp_entity, generator, edit_memory):                
    for rel in reversed(s_ls[:ent_index]):
        rel = rel.strip()
        temp_entity = query_LLM(generator, temp_entity, rel, edit_memory, inverse=True)
        if temp_entity is None:
            # Any intermediate query failure completely interrupts
            return None
    for rel in s_ls[ent_index+1:]:
        rel = rel.strip()
        temp_entity = query_LLM(generator, temp_entity, rel, edit_memory, inverse=False)
        if temp_entity is None:
            return None
    return temp_entity  

def relation_extraction_prompt(all_relations, sentence, sbj, obj, include_all_relations=False):
    pre_prompt = ("You are a professional relation extraction bot. Extract the relation between two entities based on a given sentence using words inside sentence, "
    "and output the relation only without any other words. The relation extracted is the relation of subject entity to object entity. "
    "Try to use words that are part of the sentence as output. "
    "Treat all sentences as correct sentences and don't apology, explain or point out mistakes. "
    "Avoid using unspecific relation such as 'associated with'.")
    if not include_all_relations:
        # pre_prompt = f"Extract the relation between two entities based on a given sentence, " # LLAMA3 context 只有 8K 不足以容纳 all_relations
        pass
    else:
        pre_prompt += f" Relation extracted must be one of following: {all_relations} . "

    # pre_prompt = f"Extract the relation between two entities based on a given sentence, " # LLAMA3 context 只有 8K 不足以容纳 all_relations
    # pre_prompt = f"Extract the relation between two entities based on a given sentence, and relation extracted shall be one of following: {all_relations}. "
    prompt = f"Extract the relation between '{sbj}' and '{obj}' from the following sentence: ''{sentence}.''"

    formatted_prompt = [
            {'role': 'system', 'content': pre_prompt},
            {'role': 'user', 'content': "Extract the relation between 'Walter Lollard' and 'Mousehole' from the following sentence: ''The place of death of Walter Lollard is Mousehole.''"}, 
            {'role': 'assistant', 'content': 'place of death'},
            {'role': 'user', 'content': "Extract the relation between 'Vladimir Titenko' and 'director' from the following sentence: ''The occupation of Vladimir Titenko is director.''"}, 
            {'role': 'assistant', 'content': 'occupation'},
            {'role': 'user', 'content': "Extract the relation between 'JinPing Xi' and 'China' from the following sentence: ''The name of the country which JinPing Xi is associated with is China.''"}, 
            {'role': 'assistant', 'content': 'country'},
            {'role': 'user', 'content': prompt}, 
        ]
    return formatted_prompt

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', default='Qwen.Qwen2.5-1.5B-Instruct', type=str)
    parser.add_argument('--file_path', default='./RippleEdits/data/original/test_cf.json', type=str)

    parser.add_argument('--rule_path', default='./rule_process_apply/data/customized_edit_rules.tsv', type=str)

    parser.add_argument('--output_dir', default='./rule_process_apply/data/', type=str)
    parser.add_argument('--output_sig', default='qwen2.5-1.5B-Instruct', type=str)
    parser.add_argument('--multiple_relations', action=argparse.BooleanOptionalAction)
    parser.add_argument('--rel_similarity_score', default=0.8, type=float)
    parser.add_argument('--max_hop', default=2, type=float) # Maximum number of chain extrapolations (0 means no chain, only rule enhancement once)
    args = parser.parse_args()
    
    MODEL_NAME = args.model_path.split("/")[-1].lower()
    REPEAT_EXTRACT_TIMES = 10
    MAX_RETRYS = 10
    NUM_SEQ_RETURN = 3 # Generally the larger the better, limited by whether CUDA OOMs
    
    SIMILAR_THRESHOLD = args.rel_similarity_score

    if not torch.cuda.is_available():
        print("not using cuda")
        exit(0)
    else:
        print("using cuda")


    with open(args.file_path, "r") as fd:
        datas = json.load(fd)

    all_rules_df = pd.read_csv(args.rule_path, sep="\t")
    rules_groupby_key = all_rules_df.groupby('condition').apply(lambda x: x[['subject_entity', 'relation','object_entity']].to_dict('records')).to_dict()


    relation_names_set = set(all_rules_df.condition.unique())



    output_path = args.output_dir + args.output_sig + "/"
    if not os.path.exists(output_path):
        os.makedirs(output_path)

    FORCE_REDO = False # DEBUG

 
    MODEL_PATH = args.model_path
    # MODEL_PATH = "gemma-1.1-2b-it"
    # MODEL_PATH = "openai-community.gpt2-xl"
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    DTYPE = torch.bfloat16

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, padding_side='left')
    generator = pipeline('text-generation', model=MODEL_PATH, tokenizer=tokenizer,
                        device=device, torch_dtype=DTYPE)
    generator.model.config.pad_token_id = generator.model.config.eos_token_id
    generator.tokenizer.pad_token_id = generator.model.config.eos_token_id
    
    generation_args = {
        "max_new_tokens": 10,
        "return_full_text": False,
        "num_beams":1,
        "do_sample": False,
        "pad_token_id": generator.tokenizer.eos_token_id,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 50,
    }
    relation_names_ls = list(relation_names_set)
    all_relations = " || ".join(relation_names_ls)
    
    edit_triple_ls = []
    edit_data_file_path = output_path + args.model_path.split("/")[-1] + f"{SIMILAR_THRESHOLD}_{'multiple' if args.multiple_relations else 'single'}_" + "edit_data.tsv"
    if not os.path.isfile(edit_data_file_path) or FORCE_REDO:
        # Extract relation from edit target sentence. If already extracted, don't extract again
        # pre_prompt = f"Extract the relation between two entities based on a given sentence, and relation extracted shall be one of following: {all_relations}. "
        # def data_relextract_stream(datas_to_extract):
        #     for data in datas_to_extract:
        #         # extract relation between 2 sentence
        #         sentence = data["prompt"] + " " + data["ground_truth"]
        #         sbj = data["subject"]
        #         obj = data["ground_truth"]
        #         formatted_prompt = relation_extraction_prompt(all_relations, sentence, sbj, obj)
        #         chat_prompt  = tokenizer.apply_chat_template(formatted_prompt, tokenize=False, add_generation_prompt=True)
        #         yield chat_prompt

        # rel_extract_idx = 0
        for rel_extract_idx in tqdm(range(len(datas)), desc="extracting relation", total=len(datas)):
            relation_stat = {}
            curr_data = datas[rel_extract_idx]
            relation_found = False
            likely_names = []
            if "relation" in curr_data:
                edit_triple_ls.append([rel_extract_idx+1, curr_data["subject"], curr_data["relation"], curr_data["target_new"]])
                continue
            
            sentence = curr_data['prompt'] + " " + curr_data["ground_truth"]
            formatted_prompt = relation_extraction_prompt(all_relations, sentence, curr_data["subject"], curr_data["ground_truth"], include_all_relations=True)
            ind = 0
            retry = 0
            while ind < REPEAT_EXTRACT_TIMES:
                if retry > MAX_RETRYS:
                    break
                for relation_extracted in generator(formatted_prompt, return_full_text=False, max_new_tokens=10, temperature=0.7, num_return_sequences=NUM_SEQ_RETURN, do_sample=True,  pad_token_id=generator.tokenizer.eos_token_id):
                    retry += 1
                    rel_name = relation_extracted['generated_text']
                    if rel_name in ["relation"] or "associat" in rel_name:
                        continue 
                    rel_name = rel_name.replace("relation", "")
                    rel_name = rel_name.replace("of association", "")
                    if not rel_name.strip():
                        continue
                    matchnames = difflib.get_close_matches(rel_name, relation_names_ls, n=1, cutoff=SIMILAR_THRESHOLD)
                    if not matchnames:
                        continue
                    likely_names += matchnames
                    ind += 1
                    # print(rel_name, likely_names)
                        # if len(likely_names) > 0 and likely_names[0] != "associated with":
                            # relation_found = True
            likely_names = [ln for ln in likely_names if ln not in ["None of above", "associated with", "relation"]]
            # If no similar found or most similar is "associated with", "relation" such vague ones, don't use any. 
            
            for relation_name in set(likely_names):
                edit_triple_ls.append([rel_extract_idx+1, curr_data["subject"], relation_name, curr_data["target_new"]])
                        # "relation" column is actually not very useful in the enhancement process, the key here is PID not name

            # rel_extract_idx += 1
        print("Relation extraction finished")
        with open(args.file_path, "w") as fd:
            json.dump(datas, fd)
        edit_data = pd.DataFrame(edit_triple_ls, columns=["id", "sub_entity", "relation", "obj_entity"])
        # edit_data.insert(0, "id", edit_data.index+1) # id is index
        edit_data.to_csv(edit_data_file_path, sep="\t", index=False)
    else:
        edit_data = pd.read_csv(edit_data_file_path, sep="\t")
        # if not os.path.isfile(edit_data_file_path):

    augmented_ls = []
    edit_data.insert(1, "depth", 0) # DFS depth, avoid exceeding max_hop

    # Mainly to continue running enhancement when halfway through enhancement
    USE_STORE = False # Whether to use global_entity_queried_store, faster when enabled
    global_entity_queried_store = {} # store subject__relation as key to get object, and relation__object as key to get subject
    if USE_STORE:
        global_entity_queried_store_path = os.path.join(output_path, "global_entity_queried_store.json")
        if os.path.isfile(global_entity_queried_store_path):
            try:
                with open(global_entity_queried_store_path, "r") as fd:
                    global_entity_queried_store = json.load(fd)
            except:
                print(global_entity_queried_store_path + "not exist or not json format")
        global_entity_queried_store_fd = open(global_entity_queried_store_path, "w")

    edit_data_size = len(edit_data)
    print(f"Start adding augmented edit triple. Total edit data size is {edit_data_size}")
    # (314, 0, nan, 'award received', 'Sir Bernard Heinze Memorial Award')
    augmented_ls = []
    records = edit_data.to_records(index=False)
    for edit_triple in tqdm(records, desc="augmenting edit triple"):
        edit_memory = dict() # Used to save query content when querying LLM (also ensures some consistency)
        augment_memory = dict() # Avoid multiple different objects during augmentation for the same subject relation
        rules_to_apply = []
        if edit_triple["relation"] in rules_groupby_key:
            rules_to_apply = rules_groupby_key[edit_triple["relation"]]
        try:
            ori_sr_key = edit_triple['sub_entity'] + "__" + edit_triple['relation']
        except:
            print(f"fail at ({edit_triple['object_entity']})")
            continue
        # edit_memory[ori_sr_key] = edit_triple["obj_entity"] # Avoid duplicate enhancement
        augment_memory[ori_sr_key] = edit_triple["obj_entity"] # Avoid duplicate enhancement
        for rule in rules_to_apply:
            aug_subject_raw = rule["subject_entity"].strip()
            aug_object_raw = rule["object_entity"].strip()
            aug_relation_raw = rule["relation"].strip()
            aug_relation = aug_relation_raw # augrelation, no multiple items case now
            for i, raw_template in enumerate([aug_subject_raw, aug_object_raw]):
                # In raw_template, use parentheses to express priority, consider parentheses priority when parsing
                # Start parsing from innermost parentheses, then layer by layer outward
                # Content in parentheses has highest priority, once parsed, don't parse content in parentheses again. Also parse from left to right
                if "X" not in raw_template and "Y" not in raw_template:
                    # For those without X and Y, it's a fixed word, no need to parse further
                    if i == 0:
                        aug_subject = temp_entity
                    else:
                        aug_object = temp_entity
                    continue
                ent_index = -1
                temp_entity = None
                while "(" in raw_template: # TODO: Shouldn't have parentheses in relation or entity cases right..
                    start = raw_template.rfind("(")
                    end = raw_template.find(")", start)
                    inner_template = raw_template[start+1:end]
                    s_ls = inner_template.split("|")
                    if ent_index == -1:
                        # first time
                        temp_entity = edit_triple['sub_entity'] if "X" in s_ls else edit_triple['obj_entity']
                        ent_index = s_ls.index("X") if "X" in s_ls else s_ls.index("Y")
                    else:
                        ent_index = s_ls.index(temp_entity)
                    temp_entity = sequential_query(s_ls, ent_index, temp_entity, generator, edit_memory)
                    if temp_entity is None:
                        break
                    if "(" in temp_entity or ")" in temp_entity:
                        temp_entity = temp_entity.replace("(", " ").replace(")", " ")
                    raw_template = raw_template[:start] + temp_entity + raw_template[end+1:]
                else:
                    s_ls = raw_template.split("|")
                    if ent_index != -1:
                        temp_entity = sequential_query(s_ls, ent_index, temp_entity, generator, edit_memory)
                    else:
                        temp_entity = edit_triple['sub_entity'] if "X" in s_ls else edit_triple['obj_entity']
                        ent_index = s_ls.index("X") if "X" in s_ls else s_ls.index("Y")
                        if ent_index != -1:
                            temp_entity = sequential_query(s_ls, ent_index, temp_entity, generator, edit_memory)
                            
                if temp_entity is None:
                    # If subject or object query fails, stop enhancement
                    aug_subject = aug_object = None
                    break
                # Not a loop, just processing two, first is subject, then object
                if i == 0:
                    aug_subject = temp_entity
                else:
                    aug_object = temp_entity
            if aug_subject is None or aug_object is None:
                continue
                
            sr_key = aug_subject + "__" + aug_relation
            if sr_key in augment_memory:
                continue
            augment_memory[sr_key] = aug_object # Won't do multiple augmentations for the same entity_relation
            #     pass
            # else:
            #     # Assume subject__relation results are unique. If a subject needs to edit multiple siblings it would be invalid
            #     # In this case, knowledge used in reasoning parts of previous augmentation would actually be edited next
            #     # So in augmentation reasoning, all parts are treated as original knowledge, not using edited knowledge for operations
            #     pass
                
            # Add newly generated LRA edit triple to edit_data
            # augmented_ls.append((aug_subject, aug_relation, aug_object))
            # Directly organize natural language sentences for editing
            if aug_relation in NOUNS or aug_relation.split(" ")[-1] in NOUNS:
                aug_sentence = f"The name of the {aug_relation} of {aug_subject} is"
                # aug_sentence = f"The {aug_relation} of {aug_subject} is {aug_object}"
            else:
                aug_sentence = f"{aug_subject} {aug_relation}"
            augmented_ls.append([edit_triple["id"], aug_sentence, aug_subject, aug_relation, aug_object])

        # Copy from edit_memory to global_entity_queried_store
        if USE_STORE:
            for key in edit_memory.keys():
                if key == ori_sr_key:
                    continue # Exclude edit keys, only save query LLM results
                global_entity_queried_store[key] = edit_memory[key]
            
    if USE_STORE:
        global_entity_queried_store_fd.close()
    # output augmented edit triple
    with open(os.path.join(output_path, f"augmented_edit_data.tsv"), "w") as fd:
        fd.write("edit_id\tsentence\tsub_entity\trelation\tobj_entity\n")
        for aug_edit in augmented_ls:
            fd.write("\t".join([str(x) for x in aug_edit]) + "\n")