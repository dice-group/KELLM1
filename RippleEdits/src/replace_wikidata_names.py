# 读取 json, 把其中所有 QXXX 的 id 读取出来，然后用 get_label 函数获取对应的 label，用 label 替换原来的 id，最后保存到文件中。
import json

def string_is_wikidata_id(string):
    return string.startswith('Q') and string[1:].isdigit()

wikidata_ids = {}
with open('wikidata_ids.json', 'r') as f:
    raw_wikidata_ids = json.load(f)
    for k, v in raw_wikidata_ids.items():
        if v is not None and string_is_wikidata_id(k):
            wikidata_ids[k] = v

with open('RippleEdits/src/wikidata/ent_label2id.json/ent_label2id.json', 'r') as f:
    ent_label2id = json.load(f)

for k, v in ent_label2id.items():
    wikidata_ids[v] = k

wikidata_ids['Q103967305'] = "Alice in borderland"
wikidata_ids['Q297173'] = "Bam Margera"
wikidata_ids['Q6084644'] = 'Ismael "El Mayo" Zambada'
wikidata_ids['Q55436290'] = "Barbie"
wikidata_ids['Q892'] = "J. R. R. Tolkien"
wikidata_ids['Q43715'] = "Vlad Tepes (|||)"
wikidata_ids['Q34836'] = "Ulysses S. Grant"
wikidata_ids['Q9439'] = "Victoria of the United Kingdom"
wikidata_ids['Q452109'] = "Amado Carrillo Fuentes"
wikidata_ids['Q106298596'] = "Salaar"
wikidata_ids['Q79957364'] = "Capitol Hill's mystery soda machine"
wikidata_ids['Q104643359'] = "Marvel Cinematic Universe Phase Five"
wikidata_ids['Q491318'] = "Lee Jeong-jae"
wikidata_ids['Q272201'] = "Liz Truss"
wikidata_ids['Q24237654'] = "Hibatullah Akhundzada"
wikidata_ids['Q57658'] = "Princess Victoria, Marchioness of Milford Haven"
wikidata_ids['Q104214723'] = "deaths in 2021"
wikidata_ids['Q4045981'] = "Joseph James DeAngelo"
wikidata_ids['Q167696'] = "Nicole uzan"
wikidata_ids['Q239505'] = "Shivaji Bhosle I"
wikidata_ids['Q79800'] = "Argentina national association football team"
wikidata_ids['Q3243931'] = "historical rankings of presidents of the United States"
wikidata_ids['Q38668629'] = "Prince Louis of Wales"
wikidata_ids['Q52151598'] = "Juice WRLD"
wikidata_ids['Q108919637'] = "Royal Rumble"

label2id = {}
for k, v in wikidata_ids.items():
    label2id[v] = k



def replace_wikidata_ids(data):
    if isinstance(data, dict):
        for key, value in data.items():
            if isinstance(value, str):
                if string_is_wikidata_id(value):
                    if value in wikidata_ids:
                        data[key] = wikidata_ids[value]
                else:
                    val_ls = value.split(" ")
                    for i, v in enumerate(val_ls):
                        if string_is_wikidata_id(v):
                            if v in wikidata_ids:
                                val_ls[i] = wikidata_ids[v]
                            else:
                                print("key not found")
                    data[key] = " ".join(val_ls)
            else:
                replace_wikidata_ids(value)
    elif isinstance(data, list):
        for ind, item in enumerate(data):
            if isinstance(item, str):
                if string_is_wikidata_id(item):
                    if item in wikidata_ids:
                        data[ind] = wikidata_ids[item]
                else:
                    val_ls = item.split(" ")
                    for i, v in enumerate(val_ls):
                        if string_is_wikidata_id(v):
                            if v in wikidata_ids:
                                val_ls[i] = wikidata_ids[v]
                            else:
                                print("key not found")
                    data[ind] = " ".join(val_ls)
                # if item in wikidata_ids:
                #     data[i] = wikidata_ids[item]
            else:
                replace_wikidata_ids(item)
    return data

def check_subject_in_prompt(data):
    edit = data["edit"]
    if not (edit["subject_id"] in edit["prompt"]):
        print(f'Subject {edit["subject_id"]}, id {label2id[edit["subject_id"]]} not in {edit["prompt"]}')
        return False
    if not edit["subject_id"]:
        print(f'subject not exist in {edit["prompt"]}')
        return False
    return True
"""
wikidata_ids['Q239505'] = "Shivaji Bhosle I"
wikidata_ids['Q79800'] = "Argentina national association football team"
wikidata_ids['Q3243931'] = "historical rankings of presidents of the United States"
wikidata_ids['Q38668629'] = "Prince Louis of Wales"
wikidata_ids['Q52151598'] = "Juice WRLD"
wikidata_ids['Q108919637'] = "Royal Rumble"
wikidata_ids['Q103967305'] = "Alice in borderland"
wikidata_ids['Q297173'] = "Bam Margera"
wikidata_ids['Q6084644'] = "Ismael "El Mayo" Zambada"
wikidata_ids['Q55436290'] = "Barbie"
wikidata_ids['Q892'] = "J. R. R. Tolkien"
wikidata_ids['Q43715'] = "Vlad Tepes (|||)"
wikidata_ids['Q34836'] = "Ulysses S. Grant"
wikidata_ids['Q9439'] = "Victoria of the United Kingdom"
wikidata_ids['Q452109'] = "Amado Carrillo Fuentes"
wikidata_ids['Q106298596'] = "Salaar"
wikidata_ids['Q79957364'] = "Capitol Hill's mystery soda machine"
wikidata_ids['Q104643359'] = "Marvel Cinematic Universe Phase Five"
wikidata_ids['Q491318'] = "Lee Jeong-jae"
wikidata_ids['Q272201'] = "Liz Truss"
wikidata_ids['Q24237654'] = "Hibatullah Akhundzada"
wikidata_ids['Q57658'] = "Princess Victoria, Marchioness of Milford Haven"
wikidata_ids['Q104214723'] = "deaths in 2021"
wikidata_ids['Q4045981'] = "Joseph James DeAngelo"
wikidata_ids['Q167696'] = "Nicole uzan"
"""
    # metrics = ["Logical_Generalization", "Compositionality_I", "Compositionality_II", "Subject_Aliasing", "Relation_Specificity", "Forgetfulness"]
    # for metric in metrics:
    #     mls = data[metric]
    #     for m in mls:
    #         for query in m["test_queries"]:
    #             if not (query["subject_id"] in query["prompt"]):
    #                 print(f'Subject {query["subject_id"]} not in {query["prompt"]}')
    #                 return False

FOLDER = "qwen2.5-1.5B-replaced"
# FOLDER = "llama3-8B-replaced"

with open(f'RippleEdits/data/{FOLDER}/popular_raw.json', 'r') as f:
    datas = json.load(f)
    for i, data in enumerate(datas):
        replace_wikidata_ids(data)
        if not check_subject_in_prompt(data):
            print(f"check {i} ------------")
            
        # check if subject_id in prompt


with open(f'RippleEdits/data/{FOLDER}/popular.json', 'w') as f:
    json.dump(datas, f)

print("done")
