# from wikidata.utils import get_label, load_json, ent_label2id, subject_relation_to_targets, ent_to_relation_ids
import json
import csv
import os
import functools
from collections import defaultdict
from qwikidata.linked_data_interface import get_entity_dict_from_api
from qwikidata.entity import WikidataItem
from qwikidata.sparql import return_sparql_query_results
import zipfile
import json
import tqdm
@functools.lru_cache()
def wikidata_item_given_id(ent_id: str):
    try:
        return WikidataItem(get_entity_dict_from_api(ent_id))
    except:
        return None

def get_label(ent_id: str):
    if isinstance(ent_id, list):
        if len(ent_id) > 0:
            ent_id = ent_id[0]
        else:
            return ent_id
    if ent_id[0] != 'Q':
        return ent_id
    item = wikidata_item_given_id(ent_id)
    if item is not None:
        label = item.get_label()
    else:
        return None
    if label is not None and not label:
        label = item.get_label("mul")
        
    # if label is None:
    #     return ent_id
    return label

# get all wikidata ids in the dataset
path = 'D:\codes\model_edit\easy_edit\RippleEdits\data\popular.json'


wikidata_ids = dict()

with open('D:\codes\model_edit\easy_edit\RippleEdits\src\wikidata_ids3.json', 'r') as f:
    raw_wikidata_ids = json.load(f)
for k, v in raw_wikidata_ids.items():
    if v is not None and k.startswith('Q') and k[1:].isdigit() and v:
        wikidata_ids[k] = v

none_records = []

def recursively_get_ids(data):
    if isinstance(data, dict):
        for key, value in data.items():
            recursively_get_ids(value)
    elif isinstance(data, list):
        for item in data:
            recursively_get_ids(item)
    elif isinstance(data, str) and data.startswith('Q') and data[1:].isdigit():
        if data not in wikidata_ids:
            label = get_label(data)
            if label is None or not label:
                none_records.append(data)
                print(f'No label for {data}\n')
            wikidata_ids[data] = label

# read the json file, get all "QXXX" pattern ids

with open(path, 'r') as f:
    data = json.load(f)
    for item in tqdm.tqdm(data):
        recursively_get_ids(item)
            # if 'Q' in value:
            #     wikidata_ids[value] = get_label(value)
with open('wikidata_ids3.json', 'w') as f:
    json.dump(wikidata_ids, f)                

with open('none_records.json', 'w') as f:
    json.dump(none_records, f)                
