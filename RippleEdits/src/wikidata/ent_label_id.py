import json
from utils import get_label

with open("RippleEdits/src/wikidata/ent_label2id.json", 'r', encoding='utf-8') as f:
    ENT_LABEL2ID = json.load(f)

with open("RippleEdits/src/wikidata_ids.json", 'r', encoding='utf-8') as f:
    more = json.load(f)



ENT_ID2LABEL = {}
for k, v in more.items():
    if v is None or not v:
        continue
    ENT_ID2LABEL[k] = v
for k, v in ENT_LABEL2ID.items():
    ENT_ID2LABEL[v] = k

    
def get_label_from_id(id):
    if id in ENT_ID2LABEL:
        ent_label = ENT_ID2LABEL[id]
    else:
        ent_label = get_label(id)
    return ent_label