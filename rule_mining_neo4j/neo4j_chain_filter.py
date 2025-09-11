import json
from collections import defaultdict

tail_relation_path = "rule_mining_neo4j/tail_relation_mining_result.json"
head_relation_path = "rule_mining_neo4j/head_relation_mining_result.json"
with open(tail_relation_path, "r") as fd:
    tail_relation_total = json.load(fd)
with open(head_relation_path, "r") as fd:
    head_relation_total = json.load(fd)
    
# open pid_name_map.json
with open("pid_name_map.json", "r") as fd:
    pid_name_map = json.load(fd)
    
tail_relation_filtered = defaultdict(list)
head_relation_filtered = defaultdict(list)

# Divide into 10 intervals: 0-0.1, 0.1-0.2, ..., 0.9-1.0, count total_num / 10000 in each interval
skipped_relations = {'P31', 'P279', 'P361', 'P527', 'P910', 'P301', 
                     'P5008', 'P1151', 'P1204', 'P5125', 'P7084', 
                     'P1465', 'P1753','P6112','P1792','P373','P7867','P1754',
                     'P814', 'P7782', 'P4329','P7561','P6365','P971','P8596','P1791',
                     'P1464', 'P5996','P1740', 'P1424'} # Exclude some relations that are only in wiki database
# These are: instance of, subclass of, part of, has part, topic's main category, category's main topic
tail_stats = defaultdict(int)
count = 0
for pID in tail_relation_total.keys():
    for r1, (match_num, total_num, ratio) in tail_relation_total[pID].items():
        if r1 in skipped_relations:
            continue
        tail_stats[int(total_num / 1000)] += 1
        # if total_num / 10000 > 0.95:
        #     print(pid_name_map[pID], "|", pid_name_map[r1], match_num, total_num, total_num / 10000)
        #     count+=1
        if total_num / 10000 > 0.8:
            tail_relation_filtered[pID].append((r1, total_num / 10000))
print(count)
head_stats = defaultdict(int)
for pID in head_relation_total.keys():
    for r1, (match_num, total_num) in head_relation_total[pID].items():
        head_stats[int(total_num / 1000)] += 1
        if total_num / 10000 > 0.5:
            print(pid_name_map[pID], "|", pid_name_map[r1], match_num, total_num, total_num / 10000)
        if total_num / 10000 > 0.8:
            head_relation_filtered[pID].append((r1, total_num / 10000))
          
# Sort stats keys by digits
tail_stats = dict(sorted(tail_stats.items()))
head_stats = dict(sorted(head_stats.items()))
print(tail_stats)
print(head_stats)



with open("rule_mining_neo4j/tail_relation_mining_filtered_result.json", "w") as fd:
    json.dump(tail_relation_filtered, fd)
with open("rule_mining_neo4j/head_relation_mining_filtered_result.json", "w") as fd:
    json.dump(head_relation_filtered, fd)        
        
# Write name converted results
tail_relation_filtered_name = defaultdict(list)
head_relation_filtered_name = defaultdict(list)
for pID, relations in tail_relation_filtered.items():
    tail_relation_filtered_name[pid_name_map[pID]] = [(pid_name_map[rID],n) for rID,n in relations]
for pID, relations in head_relation_filtered.items():
    head_relation_filtered_name[pid_name_map[pID]] = [(pid_name_map[rID],n) for rID,n in relations]
with open("rule_mining_neo4j/tail_relation_named_filtered_result.json", "w") as fd:
    json.dump(tail_relation_filtered_name, fd)
with open("rule_mining_neo4j/head_relation_named_filtered_result.json", "w") as fd:
    json.dump(head_relation_filtered_name, fd)