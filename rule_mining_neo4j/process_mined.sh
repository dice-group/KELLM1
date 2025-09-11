raw_rule_json=$1
llm_filter_or_not=$2
result_path=$3

formatted_rule_json="intermediate_files/formatted_rules.tsv"
filtered_output_path="intermediate_files/filtered_rules.tsv"
edit_rule_path="intermediate_files/edit_rules.tsv"
named_edit_rule_path="intermediate_files/named_edit_rules.tsv"

python multihop_rule_formatter.py --input_file $raw_rule_json --filtered_output_path $filtered_output_path --formatted_output_path $formatted_rule_json

python rule_to_edit_rule.py --file_path $formatted_rule_json --dataset_type "RIPPLE" --edit_rule_path $edit_rule_path --named_edit_rule_path $named_edit_rule_path


if [ "$llm_filter_or_not" = "llm" ]; then
    python rule_filtering_llm.py --rule_path $named_edit_rule_path --result_path $result_path
    python final_filter.py --input_file $result_path --output_file $result_path + "_final" --llm_filter
else
    python final_filter.py --input_file $named_edit_rule_path --output_file $result_path
fi





