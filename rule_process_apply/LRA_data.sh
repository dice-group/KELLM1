

python rule_process_apply/LRA_data_generate.py --model_path=Qwen.Qwen2.5-1.5B-Instruct --rule_path=rule_process_apply/data/customized_edit_rules.tsv  --file_path=RippleEdits/data/qwen2.5-1.5B-filtered/filtered_test_cf_full.json --output_sig=qwen_test_cf__filtered
python rule_process_apply/LRA_data_generate.py --model_path=meta-llama.Meta-Llama-3-8B-Instruct --rule_path=rule_process_apply/data/customized_edit_rules.tsv  --file_path=RippleEdits/data/llama3-8B-replaced/replaced_test_cf.json --output_sig=llama_replaced
# python LRA_data_generate.py --model_path=Qwen.Qwen2.5-1.5B-Instruct --rule_path=rule_process_apply/data/customized_edit_rules.tsv  --file_path=RippleEdits/data/original/test_cf.json --output_sig=qwen2.5-1.5B-Instruct
python rule_process_apply/LRA_data_generate.py --model_path=Qwen.Qwen2.5-1.5B-Instruct --rule_path=rule_process_apply/data/customized_edit_rules.tsv  --file_path=RippleEdits/data/in_prompt/midknolwedge_nobadsubject_test_cf.json --output_sig=qwen_inprompt
