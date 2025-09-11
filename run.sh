# nohup sh edit_with_eval.sh qwen2.5-1.5b-it RippleEdits/data/original/test_cf.json rollback knowedit > qwen2_noLRA_rollback_knowedit_testcf_nohup.out

# nohup sh edit_with_custom_eval_met.sh qwen2.5-1.5b-it RippleEdits/data/original/test_cf.json qwen2.5-1.5B-Instruct rollback aug_batch_edit MEMIT-Merge > LRA_rollback_knowedit_testcf_nohup.out

# nohup sh edit_with_custom_eval_met.sh llama3-8b-it RippleEdits/data/llama3-8B-replaced/replaced_test_cf.json llama_replaced rollback aug_batch_edit MEMIT-Merge > MEMIT-Merge.out
# nohup sh edit_with_custom_eval_met.sh qwen2.5-1.5b-it RippleEdits/data/qwen2.5-1.5B-filtered/filtered_test_cf_full.json qwen_test_cf__filtered rollback aug_batch_edit MEMIT-Merge > MEMIT-Merge.out
# nohup sh edit_with_custom_eval_met.sh qwen2.5-1.5b-it RippleEdits/data/in_prompt/midknolwedge_nobadsubject_test_cf.json qwen_inprompt rollback aug_batch_edit MEMIT-Merge > MEMIT-Merge-qwen_inprompt.out

# RippleEdits/data/in_prompt/midknolwedge_nobadsubject_test_cf.json qwen_inprompt


sh edit_with_custom_eval_met.sh qwen2.5-1.5b-it RippleEdits/data/original/test_cf.json qwen2.5-1.5B-Instruct rollback aug_batch_edit MEMIT
sh edit_with_custom_eval_met.sh qwen2.5-1.5b-it RippleEdits/data/original/test_cf.json qwen2.5-1.5B-Instruct rollback aug_batch_edit FT
sh edit_with_custom_eval_met.sh qwen2.5-1.5b-it RippleEdits/data/original/test_cf.json qwen2.5-1.5B-Instruct rollback aug_batch_edit LoRA
sh edit_with_custom_eval_met.sh qwen2.5-1.5b-it RippleEdits/data/original/test_cf.json qwen2.5-1.5B-Instruct rollback aug_batch_edit PMET
