model=$1
data_path=$2
LRA_sig=$3
rollback=$4
aug_batch_edit=$5
edit_met=$6

echo "======== edit $model using $data_path with aug_sig $LRA_sig with $rollback / $aug_batch_edit ========="

command_str="
python edit_with_custom_eval.py 
--data_dir=$data_path
--LRA_sig=$LRA_sig"

if [ $rollback = 'rollback' ]
then
    command_str="${command_str} --rollback"
fi
if [ $aug_batch_edit = 'aug_batch_edit' ]
then
    command_str="${command_str} --aug_batch_edit"
fi

# for edit_met in MEMIT-Merge LoRA MEMIT K-MEMIT LoRA; do
# for edit_met in N-MEMIT ; do
# for edit_met in MEMIT-Merge ; do
# for edit_met in MEMIT-Merge LoRA MEMIT N-MEMIT ; do
# for edit_met in ROME R-ROME FT; do
echo "========================= Start Edit Method: $edit_met ========================="
command_str_eval="${command_str} --editing_method=$edit_met --hparams_dir=./hparams/$edit_met/$model"
echo $command_str_eval
eval $command_str_eval

