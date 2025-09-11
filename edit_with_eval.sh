export HF_ENDPOINT=https://hf-mirror.com

model=$1
data_path=$2
rollback=$3
datatype=$4

echo "======== edit $model using $data_path with $rollback ========="

# for edit_met in MEMIT-Merge FT; do
# for edit_met in MEMIT-Merge MEMIT ROME LoRA R-ROME FT GRACE MEND SERAC  ; do
# for edit_met in ROME; do
# for edit_met in  MEMIT MEMIT-Merge MEND LoRA; do
for edit_met in MEMIT MEMIT-Merge LoRA FT; do
# for edit_met in N-MEMIT MEMIT-Merge LoRA MEMIT ROME; do
    echo "========================= Start Edit Method: $edit_met ========================="
    
    if [ $rollback = 'rollback' ]
    then
        python edit_with_eval.py \
            --editing_method=$edit_met \
            --hparams_dir=./hparams/$edit_met/$model \
            --data_dir=$data_path \
            --datatype=$datatype \
            --rollback
    else
        python edit_with_eval.py \
            --editing_method=$edit_met \
            --hparams_dir=./hparams/$edit_met/$model \
            --data_dir=$data_path \
            --datatype=$datatype
    fi
done

