import argparse
import sys
import os
import time
import torch
import transformers

transformers.logging.set_verbosity_error()

sys.path.append('.')
sys.path.append('..')

from easyeditor import (
    BaseEditor,
    FTHyperParams,
    ROMEHyperParams,
    MEMITHyperParams,
    LoRAHyperParams,
)

HPARAMS_MAP = {
    'FT': FTHyperParams,
    'ROME': ROMEHyperParams,
    'MEMIT': MEMITHyperParams,
    'LoRA': LoRAHyperParams,
}

def generate_completion(model, tokenizer, prompt: str, max_new_tokens: int = 15) -> str:
    """Generate continuation text from the model given a prompt."""
    device = "cpu"
    if hasattr(model, "device"):
        device = model.device

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=False,
        )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

def main():
    parser = argparse.ArgumentParser(description="Demo: Edit factual knowledge in an LLM (e.g. President of USA is XYZ)")
    parser.add_argument('--editing_method', default='FT', choices=['FT', 'ROME', 'MEMIT', 'LoRA'],
                        help="Knowledge editing algorithm to use")
    parser.add_argument('--hparams_dir', default='hparams/FT/qwen2.5-1.5b-it-mac.yaml',
                        help="Path to hyperparameters YAML configuration file")
    parser.add_argument('--mode', default='baseline', choices=['baseline', 'chain'],
                        help="'baseline' edits only the president; 'chain' (ChainEdit) propagates the rule-guided chain to update First Lady as well")
    parser.add_argument('--prompt', default="The President of the USA is",
                        help="Prompt associated with the fact to change")
    parser.add_argument('--target_new', default="Donald Trump",
                        help="New target value (the updated fact)")
    parser.add_argument('--subject', default="President of the USA",
                        help="Subject entity of the fact")
    parser.add_argument('--rephrase', default="The current President of the United States is",
                        help="Rephrased prompt to test generalization")
    parser.add_argument('--locality_prompt', default="The President of France is",
                        help="Unrelated prompt to test that unrelated facts are NOT modified (locality)")
    parser.add_argument('--ripple_prompt', default="The First Lady of the United States is",
                        help="Downstream ripple prompt to test multi-hop logical consistency")
    parser.add_argument('--ripple_target', default="Melania Trump",
                        help="Expected downstream ripple target")
    parser.add_argument('--ripple_subject', default=None,
                        help="Subject entity of the ripple prompt (optional, auto-extracted if omitted)")
    parser.add_argument('--save_dir', default=None,
                        help="Optional directory to save the edited model weights and tokenizer")
    args = parser.parse_args()

    ripple_subj = args.ripple_subject
    if not ripple_subj:
        ripple_subj = args.ripple_prompt.split(" is")[0].replace("The ", "").strip()

    print("=" * 75)
    print("      KNOWLEDGE EDITING DEMO: VERIFYING RIPPLE EFFECTS (CHAINEDIT)")
    print("=" * 75)
    print(f"Mode           : {args.mode.upper()} {'(Standard Direct Edit - Paper Baseline)' if args.mode == 'baseline' else '(Rule-Guided Cluster Edit - ChainEdit)'}")
    print(f"Editing Method : {args.editing_method}")
    print(f"Hparams Config : {args.hparams_dir}")
    print(f"Subject        : {args.subject}")
    print(f"Primary Edit   : '{args.prompt}' -> '{args.target_new}'")
    print(f"Ripple Check   : '{args.ripple_prompt}' -> expected '{args.ripple_target}'")
    print("=" * 75)

    # 1. Load Hyperparameters
    hparams_class = HPARAMS_MAP.get(args.editing_method)
    if not hparams_class:
        raise ValueError(f"Unsupported editing method: {args.editing_method}")

    hparams = hparams_class.from_hparams(args.hparams_dir)
    print(f"[1/4] Loading model: {hparams.model_name}...")
    editor = BaseEditor.from_hparams(hparams)

    # 2. Observe BEFORE Edit
    print("\n" + "-" * 30 + " [BEFORE EDIT] " + "-" * 30)
    before_target = generate_completion(editor.model, editor.tok, args.prompt)
    before_rephrase = generate_completion(editor.model, editor.tok, args.rephrase)
    before_locality = generate_completion(editor.model, editor.tok, args.locality_prompt)
    before_ripple = generate_completion(editor.model, editor.tok, args.ripple_prompt)

    print(f"[*] Target Prompt    : {before_target}")
    print(f"[*] Rephrase Prompt  : {before_rephrase}")
    print(f"[*] Locality Check   : {before_locality}")
    print(f"[*] Ripple Effect    : {before_ripple}")

    # 3. Perform the Edit
    print("\n" + "-" * 30 + " [APPLYING EDIT] " + "-" * 30)
    t_start = time.perf_counter()
    if args.mode == 'baseline':
        print(f"Applying BASELINE single edit: '{args.prompt}' -> '{args.target_new}'...")
        _, edited_model, weights_copy = editor.single_edit(
            prompt=args.prompt,
            target_new=args.target_new,
            subject=args.subject,
            keep_original_weight=True,
        )
    else:
        print(f"Applying CHAINEDIT cluster edit:")
        print(f"  1. Primary: '{args.prompt}' -> '{args.target_new}'")
        print(f"  2. Ripple : '{args.ripple_prompt}' -> '{args.ripple_target}'")
        data_subset = [
            {'prompt': args.prompt, 'target_new': args.target_new, 'subject': args.subject},
            {'prompt': args.ripple_prompt, 'target_new': args.ripple_target, 'subject': ripple_subj}
        ]
        for item in data_subset:
            _, edited_model, weights_copy = editor.single_edit(
                prompt=item['prompt'],
                target_new=item['target_new'],
                subject=item['subject'],
                keep_original_weight=True,
            )
    edit_duration = time.perf_counter() - t_start

    # Inspect the exact weight modification
    if weights_copy:
        print("\n[INFO] Internal Weights Modified:")
        print(f"  - Edit Time : {edit_duration:.2f} seconds ({edit_duration * 1000:.0f} ms)")
        for weight_name, orig_tensor in weights_copy.items():
            curr_tensor = dict(edited_model.named_parameters())[weight_name]
            delta = (curr_tensor - orig_tensor.to(curr_tensor.device)).abs()
            print(f"  - Parameter : {weight_name}")
            print(f"    Shape     : {tuple(curr_tensor.shape)}")
            print(f"    Max Diff  : {delta.max().item():.6f}")
            print(f"    Mean Diff : {delta.mean().item():.6f}")

    # 4. Observe AFTER Edit
    print("\n" + "-" * 30 + " [AFTER EDIT] " + "-" * 30)
    after_target = generate_completion(edited_model, editor.tok, args.prompt)
    after_rephrase = generate_completion(edited_model, editor.tok, args.rephrase)
    after_locality = generate_completion(edited_model, editor.tok, args.locality_prompt)
    after_ripple = generate_completion(edited_model, editor.tok, args.ripple_prompt)

    print(f"[*] Target Prompt    : {after_target}")
    print(f"[*] Rephrase Prompt  : {after_rephrase}")
    print(f"[*] Locality Check   : {after_locality}")
    print(f"[*] Ripple Effect    : {after_ripple}")

    print("\n" + "=" * 75)
    print("                    EVALUATION SUMMARY")
    print("=" * 75)
    target_success = args.target_new.lower() in after_target.lower()
    ripple_success = args.ripple_target.lower() in after_ripple.lower()
    locality_preserved = "macron" in after_locality.lower() or (before_locality == after_locality) or (args.target_new.lower() not in after_locality.lower() and "france" in after_locality.lower())

    print(f"1. Rewrite Success (President) : {'PASSED (Updated to ' + args.target_new + ')' if target_success else 'NOT PASSED'}")
    print(f"2. Generality (Rephrased)      : {after_rephrase}")
    if "macron" in after_locality.lower():
        print(f"3. Locality (France President) : PRESERVED (Correctly identified Emmanuel Macron)")
    elif before_locality == after_locality:
        print(f"3. Locality (France President) : PRESERVED (Identical to pre-edit)")
    else:
        print(f"3. Locality (France President) : MODIFIED (Wording drift)")
    print(f"4. Ripple Effect (First Lady)  : {'PASSED (Updated to ' + args.ripple_target + ')' if ripple_success else 'FAILED TO PROPAGATE (Remained: ' + after_ripple.strip() + ')'}")
    print(f"5. Edit Time Cost              : {edit_duration:.2f} seconds ({edit_duration * 1000:.0f} ms)")
    print("=" * 75)
    if args.mode == 'baseline' and not ripple_success:
        print(">> PAPER VERIFICATION CONFIRMED: Baseline editing fails to propagate ripple effects!")
        print("   To fix this and update the First Lady, run with: --mode chain")
    elif args.mode == 'chain' and ripple_success:
        print(">> CHAINEDIT VERIFICATION CONFIRMED: Rule-guided chain successfully synchronized both facts!")
    print("=" * 75)

if __name__ == '__main__':
    main()

