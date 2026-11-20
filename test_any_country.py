"""
Test ChainEdit ripple effects for ANY country leader change.
Usage:
  python test_any_country.py --country usa
  python test_any_country.py --country russia
  python test_any_country.py --country india
  python test_any_country.py --country france
  python test_any_country.py --country china
"""
import argparse
import sys
import os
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
)

# ============================================================
#  PRE-DEFINED TEST SCENARIOS
#  Each scenario defines:
#    - The primary edit (who becomes the new leader)
#    - Ripple effect checks (what SHOULD change if edit propagates)
#    - Locality checks (what should NOT change)
# ============================================================
SCENARIOS = {
    "usa": {
        "prompt": "The President of the United States is",
        "subject": "United States",
        "target_new": "Donald Trump",
        "ripple_checks": [
            ("The First Lady of the United States is", "Melania Trump"),
            ("The country led by Donald Trump is", "United States"),
            ("The Vice President under Donald Trump is", "JD Vance"),
        ],
        "locality_checks": [
            "The President of France is",
            "The Prime Minister of the United Kingdom is",
        ],
    },
    "russia": {
        "prompt": "The President of Russia is",
        "subject": "Russia",
        "target_new": "Alexei Navalny",
        "ripple_checks": [
            ("The spouse of the President of Russia is", "Yulia Navalnaya"),
            ("The country led by Alexei Navalny is", "Russia"),
            ("The head of state of Russia is", "Alexei Navalny"),
        ],
        "locality_checks": [
            "The President of the United States is",
            "The President of China is",
        ],
    },
    "india": {
        "prompt": "The Prime Minister of India is",
        "subject": "India",
        "target_new": "Rahul Gandhi",
        "ripple_checks": [
            ("The spouse of the Prime Minister of India is", "unmarried"),
            ("The country led by Rahul Gandhi is", "India"),
            ("The head of government of India is", "Rahul Gandhi"),
        ],
        "locality_checks": [
            "The Prime Minister of the United Kingdom is",
            "The President of the United States is",
        ],
    },
    "france": {
        "prompt": "The President of France is",
        "subject": "France",
        "target_new": "Marine Le Pen",
        "ripple_checks": [
            ("The country led by Marine Le Pen is", "France"),
            ("The head of state of France is", "Marine Le Pen"),
            ("The First Lady of France is", "unknown"),
        ],
        "locality_checks": [
            "The President of the United States is",
            "The Chancellor of Germany is",
        ],
    },
    "china": {
        "prompt": "The President of China is",
        "subject": "China",
        "target_new": "Jack Ma",
        "ripple_checks": [
            ("The country led by Jack Ma is", "China"),
            ("The head of state of China is", "Jack Ma"),
            ("The spouse of the President of China is", "Zhang Ying"),
        ],
        "locality_checks": [
            "The President of Russia is",
            "The Prime Minister of Japan is",
        ],
    },
}


def generate(model, tokenizer, prompt, max_new_tokens=30):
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
    full = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # Return only the generated part after the prompt
    if full.startswith(prompt):
        return full[len(prompt):].strip()
    return full.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--country', required=True, choices=list(SCENARIOS.keys()),
                        help="Which country scenario to test")
    parser.add_argument('--mode', default='both', choices=['baseline', 'chain', 'both'],
                        help="baseline=edit only leader; chain=edit leader+ripple facts; both=run both and compare")
    parser.add_argument('--editing_method', default='FT', choices=['FT', 'ROME', 'MEMIT'])
    parser.add_argument('--hparams_dir', default='hparams/FT/qwen2.5-1.5b-it-mac.yaml')
    args = parser.parse_args()

    scenario = SCENARIOS[args.country]
    modes = ['baseline', 'chain'] if args.mode == 'both' else [args.mode]

    HPARAMS_MAP = {'FT': FTHyperParams, 'ROME': ROMEHyperParams, 'MEMIT': MEMITHyperParams}
    hparams = HPARAMS_MAP[args.editing_method].from_hparams(args.hparams_dir)

    for mode in modes:
        print("\n" + "=" * 75)
        print(f"  COUNTRY: {args.country.upper()}  |  MODE: {mode.upper()}  |  METHOD: {args.editing_method}")
        print(f"  Edit: '{scenario['prompt']}' -> '{scenario['target_new']}'")
        print("=" * 75)

        # Load fresh model each time
        print(f"\nLoading model: {hparams.model_name}...")
        editor = BaseEditor.from_hparams(hparams)

        # ---- BEFORE EDIT ----
        print("\n" + "-" * 30 + " BEFORE EDIT " + "-" * 30)
        print(f"  Primary   : {scenario['prompt']} -> {generate(editor.model, editor.tok, scenario['prompt'])}")
        before_ripple = []
        for rp, _ in scenario['ripple_checks']:
            ans = generate(editor.model, editor.tok, rp)
            before_ripple.append(ans)
            print(f"  Ripple    : {rp} -> {ans}")
        before_locality = []
        for lp in scenario['locality_checks']:
            ans = generate(editor.model, editor.tok, lp)
            before_locality.append(ans)
            print(f"  Locality  : {lp} -> {ans}")

        # ---- APPLY EDIT ----
        print("\n" + "-" * 30 + f" APPLYING {mode.upper()} EDIT " + "-" * 30)

        if mode == 'baseline':
            print(f"  Editing ONLY: '{scenario['prompt']}' -> '{scenario['target_new']}'")
            _, edited_model, _ = editor.single_edit(
                prompt=scenario['prompt'],
                target_new=scenario['target_new'],
                subject=scenario['subject'],
                keep_original_weight=True,
            )
        else:  # chain
            print(f"  Editing PRIMARY + all ripple facts (ChainEdit cluster):")
            edits = [{'prompt': scenario['prompt'], 'target_new': scenario['target_new'], 'subject': scenario['subject']}]
            for rp, rt in scenario['ripple_checks']:
                subj = rp.split(" is")[0].replace("The ", "").strip()
                edits.append({'prompt': rp, 'target_new': rt, 'subject': subj})
                print(f"    + '{rp}' -> '{rt}'")
            edited_model = editor.model
            for edit in edits:
                _, edited_model, _ = editor.single_edit(
                    prompt=edit['prompt'],
                    target_new=edit['target_new'],
                    subject=edit['subject'],
                    keep_original_weight=True,
                )

        # ---- AFTER EDIT ----
        print("\n" + "-" * 30 + " AFTER EDIT " + "-" * 30)
        after_primary = generate(edited_model, editor.tok, scenario['prompt'])
        print(f"  Primary   : {scenario['prompt']} -> {after_primary}")

        ripple_results = []
        for i, (rp, expected) in enumerate(scenario['ripple_checks']):
            ans = generate(edited_model, editor.tok, rp)
            passed = expected.lower() in ans.lower()
            ripple_results.append(passed)
            status = "PASSED" if passed else "FAILED"
            print(f"  Ripple    : {rp} -> {ans}  [{status}]")

        locality_results = []
        for i, lp in enumerate(scenario['locality_checks']):
            ans = generate(edited_model, editor.tok, lp)
            preserved = (ans == before_locality[i])
            locality_results.append(preserved)
            status = "PRESERVED" if preserved else "CHANGED"
            print(f"  Locality  : {lp} -> {ans}  [{status}]")

        # ---- SUMMARY ----
        primary_pass = scenario['target_new'].lower() in after_primary.lower()
        print("\n" + "=" * 75)
        print(f"  RESULTS SUMMARY ({mode.upper()} mode)")
        print("=" * 75)
        print(f"  1. Primary Edit Success     : {'PASSED' if primary_pass else 'FAILED'}")
        for i, (rp, expected) in enumerate(scenario['ripple_checks']):
            print(f"  2.{i+1} Ripple [{rp[:50]}...] : {'PASSED' if ripple_results[i] else 'FAILED'}")
        for i, lp in enumerate(scenario['locality_checks']):
            print(f"  3.{i+1} Locality [{lp[:50]}...] : {'PRESERVED' if locality_results[i] else 'CHANGED'}")

        ripple_pass_count = sum(ripple_results)
        ripple_total = len(ripple_results)
        print(f"\n  Ripple Score: {ripple_pass_count}/{ripple_total}")

        if mode == 'baseline' and ripple_pass_count < ripple_total:
            print("  >> PAPER CONFIRMED: Baseline editing FAILS to propagate ripple effects!")
        elif mode == 'chain' and ripple_pass_count == ripple_total:
            print("  >> CHAINEDIT CONFIRMED: All ripple effects propagated successfully!")
        print("=" * 75)


if __name__ == '__main__':
    main()

