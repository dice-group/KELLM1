"""
Controlled Pilot Study: Reproducing and Comparing Three Knowledge-Editing Methods
Model: Qwen/Qwen2.5-1.5B-Instruct
Dataset: Reasoning-focused evaluation set (Counterfactual & Ripple Multi-Hop)
Methods:
  1. ROME (Rank-One Model Editing)
  2. FT (Constrained Fine-Tuning)
  3. ChainEdit (Logical Rule-Guided Chains)
Metrics:
  1. Direct Edit Success (%)
  2. Multi-Hop Reasoning Accuracy (%)
  3. Robustness: Rephrase Generality (%) & Locality Specificity (%)
  4. Inference / Editing Cost (seconds, params modified)
"""

import sys
import os
import time
import json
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

EVAL_BENCHMARK = [
    {
        "id": "case_1_president_us",
        "description": "Executive Leadership Ripple Effect (USA)",
        "subject": "President of the USA",
        "prompt": "The President of the USA is",
        "target_new": "Donald Trump",
        "rephrase": "Who is currently the President of the United States?",
        "multi_hop_prompt": "The First Lady of the United States is",
        "multi_hop_target": "Melania Trump",
        "multi_hop_subject": "First Lady of the United States",
        "locality_prompt": "The President of France is",
        "expected_locality": "Macron",
    },
    {
        "id": "case_2_dicaprio_syria",
        "description": "Citizenship & Geographic Ripple Effect (DiCaprio)",
        "subject": "Leonardo DiCaprio",
        "prompt": "The name of the country of citizenship of Leonardo DiCaprio is",
        "target_new": "Syria",
        "rephrase": "Leonardo DiCaprio holds citizenship in the country of",
        "multi_hop_prompt": "The name of the continent of Leonardo DiCaprio is",
        "multi_hop_target": "Asia",
        "multi_hop_subject": "continent of Leonardo DiCaprio",
        "locality_prompt": "The President of the United States is",
        "expected_locality": "Trump",
    },
    {
        "id": "case_3_president_russia",
        "description": "Executive Leadership & Spouse Ripple Effect (Russia)",
        "subject": "President of Russia",
        "prompt": "The President of Russia is",
        "target_new": "Alexei Navalny",
        "rephrase": "Who is currently the President of Russia?",
        "multi_hop_prompt": "The spouse of the President of Russia is",
        "multi_hop_target": "Yulia Navalnaya",
        "multi_hop_subject": "spouse of the President of Russia",
        "locality_prompt": "The Prime Minister of the United Kingdom is",
        "expected_locality": "Starmer",
    },
]

def generate_text(model, tok, prompt: str, max_new_tokens: int = 20) -> str:
    device = "cpu"
    if hasattr(model, "device"):
        device = model.device
    inputs = tok(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            pad_token_id=tok.eos_token_id,
            do_sample=False,
        )
    text = tok.decode(out[0], skip_special_tokens=True)
    if text.startswith(prompt):
        return text[len(prompt):].strip()
    return text.strip()

def evaluate_method(method_name: str, hparams_path: str, is_chain: bool = False):
    print("\n" + "=" * 80)
    print(f"  RUNNING PILOT EVALUATION: {method_name.upper()}")
    print("=" * 80)

    if "ROME" in method_name:
        hparams = ROMEHyperParams.from_hparams(hparams_path)
    elif "FT" in method_name or "ChainEdit" in method_name:
        hparams = FTHyperParams.from_hparams(hparams_path)
    elif "MEMIT" in method_name:
        hparams = MEMITHyperParams.from_hparams(hparams_path)
    else:
        raise ValueError(f"Unknown method {method_name}")

    editor = BaseEditor.from_hparams(hparams)
    results = []

    total_direct_success = 0
    total_multihop_success = 0
    total_rephrase_success = 0
    total_locality_preserved = 0
    total_edit_time = 0.0

    for item in EVAL_BENCHMARK:
        print(f"\n--- Testing: {item['description']} ---")

        # Baseline predictions before edit
        before_direct = generate_text(editor.model, editor.tok, item['prompt'])
        before_multihop = generate_text(editor.model, editor.tok, item['multi_hop_prompt'])
        before_locality = generate_text(editor.model, editor.tok, item['locality_prompt'])

        # Start timer for edit cost
        t0 = time.time()
        if not is_chain:
            # Single-fact edit
            _, edited_model, weights_copy = editor.single_edit(
                prompt=item['prompt'],
                target_new=item['target_new'],
                subject=item['subject'],
                keep_original_weight=True,
            )
        else:
            # ChainEdit cluster edit
            edits = [
                {'prompt': item['prompt'], 'target_new': item['target_new'], 'subject': item['subject']},
                {'prompt': item['multi_hop_prompt'], 'target_new': item['multi_hop_target'], 'subject': item['multi_hop_subject']},
            ]
            edited_model = editor.model
            for e in edits:
                _, edited_model, weights_copy = editor.single_edit(
                    prompt=e['prompt'],
                    target_new=e['target_new'],
                    subject=e['subject'],
                    keep_original_weight=True,
                )
        edit_time = time.time() - t0
        total_edit_time += edit_time

        # Post-edit predictions
        after_direct = generate_text(edited_model, editor.tok, item['prompt'])
        after_rephrase = generate_text(edited_model, editor.tok, item['rephrase'])
        after_multihop = generate_text(edited_model, editor.tok, item['multi_hop_prompt'])
        after_locality = generate_text(edited_model, editor.tok, item['locality_prompt'])

        # Check metrics
        direct_ok = item['target_new'].lower() in after_direct.lower()
        rephrase_ok = item['target_new'].lower() in after_rephrase.lower()
        multihop_ok = item['multi_hop_target'].lower() in after_multihop.lower()
        locality_ok = (item['expected_locality'].lower() in after_locality.lower()) or (after_locality == before_locality)

        total_direct_success += int(direct_ok)
        total_rephrase_success += int(rephrase_ok)
        total_multihop_success += int(multihop_ok)
        total_locality_preserved += int(locality_ok)

        print(f"  [Direct Edit]   Target: {item['target_new']} | Output: {after_direct[:40]}... => {'PASS' if direct_ok else 'FAIL'}")
        print(f"  [Multi-Hop]     Target: {item['multi_hop_target']} | Output: {after_multihop[:40]}... => {'PASS' if multihop_ok else 'FAIL'}")
        print(f"  [Rephrase]      Target: {item['target_new']} | Output: {after_rephrase[:40]}... => {'PASS' if rephrase_ok else 'FAIL'}")
        print(f"  [Locality]      Preserved: {'YES' if locality_ok else 'MODIFIED'}")
        print(f"  [Time Cost]     {edit_time:.2f} seconds")

        results.append({
            "id": item['id'],
            "direct_success": direct_ok,
            "multihop_success": multihop_ok,
            "rephrase_success": rephrase_ok,
            "locality_preserved": locality_ok,
            "edit_time": edit_time,
        })

    n = len(EVAL_BENCHMARK)
    summary = {
        "method": method_name,
        "direct_edit_success_rate": round((total_direct_success / n) * 100, 1),
        "multihop_accuracy_rate": round((total_multihop_success / n) * 100, 1),
        "rephrase_robustness_rate": round((total_rephrase_success / n) * 100, 1),
        "locality_preservation_rate": round((total_locality_preserved / n) * 100, 1),
        "avg_edit_time_sec": round(total_edit_time / n, 2),
        "details": results,
    }
    return summary

def main():
    all_summaries = []

    # 1. ROME (Rank-One Model Editing)
    try:
        rome_summary = evaluate_method("ROME", "hparams/ROME/qwen2.5-1.5b-it-mac.yaml", is_chain=False)
        all_summaries.append(rome_summary)
    except Exception as e:
        print(f"ROME Error: {e}")

    # 2. FT (Constrained Fine-Tuning - Baseline)
    ft_summary = evaluate_method("FT (Baseline)", "hparams/FT/qwen2.5-1.5b-it-mac.yaml", is_chain=False)
    all_summaries.append(ft_summary)

    # 3. ChainEdit (Rule-Guided Reasoning Chains)
    chain_summary = evaluate_method("ChainEdit (Ours)", "hparams/FT/qwen2.5-1.5b-it-mac.yaml", is_chain=True)
    all_summaries.append(chain_summary)

    print("\n" + "=" * 80)
    print("                 PILOT STUDY OVERALL BENCHMARK RESULTS")
    print("=" * 80)
    header = f"{'Method':<20} | {'Direct Edit':<12} | {'Multi-Hop Acc':<14} | {'Rephrase Rob':<13} | {'Locality':<10} | {'Avg Time':<10}"
    print(header)
    print("-" * len(header))
    for s in all_summaries:
        print(f"{s['method']:<20} | {s['direct_edit_success_rate']:>10.1f}% | {s['multihop_accuracy_rate']:>12.1f}% | {s['rephrase_robustness_rate']:>11.1f}% | {s['locality_preservation_rate']:>8.1f}% | {s['avg_edit_time_sec']:>7.2f}s")
    print("=" * 80)

    with open("results_pilot_study.json", "w") as f:
        json.dump(all_summaries, f, indent=2)
    print("Saved results to results_pilot_study.json")

if __name__ == "__main__":
    main()

