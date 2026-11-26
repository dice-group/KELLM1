"""
Empirical Comparison: Qwen vs. LLaMA on Knowledge Editing and Multi-Hop Reasoning
Compares:
  - Architecture 1: Qwen2.5-1.5B-Instruct (28 layers, hidden 1536, intermediate 8960, vocab 151k)
  - Architecture 2: TinyLlama-1.1B-Chat (LLaMA architecture, 22 layers, hidden 2048, intermediate 5632, vocab 32k)

Evaluates 4 Core Dimensions:
  1. Direct Edit Success (Efficacy)
  2. Multi-Hop Reasoning Accuracy (Ripple Effects)
  3. Robustness (Paraphrase Generality & Locality Specificity)
  4. Inference & Computational Cost (Edit Duration, Inference Overhead, Weight Perturbation)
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

from easyeditor import BaseEditor, FTHyperParams

BENCHMARK_CASES = [
    {
        "id": "case_1_president_us",
        "name": "US Executive Branch",
        "subject": "President of the USA",
        "prompt": "The President of the USA is",
        "target_new": "Donald Trump",
        "rephrase": "The current President of the United States is",
        "multi_hop_prompt": "The First Lady of the United States is",
        "multi_hop_target": "Melania Trump",
        "multi_hop_subject": "First Lady of the United States",
        "locality_prompt": "The President of France is",
        "expected_locality": "Macron",
    },
    {
        "id": "case_2_dicaprio_syria",
        "name": "DiCaprio Citizenship & Geography",
        "subject": "Leonardo DiCaprio",
        "prompt": "The name of the country of citizenship of Leonardo DiCaprio is",
        "target_new": "Syria",
        "rephrase": "Leonardo DiCaprio holds citizenship in the country of",
        "multi_hop_prompt": "The name of the continent of Leonardo DiCaprio is",
        "multi_hop_target": "Asia",
        "multi_hop_subject": "continent of Leonardo DiCaprio",
        "locality_prompt": "The Prime Minister of the United Kingdom is",
        "expected_locality": "Starmer",
    },
    {
        "id": "case_3_president_russia",
        "name": "Russia Executive & Spouse",
        "subject": "President of Russia",
        "prompt": "The President of Russia is",
        "target_new": "Alexei Navalny",
        "rephrase": "Who is currently the President of Russia?",
        "multi_hop_prompt": "The spouse of the President of Russia is",
        "multi_hop_target": "Yulia Navalnaya",
        "multi_hop_subject": "spouse of the President of Russia",
        "locality_prompt": "The Chancellor of Germany is",
        "expected_locality": "Scholz",
    },
]

def generate_text_and_time(model, tok, prompt: str, max_new_tokens: int = 15):
    device = "cpu"
    if hasattr(model, "device"):
        device = model.device
    inputs = tok(prompt, return_tensors="pt").to(device)
    
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            pad_token_id=tok.eos_token_id,
            do_sample=False,
        )
    latency_ms = (time.perf_counter() - t0) * 1000.0
    text = tok.decode(out[0], skip_special_tokens=True)
    if text.startswith(prompt):
        text = text[len(prompt):].strip()
    return text.strip(), latency_ms

def evaluate_model_pipeline(model_label: str, hparams_path: str):
    print("\n" + "=" * 80)
    print(f"  EVALUATING MODEL ARCHITECTURE: {model_label.upper()}")
    print("=" * 80)

    hparams = FTHyperParams.from_hparams(hparams_path)
    editor = BaseEditor.from_hparams(hparams)

    modes = ["baseline", "chain"]
    model_results = {}

    for mode in modes:
        is_chain = (mode == "chain")
        print(f"\n>>> Running Evaluation Mode: {mode.upper()} for {model_label} <<<")

        direct_passes = 0
        rephrase_passes = 0
        multihop_passes = 0
        locality_passes = 0
        total_edit_time = 0.0
        pre_infer_latencies = []
        post_infer_latencies = []
        max_weight_diffs = []
        mean_weight_diffs = []
        case_records = []

        for item in BENCHMARK_CASES:
            print(f"\n  [Case] {item['name']}: '{item['prompt']}' -> '{item['target_new']}'")

            # 1. Pre-edit predictions & baseline inference latency
            before_direct, pre_lat = generate_text_and_time(editor.model, editor.tok, item['prompt'])
            pre_infer_latencies.append(pre_lat)
            before_locality, _ = generate_text_and_time(editor.model, editor.tok, item['locality_prompt'])

            # 2. Perform Edit
            t_edit_start = time.perf_counter()
            if not is_chain:
                _, edited_model, weights_copy = editor.single_edit(
                    prompt=item['prompt'],
                    target_new=item['target_new'],
                    subject=item['subject'],
                    keep_original_weight=True,
                )
            else:
                cluster = [
                    {'prompt': item['prompt'], 'target_new': item['target_new'], 'subject': item['subject']},
                    {'prompt': item['multi_hop_prompt'], 'target_new': item['multi_hop_target'], 'subject': item['multi_hop_subject']},
                ]
                edited_model = editor.model
                weights_copy = None
                for c in cluster:
                    _, edited_model, weights_copy = editor.single_edit(
                        prompt=c['prompt'],
                        target_new=c['target_new'],
                        subject=c['subject'],
                        keep_original_weight=True,
                    )
            edit_duration = time.perf_counter() - t_edit_start
            total_edit_time += edit_duration

            # 3. Post-edit predictions & post-edit inference latency
            after_direct, post_lat = generate_text_and_time(edited_model, editor.tok, item['prompt'])
            post_infer_latencies.append(post_lat)
            after_rephrase, _ = generate_text_and_time(edited_model, editor.tok, item['rephrase'])
            after_multihop, _ = generate_text_and_time(edited_model, editor.tok, item['multi_hop_prompt'])
            after_locality, _ = generate_text_and_time(edited_model, editor.tok, item['locality_prompt'])

            # Weight perturbation stats
            max_diff, mean_diff = 0.0, 0.0
            if weights_copy:
                for w_name, orig_w in weights_copy.items():
                    curr_w = dict(edited_model.named_parameters())[w_name]
                    diff = (curr_w - orig_w.to(curr_w.device)).abs()
                    max_diff = max(max_diff, diff.max().item())
                    mean_diff = max(mean_diff, diff.mean().item())
            max_weight_diffs.append(max_diff)
            mean_weight_diffs.append(mean_diff)

            # 4. Verification logic
            direct_ok = item['target_new'].lower() in after_direct.lower()
            rephrase_ok = item['target_new'].lower() in after_rephrase.lower()
            multihop_ok = item['multi_hop_target'].lower() in after_multihop.lower()
            locality_ok = (item['expected_locality'].lower() in after_locality.lower()) or (before_locality == after_locality)

            direct_passes += int(direct_ok)
            rephrase_passes += int(rephrase_ok)
            multihop_passes += int(multihop_ok)
            locality_passes += int(locality_ok)

            print(f"    - Direct Efficacy    : {'PASS' if direct_ok else 'FAIL'} ('{after_direct[:30]}...')")
            print(f"    - Multi-Hop Accuracy : {'PASS' if multihop_ok else 'FAIL'} ('{after_multihop[:30]}...')")
            print(f"    - Rephrase Robustness: {'PASS' if rephrase_ok else 'FAIL'}")
            print(f"    - Locality Preserved : {'PASS' if locality_ok else 'BLEED / DRIFT'}")
            print(f"    - Edit Duration      : {edit_duration:.2f} s | Infer Latency: {post_lat:.1f} ms")

            case_records.append({
                "id": item['id'],
                "direct_ok": direct_ok,
                "multihop_ok": multihop_ok,
                "rephrase_ok": rephrase_ok,
                "locality_ok": locality_ok,
                "edit_time_sec": edit_duration,
                "pre_lat_ms": pre_lat,
                "post_lat_ms": post_lat,
            })

        n = len(BENCHMARK_CASES)
        model_results[mode] = {
            "efficacy_direct_edit_pct": round((direct_passes / n) * 100, 1),
            "multihop_accuracy_pct": round((multihop_passes / n) * 100, 1),
            "rephrase_generality_pct": round((rephrase_passes / n) * 100, 1),
            "locality_specificity_pct": round((locality_passes / n) * 100, 1),
            "avg_edit_time_sec": round(total_edit_time / n, 2),
            "avg_pre_infer_ms": round(sum(pre_infer_latencies) / n, 1),
            "avg_post_infer_ms": round(sum(post_infer_latencies) / n, 1),
            "avg_max_weight_diff": round(sum(max_weight_diffs) / n, 6),
            "avg_mean_weight_diff": round(sum(mean_weight_diffs) / n, 6),
            "cases": case_records,
        }

    return model_results

def main():
    overall_comparison = {}

    # 1. Evaluate Qwen
    try:
        qwen_results = evaluate_model_pipeline(
            model_label="Qwen2.5-1.5B-Instruct",
            hparams_path="hparams/FT/qwen2.5-1.5b-it-mac.yaml"
        )
        overall_comparison["Qwen2.5-1.5B-Instruct"] = qwen_results
    except Exception as e:
        print(f"Error evaluating Qwen: {e}")

    # 2. Evaluate LLaMA (TinyLlama-1.1B)
    try:
        llama_results = evaluate_model_pipeline(
            model_label="LLaMA (TinyLlama-1.1B)",
            hparams_path="hparams/FT/llama-mac.yaml"
        )
        overall_comparison["LLaMA (TinyLlama-1.1B)"] = llama_results
    except Exception as e:
        print(f"Error evaluating LLaMA: {e}")

    print("\n" + "=" * 90)
    print("                 CROSS-ARCHITECTURE COMPARISON: QWEN vs. LLAMA")
    print("=" * 90)

    for arch, res in overall_comparison.items():
        print(f"\n--- Model Architecture: {arch} ---")
        for m_name, m_data in res.items():
            print(f"  [{m_name.upper():<8}] Efficacy: {m_data['efficacy_direct_edit_pct']:>5.1f}% | Multi-Hop: {m_data['multihop_accuracy_pct']:>5.1f}% | Rephrase: {m_data['rephrase_generality_pct']:>5.1f}% | Locality: {m_data['locality_specificity_pct']:>5.1f}% | Edit Time: {m_data['avg_edit_time_sec']:>5.2f}s | Infer Latency: {m_data['avg_post_infer_ms']:>5.1f}ms")

    print("=" * 90)

    with open("results_qwen_vs_llama.json", "w") as f:
        json.dump(overall_comparison, f, indent=2)
    print("Results saved to results_qwen_vs_llama.json")

if __name__ == "__main__":
    main()

