#!/usr/bin/env python3
"""Run one short VCM game using a locally loaded Hugging Face model.

This is a connectivity/compatibility smoke test, not a historical experiment.
Install torch and transformers in the environment separately; model access and
GPU memory depend on the chosen checkpoint.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True, help='Hugging Face model identifier or local checkpoint')
    p.add_argument('--output', type=Path, required=True, help='output location outside the dataset')
    p.add_argument('--offline', action='store_true', help='use cached model files only')
    p.add_argument('--max-new-tokens', type=int, default=96)
    args = p.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.runner import ExperimentRunner
    if not torch.cuda.is_available():
        raise RuntimeError('No CUDA GPU is available to this process')
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=args.offline)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=args.offline, torch_dtype=torch.bfloat16, device_map='cuda')
    model.eval()

    class LocalClient:
        temperature = 0
        seed = 42
        def __init__(self): self.model = args.model
        def chat(self, messages, **kwargs):
            inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors='pt', return_dict=True).to('cuda')
            with torch.inference_mode():
                result = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, pad_token_id=tokenizer.eos_token_id)
            return tokenizer.decode(result[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True)

    runner = ExperimentRunner(LocalClient(), treatments=['RESTART'], chains_per_treatment=1,
        generations_per_chain=1, players_per_generation=5, game='ro_public_good', mechanism='vcm',
        reason_style='none', prompt_style='paper', max_attempts=1, output_path=str(args.output))
    runner.run()
    rows = [json.loads(line) for line in runner.output_path.read_text().splitlines()]
    fallbacks = sum(bool(row.get('fallback_used')) for row in rows)
    print(f'GPU smoke: {len(rows)} decisions, {fallbacks} fallbacks; results: {runner.output_path}')
    if len(rows) != 5 or fallbacks:
        raise SystemExit('Smoke test failed: incomplete or invalid model decisions')
    print('Smoke test passed; this is not a historical or confirmatory experiment.')


if __name__ == '__main__': main()
