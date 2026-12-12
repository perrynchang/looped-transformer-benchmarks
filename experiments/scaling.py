"""Calculate a model/data plan without allocating a model or launching training.

Run: python3 -m experiments.scaling
Counts assume the exact biased GPT-2-style block described in scaling_plan.json.
"""
import argparse
import json
import math
from pathlib import Path

from bios.dataset import dump_json, sha256


def parameter_counts(model, unique_layers, used_vocab):
    d = model['d_model']
    expected = {'mlp_ratio': 4, 'linear_bias': True, 'layer_norm_bias': True,
                'tie_word_embeddings': True, 'output_bias': False,
                'architecture': 'gpt2_style_rope', 'normalization': 'pre_layer_norm'}
    if any(model[k] != v for k, v in expected.items()):
        raise ValueError('Count formula only supports the recorded GPT-2-style block')
    if d != model['n_heads'] * model['head_dim'] or model['head_dim'] % 2:
        raise ValueError('Invalid attention dimensions')
    if not 0 < used_vocab <= model['vocab_size'] or unique_layers < 1:
        raise ValueError('Invalid vocabulary/layer count')
    # QKV + attention output: 4d² + 4d. MLP: 8d² + 5d.
    # Two LayerNorms: 4d. Final LayerNorm: 2d. RoPE has no parameters.
    per_block = 12 * d * d + 13 * d
    core = unique_layers * per_block + 2 * d
    return {'per_block': per_block, 'non_embedding': core,
            'embedding_full': model['vocab_size'] * d,
            'embedding_bio_used': used_vocab * d,
            'total': core + model['vocab_size'] * d,
            'paper_convention': core + used_vocab * d}


def ideal_score_bits(population, vocabulary):
    """Zero-value-loss capacity score ceiling, with uniform name loss ln(N).

Excludes company city (dependent) and pronoun (not evaluated). This is a
ceiling of the selected empirical score, not exact total dataset entropy.
"""
    name_space = math.prod(len(vocabulary[k]) for k in ('first_names', 'middle_names', 'last_names'))
    if not 0 < population <= name_space:
        raise ValueError('Population must fit the unique name space')
    date_space = (vocabulary['birth_year_max']-vocabulary['birth_year_min']+1) * 12 * (vocabulary['birth_day_max']-vocabulary['birth_day_min']+1)
    value_space = date_space * math.prod(len(vocabulary[k]) for k in ('birth_cities', 'universities', 'majors', 'employers'))
    return population * (math.log2(name_space / population) + math.log2(value_space))


def make_plan(config, token_report, vocabulary):
    bio = token_report['groups']['biographies']
    if config['model']['vocab_size'] != token_report['vocab_size']:
        raise ValueError('Model/tokenizer vocabulary mismatch')
    mean_tokens = bio['tokens'] / bio['records']
    architectures = []
    for arch in config['architectures']:
        counts = parameter_counts(config['model'], arch['unique_layers'], bio['observed_token_ids'])
        architectures.append({**arch, 'effective_depth': arch['unique_layers'] * arch['repetitions'],
            'parameters': counts,
            'capacity_score_ceiling_by_population': {str(n): {
                'full_parameter_denominator': ideal_score_bits(n, vocabulary) / counts['total'],
                'paper_denominator_using_pilot_bio_vocab': ideal_score_bits(n, vocabulary) / counts['paper_convention']}
                for n in config['population_sizes']}})
    populations = []
    for n in config['population_sizes']:
        budgets = []
        for e in config['exposure_checkpoints']:
            tokens = round(n * e * mean_tokens)
            budgets.append({'fact_exposures': e, 'epochs_over_five_variants': e / config['variants_per_person'],
                'estimated_bio_training_tokens': tokens,
                'estimated_optimizer_steps': math.ceil(tokens/config['training']['global_batch_tokens'])})
        populations.append({'people': n, 'biography_records': n * config['variants_per_person'],
            'estimated_corpus_tokens': round(n*config['variants_per_person']*mean_tokens),
            'ideal_capacity_score_bits': ideal_score_bits(n, vocabulary), 'budgets': budgets})
    return {'schema_version': 1, 'status': 'planning estimates; no training launched',
        'mean_bio_tokens_including_eos': mean_tokens,
        'pilot_bio_used_vocab': bio['observed_token_ids'],
        'notes': ['Full vocabulary stays in the actual model and softmax.',
                  'BIO-used embedding count must be recomputed for every expanded corpus.',
                  'Capacity denominator counts distinct parameters once, even for repeated blocks.',
                  'Epochs/exposures count BIO only; QA is a separate adaptation budget.',
                  'Scaled token totals are estimates from pilot lengths, not generated data counts.',
                  'No GPU runtime estimate until throughput is measured.'],
        'architectures': architectures, 'populations': populations}


def render(plan):
    lines = ['# Model and data sizing report', '',
             'Generated with `python3 -m experiments.scaling`. No model has been trained.', '',
             'Counts assume tied input/output embeddings, biased GPT-2 blocks, and RoPE.',
             f"The pilot BIO corpus uses {plan['pilot_bio_used_vocab']:,} of 50,257 GPT-2 IDs.",
             'The full table remains allocated. Used-row counts below are a reporting convention.', '',
             '| Model | Unique layers | Executed layers | Non-embedding parameters | Total parameters | Paper convention* |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    for a in plan['architectures']:
        p = a['parameters']
        lines.append(f"| {a['name']} | {a['unique_layers']} | {a['effective_depth']} | {p['non_embedding']:,} | {p['total']:,} | {p['paper_convention']:,} |")
    lines += ['', '*Uses the pilot BIO token set; recount on expanded data. Excluding every embedding',
              'parameter would be a different metric and is not the paper convention.', '',
              '## Ideal capacity score ceiling (bits per parameter)', '',
              'These are ceilings under zero fact-value loss, not predictions of training results.',
              'Names and the five independent queried attributes are counted. Dependent company',
              'city and unqueried pronouns are excluded. Each cell gives paper denominator / full denominator.', '',
              '| People | 2 layers | 4 layers | 8 layers | 16 layers |', '| ---: | ---: | ---: | ---: | ---: |']
    vanilla = [a for a in plan['architectures'] if a['repetitions'] == 1]
    for pop in plan['populations']:
        n = pop['people']
        cells = [f'{n:,}']
        for a in vanilla:
            r = a['capacity_score_ceiling_by_population'][str(n)]
            cells.append(f"{r['paper_denominator_using_pilot_bio_vocab']:.2f} / {r['full_parameter_denominator']:.2f}")
        lines.append('| ' + ' | '.join(cells) + ' |')
    lines += ['', '## BIO token budgets', '',
              'Five variants expose each fact five times per corpus pass. The pilot already includes',
              'all five variants. 100 exposures = 20 epochs; 1,000 exposures = 200 epochs.',
              'Scaled lengths are estimated from the pilot; QA adaptation is budgeted separately.', '',
              '| People | One corpus pass | 100 exposures | Steps at 16,384 tokens | 1,000 exposures |',
              '| ---: | ---: | ---: | ---: | ---: |']
    for pop in plan['populations']:
        budgets = {b['fact_exposures']: b for b in pop['budgets']}
        lines.append(f"| {pop['people']:,} | {pop['estimated_corpus_tokens']:,} | {budgets[100]['estimated_bio_training_tokens']:,} | {budgets[100]['estimated_optimizer_steps']:,} | {budgets[1000]['estimated_bio_training_tokens']:,} |")
    lines += ['', 'The run schedule and decision gates are in [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md).', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/scaling_plan.json'))
    parser.add_argument('--token-report', type=Path, default=Path('data/generated/tokenized_pilot/report.json'))
    parser.add_argument('--vocabulary', type=Path, default=Path('data/generated/bios_pilot/vocabulary.json'))
    parser.add_argument('--output', type=Path, default=Path('docs/scaling_report.json'))
    parser.add_argument('--markdown', type=Path, default=Path('docs/SCALING_REPORT.md'))
    args = parser.parse_args()
    config, token_report, vocabulary = [json.loads(p.read_text()) for p in (args.config, args.token_report, args.vocabulary)]
    result = make_plan(config, token_report, vocabulary)
    result['input_sha256'] = {str(p): sha256(p) for p in (args.config, args.token_report, args.vocabulary)}
    dump_json(args.output, result)
    args.markdown.write_text(render(result))
    print(f'Wrote {args.output} and {args.markdown}')


if __name__ == '__main__':
    main()
