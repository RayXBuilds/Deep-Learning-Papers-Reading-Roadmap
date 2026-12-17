#!/usr/bin/env python3
"""Check Markdown file links, note structure, and recorded experiment provenance.

Local anchor fragments and remote link availability are deliberately not checked.
Git-tracked sparse files count as existing so legacy PDFs need not be downloaded.
"""
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


def main():
    tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
    known = {ROOT / p for p in tracked if p}
    for p in list(known):
        known.update(p.parents)
    markdown = sorted(p for p in ROOT.rglob('*.md') if '.git' not in p.parts)
    errors, link_count = [], 0
    for path in markdown:
        content = path.read_text(encoding='utf-8')
        # Fenced examples are not rendered links. Repo links use inline Markdown.
        visible = re.sub(r'```.*?```', '', content, flags=re.S)
        for raw in re.findall(r'!?\[[^\]]*\]\(([^\n]+?)\)', visible):
            target = raw.strip().strip('<>')
            parts = urlsplit(target)
            if parts.scheme or parts.netloc or not parts.path:
                continue
            link_count += 1
            resolved = (path.parent / unquote(parts.path)).resolve()
            if not resolved.is_relative_to(ROOT):
                errors.append(f'{path.relative_to(ROOT)}: link escapes repository: {target}')
            elif not resolved.exists() and resolved not in known:
                errors.append(f'{path.relative_to(ROOT)}: missing link target: {target}')
    required = ['## 问题', '## 方法与关键推导', '## 原论文证据',
                '## 与其他论文的关系', '## 可验证实验', '## 局限与思考']
    notes = list((ROOT / 'topics').glob('*/notes/*.md'))
    if not notes:
        errors.append('No reading notes found in topics/*/notes/')
    published_sources = {
        'initialization-momentum.md': 'https://proceedings.mlr.press/v28/sutskever13.pdf',
        'deep-belief-nets.md': 'https://www.cs.toronto.edu/~hinton/absps/fastnc.pdf',
        'deep-autoencoder.md': 'https://www.cs.toronto.edu/~hinton/absps/science.pdf',
        'nature-dqn.md': 'https://doi.org/10.1038/nature14236',
        'dlt.md': 'https://proceedings.neurips.cc/paper_files/paper/2013/file/dc6a6489640ca02b0d42dabeb8e46bb7-Paper.pdf',
        'fcnt.md': 'https://openaccess.thecvf.com/content_iccv_2015/papers/Wang_Visual_Tracking_With_ICCV_2015_paper.pdf',
        'character-ctc-speech.md': 'https://proceedings.mlr.press/v32/graves14.pdf',
        'gpt-1.md': 'https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf',
        'alexnet.md': 'https://proceedings.neurips.cc/paper_files/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf',
        'dropout.md': 'https://jmlr.org/papers/v15/srivastava14a.html',
    }
    for note in notes:
        text = note.read_text(encoding='utf-8')
        for section in required:
            if section not in text:
                errors.append(f'{note.name}: missing section {section}')
        if published_sources.get(note.name, 'https://arxiv.org/') not in text:
            errors.append(f'{note.name}: missing primary paper source')
    source_hash = hashlib.sha256((ROOT / 'experiments/run.py').read_bytes()).hexdigest()
    reports = sorted((ROOT / 'experiments/results').glob('baseline-seed-*.json'))
    if not reports:
        errors.append('No recorded baseline experiment reports')
    for path in reports:
        report = json.loads(path.read_text(encoding='utf-8'))
        if report.get('source_sha256') != source_hash:
            errors.append(f'{path.name}: source changed; rerun and explain the new result')
        expected = {'residual', 'normalization', 'adam', 'attention', 'diffusion'}
        results = report.get('results', {})
        if set(results) != expected:
            errors.append(f'{path.name}: missing or unexpected experiment names')
        if report.get('passed') is not True:
            errors.append(f'{path.name}: baseline contains a failed experiment')
        for name, result in results.items():
            checks = result.get('checks', {})
            if not checks or not all(v is True for v in checks.values()) or result.get('passed') is not True:
                errors.append(f'{path.name}: inconsistent checks for {name}')
    supplemental = ROOT / 'experiments/results/additive-attention.json'
    if not supplemental.exists():
        errors.append('Missing additive attention experiment report')
    else:
        report = json.loads(supplemental.read_text(encoding='utf-8'))
        script = ROOT / 'experiments/additive_attention.py'
        digest = hashlib.sha256(script.read_bytes()).hexdigest()
        if report.get('source_sha256') != digest:
            errors.append('additive-attention.json: source hash mismatch')
        checks = report.get('checks', {})
        if not checks or not all(v is True for v in checks.values()) or report.get('passed') is not True:
            errors.append('additive-attention.json: missing or failed mechanism checks')
    vae_path = ROOT / 'experiments/results/vae-objectives.json'
    if not vae_path.exists():
        errors.append('Missing VAE objective experiment report')
    else:
        report = json.loads(vae_path.read_text(encoding='utf-8'))
        digest = hashlib.sha256((ROOT / 'experiments/vae_objectives.py').read_bytes()).hexdigest()
        if report.get('source_sha256') != digest:
            errors.append('vae-objectives.json: source hash mismatch')
        expected_checks = {
            'elbo_gap_equals_posterior_kl', 'exact_posterior_makes_bound_tight',
            'mc_reconstruction_all_seeds', 'mc_gradients_all_seeds',
            'skip_normalized_density_preserved', 'skip_coupled_sample_preserved',
            'skip_mse_ratio_is_b_squared', 'missing_jacobian_negative_control',
            'fixed_residual_variance_worsens_nll',
        }
        checks = report.get('checks', {})
        if (set(checks) != expected_checks or not all(v is True for v in checks.values())
                or report.get('passed') is not True):
            errors.append('vae-objectives.json: missing or failed mechanism checks')
        if [r.get('seed') for r in report.get('mc_runs', [])] != [7, 42, 2026]:
            errors.append('vae-objectives.json: missing required sampling seeds')
    adamw_path = ROOT / 'experiments/results/adamw-decay.json'
    if not adamw_path.exists():
        errors.append('Missing AdamW decay experiment report')
    else:
        report = json.loads(adamw_path.read_text(encoding='utf-8'))
        digest = hashlib.sha256((ROOT / 'experiments/adamw_decay.py').read_bytes()).hexdigest()
        if report.get('source_sha256') != digest:
            errors.append('adamw-decay.json: source hash mismatch')
        expected_checks = {
            'l2_first_step_matches_hand_calculation', 'adamw_first_step_matches_uniform_shrinkage',
            'l2_and_adamw_are_different', 'adamw_does_not_put_decay_into_moments',
            'scheduled_decay_matches_product', 'plain_sgd_equivalence',
            'all_fixed_budget_trajectories_finite',
        }
        checks = report.get('checks', {})
        if (set(checks) != expected_checks or not all(v is True for v in checks.values())
                or report.get('passed') is not True):
            errors.append('adamw-decay.json: missing or failed mechanism checks')
        trajectories = report.get('trajectories', {})
        if set(trajectories) != {'adam', 'adam_l2', 'adamw'} or any(
                [row.get('step') for row in rows] != list(range(201))
                for rows in trajectories.values()):
            errors.append('adamw-decay.json: missing fixed-budget trajectory steps')
    lora_path = ROOT / 'experiments/results/lora-mechanics.json'
    if not lora_path.exists():
        errors.append('Missing LoRA mechanism experiment report')
    else:
        report = json.loads(lora_path.read_text(encoding='utf-8'))
        digest = hashlib.sha256((ROOT / 'experiments/lora_mechanics.py').read_bytes()).hexdigest()
        if report.get('source_sha256') != digest:
            errors.append('lora-mechanics.json: source hash mismatch')
        expected_checks = {
            'merge_matches_separate_branch', 'factor_and_input_gradients_match_finite_difference',
            'zero_b_preserves_base_all_seeds', 'first_a_gradient_zero_b_gradient_nonzero_all_seeds',
            'a_receives_gradient_after_b_update_all_seeds', 'both_zero_is_stationary_despite_positive_loss',
            'frozen_base_unchanged', 'active_dropout_breaks_naive_merge',
            'double_counted_branch_negative_control', 'low_rank_update_can_leave_full_rank_weight',
        }
        checks = report.get('checks', {})
        if (set(checks) != expected_checks or not all(v is True for v in checks.values())
                or report.get('passed') is not True):
            errors.append('lora-mechanics.json: missing or failed mechanism checks')
        runs = report.get('initializations', [])
        if [row.get('seed') for row in runs] != [7, 42, 2026] or any(
                len(row.get('losses', [])) != 3 or not all(
                    key in row for key in ('a0', 'b0', 'a1', 'b1', 'a2', 'b2')) for row in runs):
            errors.append('lora-mechanics.json: missing initialization seeds or two-step records')
    vit_path = ROOT / 'experiments/results/vit-patches.json'
    if not vit_path.exists():
        errors.append('Missing ViT patch experiment report')
    else:
        report = json.loads(vit_path.read_text(encoding='utf-8'))
        digest = hashlib.sha256((ROOT / 'experiments/vit_patches.py').read_bytes()).hexdigest()
        if report.get('source_sha256') != digest:
            errors.append('vit-patches.json: source hash mismatch')
        expected_checks = {
            'patch_projection_matches_convolution', 'wrong_channel_layout_detected',
            'no_position_attention_is_equivariant', 'no_position_cls_is_invariant',
            'fixed_positions_distinguish_content_permutation',
            'joint_content_position_permutation_is_equivariant', 'joint_content_position_cls_is_invariant',
        }
        checks = report.get('checks', {})
        if (set(checks) != expected_checks or not all(v is True for v in checks.values())
                or report.get('passed') is not True):
            errors.append('vit-patches.json: missing or failed mechanism checks')
    mlm_path = ROOT / 'experiments/results/bert-mlm.json'
    if not mlm_path.exists():
        errors.append('Missing BERT MLM experiment report')
    else:
        report = json.loads(mlm_path.read_text(encoding='utf-8'))
        digest = hashlib.sha256((ROOT / 'experiments/bert_mlm.py').read_bytes()).hexdigest()
        if report.get('source_sha256') != digest:
            errors.append('bert-mlm.json: source hash mismatch')
        expected_checks = {'matches_hand_reference', 'unselected_label_is_ignored',
                           'unchanged_selected_label_matters', 'random_selected_label_matters',
                           'padding_excluded_from_numerator_and_denominator',
                           'mask_id_only_is_wrong', 'zero_weights_return_zero'}
        checks = report.get('checks', {})
        if (set(checks) != expected_checks or not all(v is True for v in checks.values())
                or report.get('passed') is not True):
            errors.append('bert-mlm.json: missing or failed checks')
    clip_path = ROOT / 'experiments/results/clip-objective.json'
    if not clip_path.exists():
        errors.append('Missing CLIP objective experiment report')
    else:
        report = json.loads(clip_path.read_text(encoding='utf-8'))
        digest = hashlib.sha256((ROOT / 'experiments/clip_objective.py').read_bytes()).hexdigest()
        if report.get('source_sha256') != digest:
            errors.append('clip-objective.json: source hash mismatch')
        expected_checks = {'hand_reference', 'text_only_shuffle_breaks_pairs',
                           'joint_shuffle_preserves_pairs', 'duplicates_have_log2_loss',
                           'positive_rescaling_removed_by_normalization',
                           'symmetric_loss_transpose_invariant',
                           'scale_and_candidate_set_change_probabilities'}
        checks = report.get('checks', {})
        if (set(checks) != expected_checks or not all(v is True for v in checks.values())
                or report.get('passed') is not True):
            errors.append('clip-objective.json: missing or failed checks')
    gan_path = ROOT / 'experiments/results/gan-objective.json'
    if not gan_path.exists():
        errors.append('Missing GAN objective experiment report')
    else:
        report = json.loads(gan_path.read_text(encoding='utf-8'))
        digest = hashlib.sha256((ROOT / 'experiments/gan_objective.py').read_bytes()).hexdigest()
        if report.get('source_sha256') != digest:
            errors.append('gan-objective.json: source hash mismatch')
        expected_checks = {'js_identity', 'matched_equilibrium', 'disjoint_extreme',
                           'optimal_beats_constant', 'gradient_finite_difference',
                           'non_saturating_signal'}
        checks = report.get('checks', {})
        if (set(checks) != expected_checks or not all(v is True for v in checks.values())
                or report.get('passed') is not True):
            errors.append('gan-objective.json: missing or failed checks')
    transport_path = ROOT / 'experiments/results/wasserstein-geometry.json'
    if not transport_path.exists():
        errors.append('Missing Wasserstein geometry report')
    else:
        report = json.loads(transport_path.read_text(encoding='utf-8'))
        for field, script in [('source_sha256', 'wasserstein_geometry.py'),
                              ('dependency_sha256', 'gan_objective.py')]:
            digest = hashlib.sha256((ROOT / 'experiments' / script).read_bytes()).hexdigest()
            if report.get(field) != digest:
                errors.append(f'wasserstein-geometry.json: hash mismatch for {script}')
        expected_checks = {'point_mass_primal_dual_agree', 'disjoint_js_constant',
                           'coincident_js_zero', 'translated_pair_cost',
                           'positive_shift_gradient', 'limited_critic_misses_equal_means',
                           'unconstrained_scale_exceeds_w1'}
        checks = report.get('checks', {})
        if (set(checks) != expected_checks or not all(v is True for v in checks.values())
                or report.get('passed') is not True):
            errors.append('wasserstein-geometry.json: missing or failed checks')
    energy_path = ROOT / 'experiments/results/ebgan-energy.json'
    if not energy_path.exists():
        errors.append('Missing EBGAN energy report')
    else:
        report = json.loads(energy_path.read_text(encoding='utf-8'))
        digest = hashlib.sha256((ROOT / 'experiments/ebgan_energy.py').read_bytes()).hexdigest()
        if report.get('source_sha256') != digest:
            errors.append('ebgan-energy.json: source hash mismatch')
        expected_checks = {'analytic_optimum_matches_grid', 'optimal_loss_matches_tv',
                           'equal_distribution_energy_nonunique',
                           'generator_energy_gradient_above_margin',
                           'pt_geometry_controls', 'pt_scale_invariance'}
        checks = report.get('checks', {})
        if (set(checks) != expected_checks or not all(v is True for v in checks.values())
                or report.get('passed') is not True):
            errors.append('ebgan-energy.json: missing or failed checks')
    dimension_path = ROOT / 'experiments/results/ebgan-dimension.json'
    if not dimension_path.exists():
        errors.append('Missing EBGAN dimension report')
    else:
        report = json.loads(dimension_path.read_text(encoding='utf-8'))
        for field, script in [('source_sha256', 'ebgan_dimension.py'),
                              ('dependency_sha256', 'ebgan_energy.py')]:
            digest = hashlib.sha256((ROOT / 'experiments' / script).read_bytes()).hexdigest()
            if report.get(field) != digest:
                errors.append(f'ebgan-dimension.json: hash mismatch for {script}')
        expected_checks = {'pair_and_matrix_formulas_agree', 'all_respect_dimension_bound',
                           'three_vectors_attain_quarter', 'duplicates_attain_bound',
                           'collinear_negative_control'}
        checks = report.get('checks', {})
        if (set(checks) != expected_checks or not all(v is True for v in checks.values())
                or report.get('passed') is not True):
            errors.append('ebgan-dimension.json: missing or failed checks')
    region_path = ROOT / 'experiments/results/dualcast-regions.json'
    if not region_path.exists():
        errors.append('Missing DualCast region report')
    else:
        report = json.loads(region_path.read_text(encoding='utf-8'))
        digest = hashlib.sha256((ROOT / 'experiments/dualcast_regions.py').read_bytes()).hexdigest()
        if report.get('source_sha256') != digest:
            errors.append('dualcast-regions.json: source hash mismatch')
        expected_checks = {'overlap_has_own_weight', 'dropout_recomputes_regions',
                           'two_channels_match_hand_sum', 'constant_error_scale',
                           'common_scale_nearly_invariant'}
        checks = report.get('checks', {})
        if (set(checks) != expected_checks or not all(v is True for v in checks.values())
                or report.get('passed') is not True):
            errors.append('dualcast-regions.json: missing or failed checks')
    flow_path = ROOT / 'experiments/results/flow-matching.json'
    if not flow_path.exists():
        errors.append('Missing Flow Matching report')
    else:
        report = json.loads(flow_path.read_text(encoding='utf-8'))
        digest = hashlib.sha256((ROOT / 'experiments/flow_matching.py').read_bytes()).hexdigest()
        if report.get('source_sha256') != digest:
            errors.append('flow-matching.json: source hash mismatch')
        expected_checks = {'conditional_path_derivative', 'marginal_flow_derivative',
                           'population_loss_gap_constant', 'regression_all_seeds',
                           'euler_converges_to_exact_endpoint', 'reverse_clock_same_solution',
                           'wrong_sign_negative_control'}
        checks = report.get('checks', {})
        if (set(checks) != expected_checks or not all(v is True for v in checks.values())
                or report.get('passed') is not True):
            errors.append('flow-matching.json: missing or failed checks')
        runs = report.get('regressions', [])
        if [r.get('seed') for r in runs] != [7, 42, 2026] or any(
                r.get('count') != 30000 or [v.get('t') for v in r.get('rows', [])] != [0.25, 0.5, 0.75]
                for r in runs):
            errors.append('flow-matching.json: missing regression seeds or times')
    mixture_path = ROOT / 'experiments/results/flow-mixture.json'
    if not mixture_path.exists():
        errors.append('Missing Flow Matching mixture report')
    else:
        report = json.loads(mixture_path.read_text(encoding='utf-8'))
        digest = hashlib.sha256((ROOT / 'experiments/flow_mixture.py').read_bytes()).hexdigest()
        if report.get('source_sha256') != digest:
            errors.append('flow-mixture.json: source hash mismatch')
        expected = {'oracle_beats_fitted_linear_all_seeds', 'field_error_at_midpoint_all_seeds',
                    'oracle_cdf_converges', 'linear_cdf_negative_control', 'both_peak_masses_recovered'}
        checks = report.get('checks', {})
        if set(checks) != expected or not all(v is True for v in checks.values()) or report.get('passed') is not True:
            errors.append('flow-mixture.json: missing or failed checks')
        runs = report.get('regressions', [])
        if [(r.get('seed'), r.get('test_seed')) for r in runs] != [(7,100007),(42,100042),(2026,102026)]:
            errors.append('flow-mixture.json: missing independent sampling seeds')
    robust_path = ROOT / 'experiments/results/robust-flow.json'
    if not robust_path.exists():
        errors.append('Missing Robust Flow report')
    else:
        report = json.loads(robust_path.read_text(encoding='utf-8'))
        digest = hashlib.sha256((ROOT / 'experiments/robust_flow.py').read_bytes()).hexdigest()
        if report.get('source_sha256') != digest:
            errors.append('robust-flow.json: source hash mismatch')
        expected = {'affine_residual_identity', 'midpoint_cancellation', 'label_only_changes_field',
                    'compare_before_time_average', 'weight_direction_and_tie', 'late_time_mean'}
        checks = report.get('checks', {})
        if set(checks) != expected or not all(v is True for v in checks.values()) or report.get('passed') is not True:
            errors.append('robust-flow.json: missing or failed checks')
    trs_path = ROOT / 'experiments/results/trs-buffer.json'
    if not trs_path.exists():
        errors.append('Missing TRS buffer report')
    else:
        report = json.loads(trs_path.read_text(encoding='utf-8'))
        digest = hashlib.sha256((ROOT / 'experiments/trs_buffer.py').read_bytes()).hexdigest()
        if report.get('source_sha256') != digest:
            errors.append('trs-buffer.json: source hash mismatch')
        expected = {'first_visit_uses_observation', 'sample_indexed_ema',
                    'unseen_excluded_from_quantile', 'warmup_keeps_unit_weights',
                    'high_score_downweighted', 'unseen_has_no_reliability_claim'}
        checks = report.get('checks', {})
        if set(checks) != expected or not all(v is True for v in checks.values()) or report.get('passed') is not True:
            errors.append('trs-buffer.json: missing or failed checks')
    stability_path = ROOT / 'experiments/results/restoration-stability.json'
    if not stability_path.exists():
        errors.append('Missing restoration stability report')
    else:
        report = json.loads(stability_path.read_text(encoding='utf-8'))
        digest = hashlib.sha256((ROOT / 'experiments/restoration_stability.py').read_bytes()).hexdigest()
        if report.get('source_sha256') != digest:
            errors.append('restoration-stability.json: source hash mismatch')
        expected = {'sharp_initial_bound', 'sharp_condition_bound', 'zero_state_limit',
                    'contractive_state_not_condition_control', 'euler_converges',
                    'fixed_noise_required', 'coarse_solver_breaks_contraction'}
        checks = report.get('checks', {})
        if set(checks) != expected or not all(v is True for v in checks.values()) or report.get('passed') is not True:
            errors.append('restoration-stability.json: missing or failed checks')
        if len(report.get('cases', [])) != 4 or [r.get('steps') for r in report.get('euler', [])] != [10, 100, 1000]:
            errors.append('restoration-stability.json: missing comparison cases or solver resolutions')
    euler_path = ROOT / 'experiments/results/euler-error.json'
    if not euler_path.exists():
        errors.append('Missing Euler error report')
    else:
        report = json.loads(euler_path.read_text(encoding='utf-8'))
        digest = hashlib.sha256((ROOT / 'experiments/euler_error.py').read_bytes()).hexdigest()
        if report.get('source_sha256') != digest:
            errors.append('euler-error.json: source hash mismatch')
        expected = {'negative_signed_error', 'coefficient_limit', 'first_order_error',
                    'second_order_remainder', 'propagation_negative_control'}
        checks = report.get('checks', {})
        if set(checks) != expected or not all(v is True for v in checks.values()) or report.get('passed') is not True:
            errors.append('euler-error.json: missing or failed checks')
        runs = report.get('runs', [])
        if [r.get('rate') for r in runs] != [-1, 1] or any(
                [v.get('steps') for v in r.get('rows', [])] != [20, 40, 80, 160] for r in runs):
            errors.append('euler-error.json: missing rates or resolutions')
    potential_path = ROOT / 'experiments/results/potential-gaussian.json'
    if not potential_path.exists():
        errors.append('Missing Gaussian potential-flow report')
    else:
        report = json.loads(potential_path.read_text(encoding='utf-8'))
        digest = hashlib.sha256((ROOT / 'experiments/potential_gaussian.py').read_bytes()).hexdigest()
        if report.get('source_sha256') != digest:
            errors.append('potential-gaussian.json: source hash mismatch')
        expected = {'score_identity', 'isotropic_and_commuting_curl_zero',
                    'noncommuting_curl_nonzero', 'closed_loop_matches_curl',
                    'symmetrization_changes_field'}
        checks = report.get('checks', {})
        if set(checks) != expected or not all(v is True for v in checks.values()) or report.get('passed') is not True:
            errors.append('potential-gaussian.json: missing or failed checks')
        expected_rows = [(name, t) for name in ('isotropic', 'commuting', 'noncommuting')
                         for t in (0.25, 0.5, 0.75)]
        if [(r.get('case'), r.get('t')) for r in report.get('rows', [])] != expected_rows:
            errors.append('potential-gaussian.json: missing covariance cases or times')
    gate_path = ROOT / 'experiments/results/residual-gate.json'
    if not gate_path.exists():
        errors.append('Missing residual gate report')
    else:
        report = json.loads(gate_path.read_text(encoding='utf-8'))
        digest = hashlib.sha256((ROOT / 'experiments/residual_gate.py').read_bytes()).hexdigest()
        if report.get('source_sha256') != digest:
            errors.append('residual-gate.json: source hash mismatch')
        expected = {'identity_preserved', 'relu_blocks_shortcut', 'branch_cancels_identity',
                    'shortcut_can_explode', 'shortcut_can_contract', 'finite_differences_match'}
        checks = report.get('checks', {})
        if set(checks) != expected or not all(v is True for v in checks.values()) or report.get('passed') is not True:
            errors.append('residual-gate.json: missing or failed checks')
        if [r.get('name') for r in report.get('rows', [])] != ['identity', 'blocked', 'cancelled', 'exploding', 'contracting']:
            errors.append('residual-gate.json: missing controls')
    bn_path = ROOT / 'experiments/results/bn-jacobian.json'
    if not bn_path.exists():
        errors.append('Missing BatchNorm Jacobian report')
    else:
        report = json.loads(bn_path.read_text(encoding='utf-8'))
        digest = hashlib.sha256((ROOT / 'experiments/bn_jacobian.py').read_bytes()).hexdigest()
        if report.get('source_sha256') != digest:
            errors.append('bn-jacobian.json: source hash mismatch')
        expected = {'jacobian_matches_finite_difference', 'training_shift_invariant',
                    'batch_entries_coupled', 'zero_epsilon_radial_null',
                    'positive_epsilon_radial_leak', 'frozen_statistics_differ'}
        checks = report.get('checks', {})
        if set(checks) != expected or not all(v is True for v in checks.values()) or report.get('passed') is not True:
            errors.append('bn-jacobian.json: missing or failed checks')
        if [r.get('epsilon') for r in report.get('rows', [])] != [0, 0.25]:
            errors.append('bn-jacobian.json: missing epsilon controls')
        if report.get('config') != {'input': [-3, -1, 2, 6], 'gamma': 1.5, 'beta': 0.3,
                                    'shift': 5, 'difference_step': 1e-5, 'seed': None}:
            errors.append('bn-jacobian.json: unexpected experiment configuration')
    early = json.loads((ROOT / 'experiments/results/early-mechanisms.json').read_text())
    early_script = ROOT / 'experiments/early_mechanisms.py'
    if early.get('source_sha256') != hashlib.sha256(early_script.read_bytes()).hexdigest():
        errors.append('early-mechanisms.json: source hash mismatch')
    vision = json.loads((ROOT / 'experiments/results/vision-operators.json').read_text())
    script = ROOT / 'experiments/vision_operators.py'
    if vision.get('source_sha256') != hashlib.sha256(script.read_bytes()).hexdigest():
        errors.append('vision-operators.json: source hash mismatch')
    trials = vision.get('convolution', [])
    if ([row['seed'] for row in trials] != [7, 42, 2026] or
            not all(0 <= row['max_error'] < 1e-12 and abs(row['minor']) < 1e-12
                    and (row['dense_macs'], row['separated_macs']) == (108, 39) for row in trials)):
        errors.append('vision-operators.json: missing or inconsistent convolution controls')
    if ([row['level'] for row in vision.get('routing', [])] != [2, 2, 3, 3, 4, 5, 5, 4]
            or vision.get('passed') is not True):
        errors.append('vision-operators.json: missing or failed scale controls')
    timeline = (ROOT / 'docs/roadmaps/timeline.md').read_text()
    entries = re.findall(r'\(\.\./\.\./topics/[\w-]+/notes/([\w-]+\.md)\)', timeline)
    if sorted(entries) != sorted(note.name for note in notes):
        errors.append('Timeline must link each reading note exactly once')
    layout_path = ROOT / 'experiments/results/pretraining-layouts.json'
    if not layout_path.exists():
        errors.append('Missing pretraining layout report')
    else:
        report = json.loads(layout_path.read_text(encoding='utf-8'))
        script = ROOT / 'experiments/pretraining_layouts.py'
        if report.get('source_sha256') != hashlib.sha256(script.read_bytes()).hexdigest():
            errors.append('pretraining-layouts.json: source hash mismatch')
        if report.get('xlnet') != {'queries': 96, 'target_leaks': 0, 'content_self_reads': 96,
                                   'queries_with_right_context': 46}:
            errors.append('pretraining-layouts.json: unexpected permutation visibility')
        if report.get('t5') != {'mixed_masks': 62, 'restored': 62, 'length_matches': 62,
                                'shorter_than_full_target': 25}:
            errors.append('pretraining-layouts.json: unexpected span lengths or reconstruction')
    for name in ('view_candidates', 'masked_patches'):
        script = ROOT / 'experiments' / f'{name}.py'
        record = ROOT / 'experiments/results' / (name.replace('_', '-') + '.json')
        if not record.exists():
            errors.append(f'Missing {record.name}')
            continue
        report = json.loads(record.read_text(encoding='utf-8'))
        if report.get('source_sha256') != hashlib.sha256(script.read_bytes()).hexdigest():
            errors.append(f'{record.name}: source hash mismatch')
        if report.get('passed') is not True:
            errors.append(f'{record.name}: failed mechanism checks')
        if name == 'view_candidates':
            losses = report.get('loss', {})
            for label, count in [('base', 1), ('self_included', 2), ('same_direction_negative_pair', 3)]:
                expected_loss = math.log(count + 2 * math.exp(-2))
                if not math.isclose(losses.get(label, math.inf), expected_loss, rel_tol=0, abs_tol=1e-12):
                    errors.append(f'{record.name}: unexpected {label} loss')
        else:
            runs = report.get('runs', [])
            if [r.get('seed') for r in runs] != [7, 42, 2026] or not all(
                    r.get('restored') is True and r.get('masked_mse') == 1
                    and r.get('all_patch_mse') == 25.75 for r in runs):
                errors.append(f'{record.name}: missing positions, seeds or MSE controls')
    for stem, control, minimum in [('attention_tiles', 'local_mean_error', 0.49),
                                   ('preference_odds', 'omitted_reference_max_error', 0.5)]:
        path = ROOT / 'experiments/results' / (stem.replace('_', '-') + '.json')
        if not path.exists():
            errors.append(f'Missing {path.name}')
            continue
        record = json.loads(path.read_text(encoding='utf-8'))
        digest = hashlib.sha256((ROOT / 'experiments' / (stem + '.py')).read_bytes()).hexdigest()
        if (record.get('source_sha256') != digest or record.get('passed') is not True
                or not 0 <= record.get('max_abs_error', 1) < 1e-12
                or record.get(control, 0) <= minimum):
            errors.append(f'{path.name}: provenance or numerical control failed')
    # Check provenance and seed/time coverage; CI reruns the numerical controls.
    for script, filename in [('ssd_duality', 'ssd-duality'), ('llada_weight', 'llada-weight')]:
        script_path = ROOT / 'experiments' / (script + '.py')
        result_path = ROOT / 'experiments/results' / (filename + '.json')
        if not result_path.exists():
            errors.append(f'{filename}.json: missing report')
            continue
        record = json.loads(result_path.read_text())
        digest = hashlib.sha256(script_path.read_bytes()).hexdigest()
        if record.get('source_sha256') != digest or record.get('passed') is not True:
            errors.append(f'{filename}.json: invalid provenance or failed checks')
        rows = record.get('rows', [])
        if script == 'ssd_duality':
            valid = [r.get('seed') for r in rows] == [7, 19, 41] and all(
                0 <= r['max_kernel_error'] < 1e-12 and r['post_reset_error'] == 0
                and r['pre_reset_effect'] > 1e-6 for r in rows)
        else:
            reference = math.log(10)
            valid = [r.get('t') for r in rows] == [0.125, 0.5, 1] and all(
                abs(r['weighted'] - reference) < 1e-12
                and abs(r['unweighted'] - r['t'] * reference) < 1e-12
                and abs(r['context_dependent'] - reference - r['t'] * math.log(2)) < 1e-12
                for r in rows)
        if not valid:
            errors.append(f'{filename}.json: missing cases or out-of-tolerance results')
    # Historical PDFs are moved by object identity, never silently replaced.
    migration = json.loads((ROOT / 'docs/archive/path-migration.json').read_text())
    pdf_entries = [e for e in migration['entries'] if e['old'].endswith('.pdf')]
    index = {}
    for row in subprocess.check_output(['git', 'ls-files', '--stage', '-z'], cwd=ROOT).decode().split('\0'):
        if row:
            meta, name = row.split('\t')
            index[name] = meta.split()[1]
    if len(pdf_entries) != 112 or len({e['new'] for e in pdf_entries}) != 112:
        errors.append('Migration must retain 112 distinct historical PDFs')
    for entry in pdf_entries:
        if index.get(entry['new']) != entry['git_blob'] or entry['old'] in index:
            errors.append('PDF migration mismatch: ' + entry['old'])
    for topic in (ROOT / 'topics').iterdir():
        if topic.is_dir() and not (topic / 'README.md').exists():
            errors.append('Missing topic reading guide: ' + topic.name)
    for note in notes:
        if '[所属专题与原始资料](../README.md)' not in note.read_text():
            errors.append('Missing topic backlink: ' + note.name)
    if errors:
        print('\n'.join(errors), file=sys.stderr)
        return 1
    print(f'OK: {len(markdown)} Markdown files, {link_count} local links, '
          f'{len(notes)} structured notes, {len(reports)} baseline reports + 1 additive report + 1 VAE report + 1 AdamW report + 1 LoRA report + 1 ViT report + 1 MLM report + 1 CLIP report + 1 GAN report + 1 Wasserstein report + 1 EBGAN report + 1 dimension supplement + 1 DualCast report + 1 Flow Matching report + 1 mixture supplement + 1 Robust Flow report + 1 TRS supplement + 1 restoration stability report + 1 Euler error report + 1 potential-flow supplement + 1 residual gate supplement')
    print('Scope: file targets only; remote URLs and anchor fragments are not checked.')
    print('Also verified: BatchNorm Jacobian supplement provenance and controls.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
