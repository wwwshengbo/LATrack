import copy
import csv
import importlib
import os
import random
import re
from pathlib import Path

import pytest
import torch
from torch import nn
from trackit.models.backbone.dinov2 import DinoVisionTransformer
from trackit.models.methods.LATrack.LATrack import LATrack_DINOv2
from trackit.models.methods.LATrack.LATrack_full_finetune import LATrackBaseline_DINOv2
from trackit.models.methods.LATrack.modules.LATrack import (
    LATrackLayer, LinearWithLATrack, compute_rand_pair_orth_loss)
from trackit.models.methods.LATrack.diagnostics import (
    GroupProbe, ablate_groups, counterfactual_report, effective_delta_norm)


def make_vit():
    torch.manual_seed(12)
    return DinoVisionTransformer(img_size=56, patch_size=14, embed_dim=32, depth=2,
                                 num_heads=4, mlp_ratio=2, block_chunks=0, acc='none')


def make_model(groups=4):
    return LATrack_DINOv2(make_vit(), (2, 2), (4, 4), 12, 12., 0., False, 4, groups)


def inputs(batch=2):
    return dict(z=torch.randn(batch, 6, 28, 28), x=torch.randn(batch, 6, 56, 56),
                d=torch.randn(batch, 6, 28, 28), z_feat_mask=torch.ones(batch, 2, 2, dtype=torch.long),
                d_feat_mask=torch.ones(batch, 2, 2, dtype=torch.long))


@pytest.mark.parametrize('groups', [1, 2, 4, 8])
def test_group_forward_matches_concat(groups):
    layer = LATrackLayer(9, 7, 12, 12., 0., r_retained=4, n_groups=groups)
    x = torch.randn(2, 5, 9)
    a = torch.cat([layer.A, *layer.GA]); b = torch.cat([layer.B, *layer.GB], 1)
    torch.testing.assert_close(layer(x), x @ a.T @ b.T)
    assert not layer.A.requires_grad and not layer.B.requires_grad
    assert all(v.requires_grad for v in (*layer.GA, *layer.GB))
    assert torch.isfinite(layer(x)).all()


@pytest.mark.parametrize('retained,groups', [(0, 2), (12, 2), (3, 2), (4, 0)])
def test_invalid_rank_settings(retained, groups):
    with pytest.raises(ValueError):
        LATrackLayer(9, 7, 12, 12., 0., r_retained=retained, n_groups=groups)


def test_merge_unmerge_and_positional_loading():
    layer = LinearWithLATrack(nn.Linear(9, 7), 12, 12., 0., r_retained=4, n_groups=4)
    x = torch.randn(2, 9); before = layer(x)
    state = copy.deepcopy(layer.state_dict()); layer.load_state_dict(state)
    layer.merge(); torch.testing.assert_close(layer(x), before, atol=1e-6, rtol=1e-5)
    layer.unmerge(); torch.testing.assert_close(layer(x), before, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize('groups', [1, 2, 4, 8])
def test_training_checkpoint_roundtrip_and_merged_inference(groups):
    model = make_model(groups).eval(); data = inputs()
    with torch.no_grad(): before = model(**data)
    state = model.state_dict()
    assert any(k.endswith('.lora.A') for k in state)
    assert not any(k.endswith('.linear.weight') for k in state)
    new = make_model(groups).eval(); new.load_state_dict(state, strict=False)
    baseline = LATrackBaseline_DINOv2(make_vit(), (2, 2), (4, 4)).eval()
    result = baseline.load_state_dict(state, strict=False)
    assert not result.unexpected_keys
    with torch.no_grad():
        for obj in (new(**data), baseline(**data)):
            for k in before: torch.testing.assert_close(obj[k], before[k], atol=1e-5, rtol=1e-4)


def test_backward_optimizer_and_probe_logs(tmp_path):
    model = make_model().train(); model._latrack_probe = GroupProbe(model, tmp_path, every=1, max_samples=2)
    selected = [v for v in model.parameters() if v.requires_grad]
    optimizer = torch.optim.AdamW(selected, lr=1e-3)
    data = inputs(); out = model(**data)
    loss = sum(v.square().mean() for v in out.values()) + compute_rand_pair_orth_loss(model, 1.4e-3)
    loss.backward()
    for layer in model.modules():
        if isinstance(layer, LATrackLayer):
            assert layer.A.grad is None and layer.B.grad is None
            assert all(v.grad is not None for v in (*layer.GA, *layer.GB))
    model._latrack_probe.before_step(0, 0); optimizer.step(); model._latrack_probe.after_step()
    rows = list(csv.DictReader(model._latrack_probe.response_path.open()))
    assert len(rows) == 2 * 4 * 2  # q/v, groups, batch entries
    assert all(abs(float(r['rgb_share']) + float(r['tir_share']) - 1.) < 1e-6 for r in rows)
    learning = list(csv.DictReader(model._latrack_probe.learning_path.open()))
    assert len(learning) == 8
    assert all(float(r['A_update_norm']) > 0 for r in learning)


def test_probe_does_not_change_outputs_or_rng(tmp_path):
    model = make_model().eval(); data = inputs()
    with torch.no_grad(): normal = model(**data)
    keys = set(model.state_dict())
    model._latrack_probe = GroupProbe(model, tmp_path, every=1)
    rng = torch.random.get_rng_state().clone()
    with torch.no_grad(): recorded = model(**data)
    assert torch.equal(rng, torch.random.get_rng_state())
    for k in normal: assert torch.equal(normal[k], recorded[k])
    assert keys == set(model.state_dict())


def test_ablation_and_counterfactual_restoration(tmp_path):
    model = make_model().eval(); data = inputs(1)
    model._latrack_probe = GroupProbe(model, tmp_path, every=1)
    model._latrack_probe.set_context('sequence_a', 4)
    result = counterfactual_report(model, data, groups=[0])
    assert [r['condition'] for r in result[:3]] == ['drop_rgb', 'drop_tir', 'drop_group_0']
    assert len([r for r in result if r['condition'] == 'group_input_sensitivity']) == 8
    assert all(r['score_map_rms_change'] >= 0 for r in result[:3])
    assert all(abs(r['rgb_input_share'] + r['tir_input_share'] - 1) < 1e-6 for r in result[3:])
    assert model._latrack_probe.context['sequence'] == 'sequence_a'
    assert all(not l._latrack_disabled_groups for l in model.modules() if isinstance(l, LATrackLayer))
    with pytest.raises(ValueError):
        with ablate_groups(model, [100]): pass
    with pytest.raises(RuntimeError):
        with ablate_groups(model, [0]): raise RuntimeError('restore')
    assert all(not l._latrack_disabled_groups for l in model.modules() if isinstance(l, LATrackLayer))


def test_effective_norm_and_orth_loss():
    a, b = torch.randn(3, 11), torch.randn(8, 3)
    torch.testing.assert_close(effective_delta_norm(a,b), (b @ a).norm())
    for n in (1,4):
        layer = LATrackLayer(11, 8, 12, 12., 0., r_retained=4, n_groups=n)
        loss = compute_rand_pair_orth_loss(layer)
        assert torch.isfinite(loss) and loss >= 0
        if n > 1: loss.backward(); assert any(p.grad is not None for p in layer.GA)


def test_checkpoint_export(tmp_path):
    from tools.inspect_latrack_checkpoint import inspect, read_checkpoint
    from safetensors.torch import save_file
    model = make_model(); path = tmp_path/'adapter.bin'; save_file(model.state_dict(), str(path))
    norms, pairs = inspect(read_checkpoint(path))
    assert len(norms) == 2 * 6 * 4  # qkv + proj + fc1 + fc2 per block
    assert all(abs(r['effective_delta_cosine'] - 1) < 1e-5 for r in pairs if r['group_i'] == r['group_j'])


def test_optimizer_filters_frozen_parameters():
    from trackit.runner.training.common.optimization.optimizer.per_parameter_options.apply import parse_optimizer_per_params_config
    model = make_model()
    groups = parse_optimizer_per_params_config(model, None, {'lr':1e-3,'weight_decay':.01})
    params = [v for g in groups for v in g['params']]
    assert all(v.requires_grad for v in params)
    assert not any(any(v is layer.A or v is layer.B for v in params)
                   for layer in model.modules() if isinstance(layer,LATrackLayer))


def test_no_old_identifier():
    root = Path(__file__).resolve().parents[1]
    pattern = re.compile('go' + 'la', re.I)
    for f in root.rglob('*'):
        if any(part in ('.git', '__pycache__', '.pytest_cache') for part in f.parts): continue
        assert not pattern.search(f.name)
        if not f.is_file(): continue
        raw = f.read_bytes()
        if b'\0' in raw: continue
        try: text = raw.decode('utf-8')
        except UnicodeDecodeError: continue
        assert not pattern.search(text), str(f)


def test_svd_grouping_preserves_effective_matrix():
    pytest.importorskip('k_means_constrained')
    from pretrained_models.params_svd_grouping import grouping_params
    a, b = torch.randn(12, 9), torch.randn(7, 12)
    ac, bc, ga, gb, meta = grouping_params(a, b, 4, 4, return_metadata=True)
    rebuilt = bc @ ac + sum(bb @ aa for aa, bb in zip(ga,gb))
    torch.testing.assert_close(rebuilt, b @ a, atol=1e-5, rtol=1e-5)
    indices = meta['retained_original_rank_indices'] + sum(meta['group_original_rank_indices'], [])
    assert sorted(indices) == list(range(12))


def test_default_trainer_calls_diagnostics_at_optimizer_step(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from contextlib import nullcontext
    import trackit.runner.training.default as training
    from trackit.runner.training.common.optimization.amp.parameter_updater import ParameterUpdater_WithAMPSupport
    from trackit.criteria import CriterionOutput
    model = make_model().train()
    model._latrack_probe = GroupProbe(model, tmp_path, every=1)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    updater = ParameterUpdater_WithAMPSupport(torch.amp.GradScaler('cpu', enabled=False))
    options = SimpleNamespace(ema=None, optimizer=optimizer, is_apex_optimizer=False,
        lr_scheduler_per_iteration=None, lr_scheduler_per_epoch=None,
        weight_decay_scheduler_per_iteration=None, weight_decay_scheduler_per_epoch=None,
        parameter_updater=updater, amp_auto_cast_fn=nullcontext,
        autograd_detect_anomaly_fn=nullcontext, grad_accumulation_steps=1, zero_grad_set_to_none=True)
    trainer = training.DefaultTrainer(SimpleNamespace(model=model), nn.Identity(), options,
                                     None, {}, detect_unused_parameters=False)
    assert trainer._torch_compile_options is None
    trainer._model = lambda x, target: CriterionOutput(sum(v.square().mean() for v in model(**x).values()))
    trainer._epoch = 0
    monkeypatch.setattr(training, 'reduce_dict_async', lambda metrics: SimpleNamespace(get=lambda:metrics))
    monkeypatch.setattr(training, 'get_current_metric_logger', lambda: SimpleNamespace(log=lambda _:None))
    trainer.run(SimpleNamespace(input=inputs(1), target={}))
    assert trainer._iteration == 1
    rows = list(csv.DictReader(model._latrack_probe.learning_path.open()))
    assert len(rows) == 8 and all(float(r['deltaW_update_norm']) > 0 for r in rows)


@pytest.mark.parametrize('mixins', [[], ['diagnostics'], ['diagnostics','evaluation'], ['large']])
def test_configuration_paths_and_mixins(mixins, monkeypatch):
    from types import SimpleNamespace
    from trackit.core.boot.funcs.main.load_config import load_config
    import trackit.core.boot.funcs.utils.custom_yaml_loader as loader
    monkeypatch.setattr(loader, 'get_global_constant', lambda *args: 1)
    root = Path(__file__).resolve().parents[1]
    args = SimpleNamespace(config_path=str(root/'config'), method_name='LATrack', config_name='dinov2',
                           mixin_config=mixins, eval='evaluation' in mixins, weight_path=['adapter.bin'])
    cfg = load_config(args)
    assert cfg['type'] == 'LATrack' and cfg['model']['lora']['n_groups'] == 8
    if 'diagnostics' in mixins:
        assert cfg['run']['efficiency_assessment']['enabled'] is False
    if 'evaluation' in mixins:
        assert set(cfg['run']['runner']) == {'test'}


def test_scaling_metadata_alpha_one_and_rslora_roundtrip():
    model = LATrack_DINOv2(make_vit(),(2,2),(4,4),12,1.,0.,True,4,4).eval()
    state = model.state_dict(); assert float(state['lora_alpha']) == 1.
    new = LATrack_DINOv2(make_vit(),(2,2),(4,4),12,17.,0.,False,4,4).eval()
    new.load_state_dict(state,strict=False)
    baseline = LATrackBaseline_DINOv2(make_vit(),(2,2),(4,4)).eval()
    baseline.load_state_dict(state,strict=False)
    data = inputs(1)
    with torch.no_grad():
        expected = model(**data)
        for actual in (new(**data),baseline(**data)):
            for key in expected: torch.testing.assert_close(actual[key],expected[key],atol=1e-5,rtol=1e-4)


def test_evaluation_sequence_metadata_and_input_capture(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from trackit.runner.evaluation.distributed.tracker_evaluator import run_tracker_evaluator
    model = make_model().eval();model._latrack_probe = GroupProbe(model,tmp_path,every=1,max_samples=2)
    data = inputs(2)
    tasks = [SimpleNamespace(id=i,tracker_do_tracking_context=SimpleNamespace(frame_index=7+i),
                             task_creation_context=None) for i in range(2)]
    ev = SimpleNamespace(begin=lambda _:None,prepare_initialization=lambda:None,on_initialized=lambda _:None,
        prepare_tracking=lambda:data,on_tracked=lambda _:None,do_custom_update=lambda *_:None,end=lambda:'ok',
        all_tracking_sequence_context={i:SimpleNamespace(sequence_info=SimpleNamespace(sequence_name=f'seq{i}')) for i in range(2)})
    monkeypatch.setenv('LATRACK_DUMP_INPUTS','1')
    with torch.no_grad():
        assert run_tracker_evaluator(ev,SimpleNamespace(tasks=tasks),lambda x:model(**x),model) == 'ok'
    rows=list(csv.DictReader(model._latrack_probe.response_path.open()))
    assert {(r['sequence'],r['frame']) for r in rows} == {('seq0','7'),('seq1','8')}
    assert len(list(tmp_path.glob('inputs-*.npz'))) == 1
