import copy
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
import pytest
import torch

from test_latrack import make_model, inputs
from trackit.models.methods.LATrack.diagnostics import GroupProbe, counterfactual_report
from trackit.models.methods.LATrack.reviewer_export import ReviewerExporter, box_iou, contribution_from_ious


def test_iou_contribution_preserves_sign_and_undefined_cases():
    r=contribution_from_ious(.8,.3,.7)
    assert r['rgb_iou_drop']==pytest.approx(.5)
    assert r['rgb_contribution']==pytest.approx(5/6)
    assert r['tir_contribution']==pytest.approx(1/6)
    assert contribution_from_ious(.1,.2,.3)['rgb_contribution'] is None
    assert contribution_from_ious(None,.2,.3)['rgb_contribution'] is None
    assert contribution_from_ious(.8,.799999,.8)['rgb_contribution'] is None
    assert box_iou([0,0,10,10],[0,0,10,10])==1.


def test_training_update_manifest_includes_every_accumulated_microbatch(tmp_path):
    m=make_model();p=GroupProbe(m,tmp_path,every=100)
    for iteration,seq in [(0,'first'),(1,'second')]:
        p.set_training_context(iteration,2,[{'sequence':seq,'frame':iteration+5,'d_frame':1}],grad_accumulation_steps=2)
    rows=[json.loads(line) for line in p.provenance_path.read_text().splitlines()]
    assert [r['optimizer_step'] for r in rows]==[0,0]
    assert [r['microbatch_in_step'] for r in rows]==[0,1]
    assert [r['samples'][0]['sequence'] for r in rows]==['first','second']


def fixture_export(tmp_path):
    from trackit.runner.evaluation.distributed.tracker_evaluator.components.post_process.box_with_score_map import PostProcessing_BoxWithScoreMap
    m=make_model().eval();p=GroupProbe(m,tmp_path,every=1);m._latrack_probe=p
    ctx=[dict(dataset='synthetic_test_only',sequence='videoA',frame='10',task_id='7',condition='normal',online_template_source_frame=0)]
    p.set_batch_contexts(ctx);sample=inputs(1)
    with torch.no_grad():normal=m(**sample)
    post=PostProcessing_BoxWithScoreMap(torch.device('cpu'),(4,4),(56,56),.45);post.start()
    result=post(normal)
    pred=SimpleNamespace(box=result['box'][0].detach().numpy(),confidence=float(result['confidence'][0]))
    pair=torch.zeros(6,64,64);pair[0]=160;pair[1]=60;pair[2]=20;pair[3:]=90
    task=SimpleNamespace(id=7,tracker_do_tracking_context=SimpleNamespace(frame_index=10,
        gt_bbox=np.array([10.,10.,40.,40.]),input_data={'image':pair}))
    context=SimpleNamespace(temporary_objects={'x_cropping_params':np.array([[[1.,1.],[0.,0.]]]),
        'x_frame_sizes':[np.array([64,64])]},result=SimpleNamespace(get=lambda _:pred))
    ev=SimpleNamespace(pipelines=[SimpleNamespace(model_output_post_process=post)],current_tracking_context=context)
    exporter=ReviewerExporter(p,'^videoA$',every=1,max_frames=2)
    return m,p,sample,ev,SimpleNamespace(tasks=[task]),exporter


def test_reviewer_exports_original_pair_and_preserves_prediction_state(tmp_path):
    m,p,sample,ev,data,exporter=fixture_export(tmp_path)
    weights={k:v.clone() for k,v in m.state_dict().items()}
    original={k:v.clone() for k,v in sample.items()}
    clock=p.forward_index;rng=torch.random.get_rng_state().clone()
    exporter.capture(ev,data,m,sample)
    assert p.forward_index==clock and torch.equal(rng,torch.random.get_rng_state())
    assert all(torch.equal(v,m.state_dict()[k]) for k,v in weights.items())
    assert all(torch.equal(v,sample[k]) for k,v in original.items())
    rows=list(csv.DictReader((exporter.root/'frames.csv').open()));assert len(rows)==1
    row=rows[0];assert row['sequence']=='videoA' and row['frame']=='10'
    rgb=np.asarray(Image.open(exporter.root/row['rgb_path']))
    tir=np.asarray(Image.open(exporter.root/row['tir_path']))
    assert np.array_equal(rgb[0,0],[160,60,20]) and tir[0,0]==90
    assert row['scope']=='all' and row['analysis_iou_normal']!=''
    groups=list(csv.DictReader((exporter.root/'groups.csv').open()));assert len(groups)==8
    exporter.capture(ev,data,m,sample) # no duplicate frame export
    assert len(list(csv.DictReader((exporter.root/'frames.csv').open())))==1


def test_reviewer_sequence_and_frame_selection(tmp_path):
    _,p,_,_,_,_=fixture_export(tmp_path)
    ex=ReviewerExporter(p,'^videoA$',frames=[4,8])
    assert ex.selected({'sequence':'videoA','frame':'4','task_id':'0'})
    assert not ex.selected({'sequence':'videoB','frame':'4','task_id':'0'})
    assert not ex.selected({'sequence':'videoA','frame':'5','task_id':'0'})
    window=ReviewerExporter(p,'videoA',start_frame=20,end_frame=40)
    assert not window.selected({'sequence':'videoA','frame':'10','task_id':'0'})
    assert window.selected({'sequence':'videoA','frame':'30','task_id':'0'})


def test_search_scope_and_output_callback(tmp_path):
    m=make_model().eval();sample=inputs(1);seen={}
    # Inspect exact modified inputs using a temporary forward hook.
    captured=[]
    h=m.register_forward_pre_hook(lambda module,args,kwargs:captured.append({k:v.clone() for k,v in kwargs.items()}),with_kwargs=True)
    counterfactual_report(m,sample,drop_scope='search',output_callback=lambda label,value:seen.update({label:value}))
    h.remove()
    assert set(seen)=={'normal','drop_rgb','drop_tir'}
    assert torch.equal(captured[1]['z'],sample['z']) and torch.equal(captured[1]['d'],sample['d'])
    assert torch.count_nonzero(captured[1]['x'][:,:3])==0
    assert torch.equal(captured[1]['x'][:,3:],sample['x'][:,3:])


def test_reviewer_plot_uses_only_exported_values(tmp_path):
    from tools.plot_latrack_reviewer import render
    m,p,sample,ev,data,ex=fixture_export(tmp_path);ex.capture(ev,data,m,sample)
    path=ex.root/'frames.csv';rows=list(csv.DictReader(path.open()))
    # Explicit synthetic QA fixture, never a claimed research result.
    rows[0].update(rgb_contribution='.75',tir_contribution='.25')
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    image=render(ex.root,'videoA',tmp_path/'synthetic_test_only_figure',frame_ids=[10])
    assert image.exists() and image.with_suffix('.pdf').exists()
    assert json.loads(image.with_suffix('.json').read_text())['selected_frames']==[10]


def test_trace_training_step_resolves_sequences(tmp_path):
    from tools.trace_latrack_training import trace
    p=GroupProbe(make_model(),tmp_path,every=1)
    p.set_training_context(0,0,[{'sequence':'videoA','frame':5}])
    learning=tmp_path/'learning.csv'
    learning.write_text('optimizer_step,rank,module,group,deltaW_update_norm\n0,0,layer,0,0.1\n')
    result=trace(learning,p.provenance_path,0)
    assert result['participating_microbatches'][0]['samples'][0]['sequence']=='videoA'


def test_reviewer_is_called_by_evaluation_without_replacing_tracking_output(tmp_path):
    from trackit.runner.evaluation.distributed.tracker_evaluator import run_tracker_evaluator
    m,p,sample,ev,data,exporter=fixture_export(tmp_path)
    p.reviewer=exporter
    task=data.tasks[0]
    task.tracker_do_init_context=None
    task.task_creation_context=SimpleNamespace(sequence_name='videoA',dataset_name='synthetic_test_only')
    ev.begin=lambda _:None;ev.prepare_initialization=lambda:None;ev.on_initialized=lambda _:None
    ev.prepare_tracking=lambda:sample
    outputs=[];ev.on_tracked=lambda out:outputs.append(out)
    ev.do_custom_update=lambda *_:None;ev.end=lambda:'completed'
    with torch.no_grad():
        normal=m(**sample)
        result=run_tracker_evaluator(ev,data,lambda x:m(**x),m)
    assert result=='completed' and len(outputs)==1
    assert all(torch.equal(normal[key],outputs[0][key]) for key in normal)
    assert len(list(csv.DictReader((exporter.root/'frames.csv').open())))==1
