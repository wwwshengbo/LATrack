import csv
from types import SimpleNamespace

import torch

from test_latrack import make_model, inputs
from trackit.models.methods.LATrack.diagnostics import GroupProbe


def test_accumulated_update_recorded_even_when_forward_sampling_is_inactive(tmp_path):
    m=make_model();p=GroupProbe(m,tmp_path,every=100);m._latrack_probe=p
    opt=torch.optim.SGD([v for v in m.parameters() if v.requires_grad],lr=.01)
    for micro in range(2):
        p.set_training_context(micro,3)
        out=m(**inputs(1));sum(x.square().mean() for x in out.values()).backward()
    assert p.active is False
    p.before_step(1,3,optimizer_step=0);opt.step();p.after_step()
    rows=list(csv.DictReader(p.learning_path.open()))
    assert len(rows)==8
    assert all(r['iteration']=='1' and r['optimizer_step']=='0' for r in rows)


def test_all_layers_and_all_eight_groups_with_batch_provenance(tmp_path):
    m=make_model(groups=8);p=GroupProbe(m,tmp_path,every=1,layer_regex=r'\.lora$',max_samples=0)
    m._latrack_probe=p
    ctx=[dict(sequence=f's{i}',frame=20+i,z_frame=2,d_frame=12,condition='normal') for i in range(2)]
    p.set_training_context(15,2,ctx)
    m(**inputs(2))
    rows=list(csv.DictReader(p.response_path.open()))
    assert len(rows)==12*8*2
    assert {int(r['group']) for r in rows}==set(range(8))
    assert {r['iteration'] for r in rows}=={'15'}
    assert {(r['sequence'],r['frame']) for r in rows}=={('s0','20'),('s1','21')}


def test_automatic_sensitivity_preserves_output_clock_rng_and_sample_ids(tmp_path,monkeypatch):
    monkeypatch.setenv('LATRACK_PROBE_SENSITIVITY_EVERY','1')
    m=make_model().eval();p=GroupProbe(m,tmp_path,every=1,max_samples=2);m._latrack_probe=p
    ctx=[dict(sequence=f's{i}',frame=str(i+9),condition='normal') for i in range(2)]
    p.set_batch_contexts(ctx);data=inputs(2)
    with torch.no_grad():baseline=m(**data)
    clock=p.forward_index;rng=torch.random.get_rng_state().clone()
    p.maybe_measure_input_sensitivity(m,data)
    assert p.forward_index==clock and p.batch_contexts==ctx
    assert torch.equal(rng,torch.random.get_rng_state())
    with torch.no_grad():after=m(**data)
    assert all(torch.equal(baseline[k],after[k]) for k in baseline)
    rows=list(csv.DictReader(next(tmp_path.glob('modality-sensitivity-*.csv')).open()))
    assert len(rows)==2*4*2
    assert {(r['sequence'],r['frame']) for r in rows}=={('s0','9'),('s1','10')}


def test_template_event_threshold_and_source_tracking(tmp_path):
    p=GroupProbe(make_model(),tmp_path,every=1);p.template_sources[42]=0
    p.record_template_event(42,'video',1,.84,.84)
    p.record_template_event(42,'video',2,.90,.84)
    rows=list(csv.DictReader(p.template_path.open()))
    assert [r['updated'] for r in rows]==['0','1']
    assert rows[0]['source_after']=='0' and rows[1]['source_before']=='0' and rows[1]['source_after']=='2'


def test_learning_interval_has_separate_optimizer_clock(tmp_path,monkeypatch):
    monkeypatch.setenv('LATRACK_PROBE_LEARNING_EVERY','2')
    m=make_model();p=GroupProbe(m,tmp_path,every=100);m._latrack_probe=p
    opt=torch.optim.SGD([v for v in m.parameters() if v.requires_grad],lr=.01)
    for i in range(5):
        out=m(**inputs(1));sum(x.square().mean() for x in out.values()).backward()
        p.before_step(i,0,optimizer_step=i);opt.step();p.after_step();opt.zero_grad()
    rows=list(csv.DictReader(p.learning_path.open()))
    assert {r['optimizer_step'] for r in rows}=={'0','2','4'}


def test_training_collator_keeps_sample_identities():
    from trackit.data.protocol.train_input import TrainData
    from trackit.data.methods.siamese_tracker_train.transform.default.processor import SiamTrackerTrainingPairProcessorBatchCollator
    batch=[dict(z_cropped_image=torch.zeros(6,28,28),x_cropped_image=torch.zeros(6,56,56),
                d_cropped_image=torch.zeros(6,28,28),is_positive=True,
                probe_sample_context={'sequence':'s','frame':8,'d_frame':3})]
    dst=TrainData(input={},target={},miscellanies={})
    SiamTrackerTrainingPairProcessorBatchCollator()(batch,dst)
    assert dst.miscellanies['probe_sample_contexts'][0]['d_frame']==3


def test_main_pipeline_emits_template_event_after_real_update_call(tmp_path):
    from trackit.runner.evaluation.distributed.tracker_evaluator.default.pipelines.one_stream import OneStreamTracker_Evaluation_MainPipeline
    p=GroupProbe(make_model(),tmp_path,every=1);p.template_sources[8]=0
    calls=[]
    pipeline=OneStreamTracker_Evaluation_MainPipeline.__new__(OneStreamTracker_Evaluation_MainPipeline)
    pipeline.template_updater=SimpleNamespace(threshold=.84,update=lambda *args:calls.append(args))
    pred=SimpleNamespace(confidence=.93,box=[0,0,10,10])
    task=SimpleNamespace(id=8,tracker_do_tracking_context=SimpleNamespace(frame_index=3,input_data={'image':torch.zeros(6,20,20)}))
    context=SimpleNamespace(input_data=SimpleNamespace(tasks=[task]),result=SimpleNamespace(get=lambda _:pred),
        all_tracks={8:SimpleNamespace(sequence_info=SimpleNamespace(sequence_name='v',dataset_name='RGBT234'))})
    pipeline.do_custom_update(None,SimpleNamespace(_latrack_probe=p),context)
    assert len(calls)==1
    rows=list(csv.DictReader(p.template_path.open()))
    assert rows[0]['updated']=='1' and rows[0]['source_after']=='3' and rows[0]['dataset']=='RGBT234'
