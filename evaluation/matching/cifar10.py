"""Full-sharing CIFAR-10 comparison on the frozen paper specialists."""
import json
from pathlib import Path
from statistics import mean
import torch

from common.runtime import seed_everything, write_json
from evaluation.reconstruction import relative_raw_error
from evaluation.protocol import accuracy_metrics
from merging.cifar10 import hidden as measure_hidden
from common.finite_group import planar_group
from training import cifar10 as campaign
from merging.planar import residual_merging as residual
from training.planar.data import image_dataset
from training.planar.disjoint_tasks import TASKS
from merging.planar.regular_ward import match_partition
from evaluation.matching.provenance import partition_digest, partition_memberships
from merging.planar.zipit import recalibrate_batch_norm
from training.planar.runtime import symmetry_actions


def read(path):
    return json.loads(path.read_text())


def evaluate(case, output, *, ward_statistics=None):
    group, pair = case['group'], case['pair']
    output.mkdir(parents=True, exist_ok=True)
    source = Path(case['source'])
    config = read(source/'config.json')
    assert config['cohort']==group and config['architecture']['fields']==case['fields']
    map_dir = source/'maps'/f'pair_{pair}'
    map_protocol = read(map_dir/'protocol.json')
    validation_dir = Path(case['validation_results']).parent
    original = read(validation_dir/'protocol.json')
    calibration_views = map_protocol.get('calibration_views', 'all')
    assert original.get('calibration_views', 'all') == calibration_views
    assert campaign.digest(map_dir/'moments.pt')==original['moments_sha256']
    torch.set_num_threads(4)
    seed_everything(0)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    originals, sources, hashes = campaign.load_sources(source, config, pair)
    del originals
    assert hashes==map_protocol['sources']==original['source_sha256']
    calibration, validation, indices, split = campaign.calibration(config)
    assert indices==map_protocol['calibration_indices'] and split==map_protocol['split']
    assert not set(indices)&set(split['validation'])
    records=torch.load(map_dir/'moments.pt',weights_only=True,map_location='cpu')
    settings = config['merging']
    heldout=residual.collect_backbone_statistics(
        sources, validation, 'cuda', settings['calibration_examples'], settings['samples_per_batch'],
        location=settings['stream_matching_location'], rotations=calibration_views == 'all')
    assert len(records)==len(heldout)==12
    spatial=tuple(action for _,action in symmetry_actions(group))
    norm_actions = spatial if calibration_views == 'all' else spatial[:1]
    representation=planar_group(group)
    test=image_dataset(Path('data'),False,dataset='cifar10')
    assert torch.bincount(test.targets).tolist()==[1000]*10
    batches=[(x.cuda(),y) for x,y in campaign.loader(test,config)]
    labels=torch.cat([y for _,y in batches])
    assert len(labels)==10000
    probe=batches[0][0][:16]
    classes=[TASKS['a'],TASKS['b']]
    paper_rows={row['method']:row for row in read(Path(case['test_results']))}
    rows=[]
    alternative = 'ward_group_balanced' if ward_statistics is not None else 'zipit_rule'
    for criterion in ('ward', alternative):
        rule = 'ward' if criterion == 'ward_group_balanced' else criterion
        anchors=[]
        for i,rec in enumerate(records):
            matching_record = ward_statistics(rec, representation) if criterion == 'ward_group_balanced' else rec
            similarity=residual.study.similarities(matching_record,group)[0]
            match=match_partition(similarity,len(similarity)//2,group_name=group,criterion=rule, alpha=.3)
            anchors.append(residual.canonical_regular_map(match,group))
            print(group,pair,criterion,'interface',i+1,flush=True)
        actions=[residual.quotient_actions(mapping.unmerge,group) for mapping in anchors]
        fitted=[residual.fit_equivariant_decoder(record,anchor,group,1.,config['merging']['relative_ridge'])
                for record,anchor in zip(records,anchors)]
        for mapping in anchors+fitted:
            residual.regular_map_audit(mapping,group)
        for fit,maps in ((False,anchors),(True,fitted)):
            model=campaign.make_model(config,sources,dict(regular_equal=anchors,regular_full=maps),
                                      actions,'regular_full',9)
            recalibrate_batch_norm(model,calibration,'cuda',4096,input_actions=norm_actions)
            model.eval()
            campaign.optimize_shortcuts(model)
            with torch.inference_mode():
                logits=torch.cat([model(x).cpu() for x,_ in batches])
                hidden=measure_hidden(model,probe,representation,spatial)['max_relative_rms']
            assert hidden<2e-5
            metrics=accuracy_metrics(logits.split(5,dim=-1),labels,classes)
            if criterion=='ward':
                reference=paper_rows['equizipit_fit' if fit else 'equizipit']
                assert reference['source_sha256']==hashes and reference['split']=='test'
                for key in metrics:
                    assert abs(metrics[key]-reference[key])<=.0025,(key,metrics[key],reference[key])
            row=dict(dataset='cifar10',interfaces=len(records),criterion=criterion,fit=fit,group=group,pair=pair,source_sha256=hashes,
                     fields=case['fields'],split='test',test_examples=len(labels),
                     hidden_relative_rms=hidden,
                     calibration_error=mean(relative_raw_error(r,m) for r,m in zip(records,maps)),
                     heldout_error=mean(relative_raw_error(r,m) for r,m in zip(heldout,maps)),
                     partition_sha256=partition_digest(anchors), moments_sha256=original['moments_sha256'],
                     **metrics)
            if ward_statistics is not None:
                row['partition_memberships'] = partition_memberships(anchors)
            rows.append(row)
            write_json(output/'results.json',rows)
            print(row,flush=True)
            del model
    assert len(rows)==4
    write_json(output/'complete.json',dict(passed=True,split='test',rows=len(rows)))
