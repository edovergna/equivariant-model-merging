"""Pinned postactivation ResNet scalar ZipIt and anchored reconstruction study."""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from common.reconstruction import fit_decoder, reconstruction_error
from common.runtime import write_json, seed_everything, inference_flops
from common.zipit_reference import official_graph, audit_resnet_transport
from experiments.mnist.ordinary_resnet import build_model
from experiments.mnist.residual_merging import transport_conv, transport_norm, ChannelMap
from experiments.mnist.fit_ablation import heldout_indices
from experiments.mnist.zipit import recalibrate_batch_norm

RIDGES=(1e-6,1e-5,1e-4,1e-3,1e-2)


class Merged(nn.Module):
    def __init__(self,sources,maps,anchors,depth):
        super().__init__()
        assert depth in range(1,10)
        self.depth=depth
        self.conv=transport_conv([s.conv1 for s in sources],maps['stage1'][0],torch.eye(3).repeat(2,1))
        self.bn=transport_norm([s.bn1 for s in sources],anchors['stage1'][0],None)
        self.blocks=nn.ModuleList()
        for stage in range(1,(depth-1)//3+2):
            m,u=maps[f'stage{stage}']
            for i in range(min(3, depth - (stage - 1) * 3)):
                orig=[getattr(s,f'layer{stage}')[i] for s in sources]
                b=copy.deepcopy(orig[0]); key=f'layer{stage}.{i}'
                mh,uh=maps[key]
                previous=maps[f'stage{stage-1}'][1] if stage>1 and i==0 else u
                b.conv1=transport_conv([v.conv1 for v in orig],mh,previous)
                b.bn1=transport_norm([v.bn1 for v in orig],anchors[key][0],None)
                b.conv2=transport_conv([v.conv2 for v in orig],m,uh)
                b.bn2=transport_norm([v.bn2 for v in orig],anchors[f'stage{stage}'][0],None)
                if len(orig[0].shortcut):
                    b.shortcut=nn.Sequential(transport_conv([v.shortcut[0] for v in orig],m,previous),
                        transport_norm([v.shortcut[1] for v in orig],anchors[f'stage{stage}'][0],None))
                else:
                    b.shortcut=ChannelMap((m@u).to(b.conv1.weight))
                self.blocks.append(b)
        u=maps[f'stage{(depth-1)//3+1}'][1]
        self.tails=nn.ModuleList()
        for i,s in enumerate(sources):
            if depth==9:
                head=nn.Linear(u.shape[1],5,device=s.linear.weight.device)
                with torch.no_grad():
                    head.weight.copy_(s.linear.weight@u.chunk(2,0)[i].to(s.linear.weight))
                    head.bias.copy_(s.linear.bias)
                self.tails.append(nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),head))
                continue
            suffix=[ChannelMap(u.chunk(2,0)[i].to(s.conv1.weight))]
            suffix.extend(copy.deepcopy(getattr(s,f'layer{j//3+1}')[j%3]) for j in range(depth,9))
            suffix.extend([nn.AdaptiveAvgPool2d(1),nn.Flatten(),copy.deepcopy(s.linear)])
            self.tails.append(nn.Sequential(*suffix))

    def forward(self,x):
        x=F.relu(self.bn(self.conv(x)))
        for b in self.blocks:x=b(x)
        return torch.cat([tail(x) for tail in self.tails],1)


def sites(source):
    result={'stage1':source.layer2[0].conv1,'stage2':source.layer3[0].conv1,'stage3':source.avgpool}
    result.update({f'layer{s}.{i}':getattr(source,f'layer{s}')[i].conv2 for s in (1,2,3) for i in range(3)})
    return result


@torch.no_grad()
def collect(sources,loader):
    values,handles={},[]
    records={}
    for origin,s in enumerate(sources):
        s.eval()
        for key,module in sites(s).items():
            handles.append(module.register_forward_pre_hook(lambda m,args,o=origin,k=key: values.__setitem__((o,k),args[0].detach().clone())))
    try:
        for images,_ in loader:
            for s in sources:s(images.cuda())
            for key in sites(sources[0]):
                xs=[values[o,key].permute(0,2,3,1).flatten(0,2) for o in (0,1)]
                idx=torch.linspace(0,len(xs[0])-1,min(512,len(xs[0])),device='cuda').long()
                x=torch.cat([v[idx] for v in xs],1).double()
                if key not in records:
                    records[key]=dict(sum=torch.zeros(x.shape[1],dtype=torch.float64),product=torch.zeros(x.shape[1],x.shape[1],dtype=torch.float64),count=0)
                r=records[key];r['sum']+=x.sum(0).cpu();r['product']+=(x.T@x).cpu();r['count']+=len(x)
    finally:
        for h in handles:h.remove()
    return records


def match(records):
    ns,_=official_graph();result={}
    for key,r in records.items():
        covariance=(r['product']-torch.outer(r['sum'],r['sum'])/r['count'])/(r['count']-1)
        covariance.diagonal().clamp_(min=0)
        result[key]=ns['match_tensors_zipit']({'covariance':covariance.float()},r=.5,a=.3,b=1.)
    return result


@torch.no_grad()
def evaluate(model,loader,output):
    model.eval();scores=[];labels=[];inv=0.;count=0
    for x,y in loader:
        x=x.cuda();z=model(x);scores.append(z.cpu());labels.append(y)
        for turn in range(4):
            rotated=model(torch.rot90(x,turn,(-2,-1)))
            # Supported-task probability MSE, independent of primary identity score.
            for task in (0,1):
                mask=(y//5==task).cuda()
                p=z[mask,task*5:(task+1)*5].softmax(-1)
                q=rotated[mask,task*5:(task+1)*5].softmax(-1)
                inv+=float((p-q).square().sum())
        count+=len(y)
    scores=torch.cat(scores);labels=torch.cat(labels)
    torch.save(dict(logits=scores,labels=labels),output)
    acc=[]
    for task in (0,1):
        mask=labels//5==task
        acc.append(float((scores[mask,task*5:(task+1)*5].argmax(-1)==labels[mask]%5).float().mean()))
    return dict(task_a_accuracy=acc[0],task_b_accuracy=acc[1],mean_task_accuracy=sum(acc)/2,
                joint_accuracy=float((scores.argmax(-1)==labels).float().mean()),invariance_error=inv/(4*count),examples=count)


@torch.no_grad()
def gates(sources,images,records,output):
    audit=audit_resnet_transport(transport_conv,transport_norm)
    ns,_=official_graph()
    graph=ns['ResNetGraph'](sources[0]).graphify();graph.add_hooks(device='cuda')
    captured={};handles=[]
    for key,module in sites(sources[0]).items():
        handles.append(module.register_forward_pre_hook(lambda m,args,k=key:captured.__setitem__(k,args[0].detach().clone())))
    sources[0](images)
    # Match each official PREFIX to its successor module and check feature values.
    by_module={id(v):k for k,v in sites(sources[0]).items()}
    by_module[id(sources[0].layer2[0].shortcut[0])]='stage1'
    by_module[id(sources[0].layer3[0].shortcut[0])]='stage2'
    checked=0
    for node,value in graph.intermediates.items():
        successor=next(n for n in graph.succs(node) if graph.get_node_info(n)['type']==ns['NodeType'].MODULE)
        module=graph.get_module(graph.get_node_info(successor)['layer'])
        key=by_module[id(module)]
        expected=captured[key].permute(1,0,2,3).flatten(1)
        torch.testing.assert_close(value,expected)
        checked+=1
    assert checked==12
    graph.clear_hooks()
    for h in handles:h.remove()
    controls={}
    for key,r in records.items():
        n=len(r['sum']);w=n//2
        controls[key]=(torch.eye(n),torch.eye(n))
    expected=torch.cat([s(images) for s in sources],1)
    for depth in (3,6,9):
        model=Merged(sources,controls,controls,depth).cuda().eval()
        torch.testing.assert_close(model(images),expected,atol=3e-4,rtol=3e-4)
        oracle={k:(torch.eye(len(r['sum'])//2).repeat(1,2)/2,torch.eye(len(r['sum'])//2).repeat(2,1)) for k,r in records.items()}
        model=Merged([sources[0],sources[0]],oracle,oracle,depth).cuda().eval()
        torch.testing.assert_close(model(images),torch.cat([sources[0](images)]*2,1),atol=3e-4,rtol=3e-4)
    write_json(output/'gates.json',dict(passed=True,official_graph_audit=audit,official_feature_sites=checked,
        uncompressed_recovery=True,oracle_duplicate_recovery=True,depths=[3,6,9]))


def run(launch,pair,check):
    torch.set_num_threads(4);seed_everything(0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    config=json.loads((launch/'config.json').read_text())
    output=launch/('merge_check' if check else 'merges')/f'pair_{pair}'
    if not check:
        assert json.loads((launch/'merge_check/pair_0/complete.json').read_text())['passed']
    output.mkdir(parents=True,exist_ok=False)
    sources=[];hashes={}
    for task in ('a','b'):
        d=launch/'sources'/f'pair_{pair}'/task
        assert json.loads((d/'complete.json').read_text())['passed']
        path=d/'best.pt';hashes[task]=hashlib.sha256(path.read_bytes()).hexdigest()
        payload=torch.load(path,map_location='cpu',weights_only=True)
        assert payload['config']==config
        s=build_model(config);s.load_state_dict(payload['state_dict'],strict=True);sources.append(s.cuda().eval())
    split=json.loads((launch/'sources'/f'pair_{pair}'/'a/split_indices.json').read_text())
    p=config['preprocessing'];data=datasets.CIFAR10('data',train=True,download=False,
        transform=transforms.Compose([transforms.ToTensor(),transforms.Normalize(p['mean'],p['std'])]))
    targets=torch.tensor(data.targets)
    bn=heldout_indices(split,targets,[],count=4096,seed=20261110)
    fit=bn[:1024];hold=heldout_indices(split,targets,bn,count=1024,seed=20261111)
    def loader(ids):return DataLoader(Subset(data,ids),batch_size=128,num_workers=4,pin_memory=True)
    protocol=dict(config=config,pair=pair,source_sha256=hashes,fit_indices=fit,bn_indices=bn,heldout_indices=hold,
        test_evaluated=False,check_only=check,primary_views='identity',invariance_views='four rotations',
        source_bn='selected checkpoint statistics',merged_bn='frozen anchor affine; identity-only reset on B',
        implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write_json(output/'protocol.json',protocol)
    records=collect(sources,loader(fit[:128] if check else fit))
    heldout=collect(sources,loader(hold[:128] if check else hold))
    torch.save(dict(fit=records,heldout=heldout),output/'moments.pt')
    images=next(iter(loader(fit)))[0][:8].cuda()
    gates(sources,images,records,output)
    anchors=match(records)
    duplicate_records={}
    for key,r in records.items():
        w=len(r['sum'])//2
        duplicate_records[key]=dict(sum=r['sum'][:w].repeat(2),
            product=r['product'][:w,:w].repeat(2,2),count=r['count'])
    duplicate_maps=match(duplicate_records)
    duplicate=[]
    with torch.no_grad():
        expected=torch.cat([sources[0](images)]*2,1)
        for depth in (3,6,9):
            model=Merged([sources[0],sources[0]],duplicate_maps,duplicate_maps,depth).cuda().eval()
            actual=model(images)
            duplicate.append(dict(shared_blocks=depth,max_logit_error=float((actual-expected).abs().max()),
                passed=bool(torch.allclose(actual,expected,atol=3e-4,rtol=3e-4))))
            del model
    write_json(output/'automatic_duplicate.json',dict(scope='initial-partition mean/copy, not fitted-map recovery',rows=duplicate))
    variants={'zipit':anchors};diagnostics={};fits={}
    for ridge in RIDGES:
        name=f'fit_{ridge:.0e}';variants[name]={};fits[name]={}
        for key,r in records.items():
            m,u,info=fit_decoder(r['product']/r['count'],anchors[key][1],ridge=ridge)
            variants[name][key]=(m.float(),u.float());fits[name][key]=info
    torch.save(dict(variants=variants,solver=fits),output/'maps.pt')
    for name,maps in variants.items():
        diagnostics[name]={key:dict(fit=reconstruction_error(records[key]['product']/records[key]['count'],m.double(),u.double()),
            heldout=reconstruction_error(heldout[key]['product']/heldout[key]['count'],m.double(),u.double())) for key,(m,u) in maps.items()}
    write_json(output/'reconstruction.json',diagnostics)
    rows=[]
    for depth in (3,6,9):
        for name,maps in variants.items():
            if check and name not in ('zipit','fit_1e-04'):continue
            start=time.monotonic();model=Merged(sources,maps,anchors,depth).cuda()
            with torch.no_grad():recalibrate_batch_norm(model,loader(bn[:256] if check else bn),'cuda',256 if check else 4096,rotations=False)
            model.eval();destination=output/f'block{depth}_{name}';destination.mkdir()
            torch.save(model.state_dict(),destination/'model.pt')
            rebuilt=Merged(sources,maps,anchors,depth).cuda().eval()
            rebuilt.load_state_dict(torch.load(destination/'model.pt',map_location='cpu',weights_only=True),strict=True)
            with torch.no_grad():torch.testing.assert_close(rebuilt(images),model(images),atol=0,rtol=0)
            del rebuilt
            result=evaluate(model,loader(split['validation'][:32] if check else split['validation']),destination/'predictions.pt')
            result.update(method=name,shared_blocks=depth,flops=inference_flops(model,images[:1])['total'],seconds=time.monotonic()-start,strict_reload=True)
            rows.append(result);write_json(output/'results.json',rows)
            del model
    if not check:
        class Pair(nn.Module):
            def __init__(self):super().__init__();self.sources=nn.ModuleList(sources)
            def forward(self,x):return torch.cat([s(x) for s in self.sources],1)
        source_pair=Pair().eval()
        baseline=evaluate(source_pair,loader(split['validation']),output/'source_predictions.pt')
        baseline['flops']=inference_flops(source_pair,images[:1])['total']
        write_json(output/'source_results.json',baseline)
    write_json(output/'complete.json',dict(passed=True,rows=len(rows),check_only=check,test_evaluated=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',type=Path,required=True);p.add_argument('--pair',type=int,required=True);p.add_argument('--check',action='store_true')
    a=p.parse_args();run(a.launch,a.pair,a.check)
