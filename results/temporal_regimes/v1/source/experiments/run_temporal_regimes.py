"""Frozen TNTST/TCOlearn pilot using exact LTLf and retained XOR corrections."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from ltlf_teacher import Teacher, ATOMS, dataset, trace_key, metrics, state_hash
from run_ltlf_teacher import ROOT, setup, write, save
from temporal_regimes import catalog, bank, fit, weights, predictions, vector_truth, size, text, xor, FALSE
from persistent_symbolic.ltlf import Formula, evaluate

DEFAULT=Path('C:/Users/kevin/gpi-experiment-work/temporal_regimes_v1')


class GatedReadout(torch.nn.Module):
    def __init__(self, width=64, tasks=8):
        super().__init__()
        self.linear=torch.nn.Linear(width,tasks)
        self.register_buffer('alive',torch.ones(width))

    def forward(self,z):
        if not self.alive.any():
            return torch.zeros((len(z),self.linear.out_features),device=z.device)
        return self.linear(z*self.alive)


def prepare(out):
    out.mkdir(parents=True,exist_ok=False)
    inputs=out/'inputs'; inputs.mkdir()
    parent=ROOT/'results/ltlf_teacher/v1'
    assert json.loads((parent/'summary.json').read_text())['audit']['passed']
    for seed in (1,2,3): shutil.copy2(parent/f'seed_{seed}_transformer/best.pt',inputs/f'teacher_{seed}.pt')
    shutil.copy2(parent/'dataset.npz',inputs/'parent_dataset.npz')
    shutil.copy2(parent/'protocol.json',inputs/'teacher_protocol.json')
    names=['experiments/temporal_regimes.py','experiments/run_temporal_regimes.py','experiments/TEMPORAL_REGIMES.md',
           'experiments/ltlf_teacher.py','experiments/run_ltlf_teacher.py','src/persistent_symbolic/ltlf.py',
           'tests/test_temporal_regimes.py','tests/test_ltlf.py','research/ntst_colearn/LTLF_SPECIFICATION_V1.md']
    p=dict(status='Exploratory fixed-vocabulary temporal transfer and readout co-learning',seeds=[1,2,3],
           sample_seed=20501004,probabilities=[.15,.15,.08,.5,.5],
           splits={'train':[4096,4,16],'validation':[1024,4,16],'test':[2048,4,16],'longer':[2048,24,32]},
           model=dict(width=64,heads=4,layers=2,ff=128),
           grammar='Literals: five atoms, their negations, true/false. H: up to two X/F/G wrappers around a literal. At most one binary and/or/implies/U with one literal operand and one H operand, optionally wrapped once by X/F/G. Also H alone. At most seven AST nodes. Generic catalog, no task AST injection.',
           search=dict(max_nodes=7,train_rows=1024,shortlist_per_task=64,
                       selection='Training weighted error shortlists 64 candidates per task; validation weighted error selects, then node count, train error, deterministic syntax order. Weights balance original target classes; correction fitting retains oracle-class weights.'),
           tntst='Only frozen teacher hard predictions on fresh train/validation supervise fitting and selection. Oracle labels are not supplied to TNTST fitting. Exact supplied Boolean channels are terminals.',
           direct_oracle='Same catalog/budgets using oracle train/validation labels. Also the explicit fresh-final-refit comparison; no co-learning history is involved.',
           tcolearn=dict(alive_counts=[64,32,8,2,0],updates_per_active_round=300,batch=128,lr=.01,
                        mechanism='Frozen teacher encoder, trainable linear readout initialized from teacher. Random pooled-feature channels permanently gated in a paired permutation. Fresh Adam with zero weight decay each round. Neural target y XOR retained logic. Fit correction to y XOR neural XOR retained logic, then append exact Boolean XOR. Final zero-neural handoff appends another correction; never replace the accumulated program with a fresh fit.',
                        control='masked_no_logic: identical initialization, masks, minibatch schedule and readout update budget; always train on y, no corrections. Final forced-off predictor is false.'),
           data='All new canonical forward/reverse trace pairs disjoint from every parent-teacher split and each other. Generate twice requested candidates per split, reject parent keys, keep earliest valid pairs. Teacher train/validation inputs are fresh; neither old nor new held-out scores select programs.',
           boundaries='Run stage loads parent data only to exclude semantic duplicates, then fits with fresh train/validation only. New held-out model outputs and formula evaluation occur after all selected programs/states are sealed.',
           semantics='Exact classical Boolean LTLf. XOR is encoded as not(iff(a,b)); only false identity and identical-operand cancellation simplify it. Completed traces and bidirectional frozen teacher encoder; no online-control claim.',
           scope='Restricted one-binary-operator catalog includes the benchmark target structures. This is small-grammar formula identification, not unrestricted LTLf discovery, learned atom invention, or attention-head retirement. TNTST uses teacher supervision; TCOlearn and oracle baseline use ground truth. Equal per-fit catalog budget is not equal total compute.',
           versions=dict(torch=torch.__version__,numpy=np.__version__),
           source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in names},
           assets_sha256={f.relative_to(out).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in inputs.iterdir()})
    for name in names:
        target=out/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,target)
    write(out/'protocol.json',p)
    (out/'protocol.sha256').write_text(hashlib.sha256((out/'protocol.json').read_bytes()).hexdigest())
    print('Prepared '+str(out),flush=True)


def check(out):
    p=json.loads((out/'protocol.json').read_text())
    assert hashlib.sha256((out/'protocol.json').read_bytes()).hexdigest()==(out/'protocol.sha256').read_text()
    for group,prefix in [('source_sha256','source'),('assets_sha256','')]:
        for name,digest in p[group].items():
            assert hashlib.sha256((out/prefix/name).read_bytes()).hexdigest()==digest
            if group=='source_sha256': assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
    return p


def fresh_data(out,p):
    excluded=set()
    with np.load(out/'inputs/parent_dataset.npz') as parent:
        for name in ('train','validation','test','longer'):
            x,lengths=parent[name+'_x'],parent[name+'_lengths']
            for i in range(0,len(x),2): excluded.add(trace_key(x[i,:lengths[i]]))
    candidates=dataset(p['sample_seed'],{s:[n*2,lo,hi] for s,(n,lo,hi) in p['splits'].items()},p['probabilities'])
    result={}
    for name,d in candidates.items():
        chosen=[]
        for i in range(0,len(d['x']),2):
            key=trace_key(d['x'][i,:d['lengths'][i]])
            if key not in excluded:
                excluded.add(key);chosen.extend([i,i+1])
            if len(chosen)==p['splits'][name][0]:break
        assert len(chosen)==p['splits'][name][0]
        result[name]={k:v[chosen] for k,v in d.items()}
    return result


def teacher(out,p,seed,device):
    saved=torch.load(out/f'inputs/teacher_{seed}.pt',map_location='cpu',weights_only=False)
    model=Teacher(positional=True,**p['model']).to(device)
    model.load_state_dict(saved['model']);model.eval()
    return model


@torch.no_grad()
def features(model,d,device):
    output=[]
    for i in range(0,len(d['x']),256):
        x=torch.tensor(d['x'][i:i+256],dtype=torch.float32,device=device)
        lengths=torch.tensor(d['lengths'][i:i+256],device=device)
        z=model.encode(x,lengths).sum(dim=1)/lengths[:,None]
        output.append(z)
    z=torch.cat(output)
    return z,(model.output(z)>0).cpu().numpy()


@torch.no_grad()
def neural(head,z):return (head(z)>0).cpu().numpy()


def train_head(head,z,target,config,seed,stage):
    rng=np.random.default_rng(seed*1000+stage)
    target=torch.tensor(target,dtype=torch.float32,device=z.device)
    count=target.sum(dim=0)
    pos_weight=(len(target)-count)/torch.clamp(count,min=1)
    loss_fn=torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer=torch.optim.Adam(head.parameters(),lr=config['lr'])
    for _ in range(config['updates_per_active_round']):
        index=torch.tensor(rng.integers(len(z),size=config['batch']),device=z.device)
        optimizer.zero_grad(set_to_none=True)
        loss=loss_fn(head(z[index]),target[index]);loss.backward();optimizer.step()


def colearn(out,p,seed,model,z,learning,programs,banks,device,use_logic):
    head=GatedReadout().to(device);head.linear.load_state_dict(model.output.state_dict())
    initial=state_hash(head.state_dict())
    order=np.random.default_rng(seed+3000).permutation(64)
    accumulated=[FALSE]*8
    logic={s:np.zeros_like(d['y']) for s,d in learning.items()}
    rows=[]
    variant='tcolearn' if use_logic else 'masked_no_logic'
    n=p['search']['train_rows']; saved_rounds=[]
    for stage,alive in enumerate(p['tcolearn']['alive_counts']):
        head.alive[torch.tensor(order[:64-alive],device=device)]=0
        if alive: train_head(head,z['train'],learning['train']['y']^logic['train'],p['tcolearn'],seed,stage)
        net={s:neural(head,z[s]) for s in learning}
        before={s:metrics(np.where(net[s]^logic[s],1.,-1.),learning[s]['y']) for s in learning}
        old=[f.to_data() for f in accumulated]
        if use_logic:
            target={s:learning[s]['y']^net[s]^logic[s] for s in learning}
            ids,diagnostics=fit(programs,banks['train'],banks['validation'],target['train'][:n],target['validation'],
                                weights(learning['train']['y'][:n]),weights(learning['validation']['y']),p['search']['shortlist_per_task'])
            corrections=[programs[i] for i in ids]
            accumulated=[xor(a,b) for a,b in zip(accumulated,corrections)]
            logic={s:predictions(accumulated,d['x'],d['lengths']) for s,d in learning.items()}
        else: corrections=[FALSE]*8;diagnostics=[]
        row=dict(stage=stage,alive=alive,before=before,
                 after={s:metrics(np.where(net[s]^logic[s],1.,-1.),learning[s]['y']) for s in learning},
                 previous=old,corrections=[f.to_data() for f in corrections],programs=[f.to_data() for f in accumulated],
                 nonfalse_corrections=sum(f!=FALSE for f in corrections),nodes=sum(size(f) for f in accumulated),search=diagnostics)
        snapshot=out/f'seed_{seed}_{variant}_round_{stage}.pt'
        save(snapshot,dict(head=head.state_dict(),stage=stage,alive=alive,order=order.tolist(),initial_hash=initial,
                           programs=row['programs'],previous=row['previous'],corrections=row['corrections']))
        rows.append(row);saved_rounds.append(snapshot.name)
        write(out/f'seed_{seed}_{variant}_progress.json',rows)
        print(json.dumps(dict(seed=seed,variant=variant,alive=alive,
              validation_before=before['validation']['balanced_error'],validation_after=row['after']['validation']['balanced_error'],
              corrections=row['nonfalse_corrections'],nodes=row['nodes'])),flush=True)
    return dict(initial_hash=initial,order=order.tolist(),rounds=rows,checkpoints=saved_rounds,
                programs=[f.to_data() for f in accumulated])


def run(out):
    p=check(out)
    if (out/'dataset.npz').exists():raise RuntimeError('Existing artifacts; use a fresh run directory. Round snapshots preserve interrupted work.')
    tick=time.perf_counter();device=setup()
    data=fresh_data(out,p)
    np.savez_compressed(out/'dataset.npz',**{f'{s}_{k}':v for s,d in data.items() for k,v in d.items()})
    (out/'dataset.sha256').write_text(hashlib.sha256((out/'dataset.npz').read_bytes()).hexdigest())
    learning={s:data[s] for s in ('train','validation')}
    programs=catalog(p['search']['max_nodes']);n=p['search']['train_rows']
    write(out/'catalog.json',[f.to_data() for f in programs])
    print('Building label-blind catalog: '+str(len(programs))+' formulas',flush=True)
    banks={s:bank(programs,d['x'][:n] if s=='train' else d['x'],d['lengths'][:n] if s=='train' else d['lengths']) for s,d in learning.items()}
    oracle_ids,oracle_diagnostics=fit(programs,banks['train'],banks['validation'],learning['train']['y'][:n],learning['validation']['y'],shortlist=p['search']['shortlist_per_task'])
    write(out/'direct_oracle.json',dict(programs=[programs[i].to_data() for i in oracle_ids],search=oracle_diagnostics))
    for seed in p['seeds']:
        model=teacher(out,p,seed,device)
        z={};teach={}
        for s,d in learning.items():z[s],teach[s]=features(model,d,device)
        ids,diagnostics=fit(programs,banks['train'],banks['validation'],teach['train'][:n],teach['validation'],shortlist=p['search']['shortlist_per_task'])
        write(out/f'seed_{seed}_tntst.json',dict(programs=[programs[i].to_data() for i in ids],search=diagnostics))
        np.savez_compressed(out/f'seed_{seed}_teacher_learning.npz',**teach)
        results={}
        for use_logic in (True,False):
            name='tcolearn' if use_logic else 'masked_no_logic'
            results[name]=colearn(out,p,seed,model,z,learning,programs,banks,device,use_logic)
            write(out/f'seed_{seed}_{name}.json',results[name])
        assert results['tcolearn']['initial_hash']==results['masked_no_logic']['initial_hash']
        assert results['tcolearn']['order']==results['masked_no_logic']['order']
    check(out)
    artifacts={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in out.iterdir() if f.is_file() and f.name not in ('selected_artifacts.json','completed.json')}
    write(out/'selected_artifacts.json',artifacts)
    write(out/'completed.json',dict(complete=True,seconds=time.perf_counter()-tick,device=device,catalog_size=len(programs),heldout_evaluated_at_seal=False))


def decode(values):return [Formula.from_data(v) for v in values]


def report(out):
    p=check(out);assert json.loads((out/'completed.json').read_text())['complete']
    for name,digest in json.loads((out/'selected_artifacts.json').read_text()).items():
        assert hashlib.sha256((out/name).read_bytes()).hexdigest()==digest
    data=fresh_data(out,p)
    with np.load(out/'dataset.npz') as saved:
        for s,d in data.items():
            for k,v in d.items():np.testing.assert_array_equal(v,saved[f'{s}_{k}'])
    device=setup();rows=[];trajectories=[];saved_predictions={};unique=set()
    direct=decode(json.loads((out/'direct_oracle.json').read_text())['programs'])
    for seed in p['seeds']:
        model=teacher(out,p,seed,device);z={};teach={}
        for s,d in data.items():z[s],teach[s]=features(model,d,device)
        with np.load(out/f'seed_{seed}_teacher_learning.npz') as saved:
            for s in ('train','validation'):np.testing.assert_array_equal(teach[s],saved[s])
        tntst=decode(json.loads((out/f'seed_{seed}_tntst.json').read_text())['programs'])
        co=json.loads((out/f'seed_{seed}_tcolearn.json').read_text())
        final=decode(co['programs'])
        for variant,fs in [('teacher',None),('tntst',tntst),('tcolearn_persistent',final),('direct_oracle_refit',direct)]:
            if fs:unique.update(fs)
            for s,d in data.items():
                pred=teach[s] if fs is None else predictions(fs,d['x'],d['lengths'])
                scores=metrics(np.where(pred,1.,-1.),d['y'])
                rows.append(dict(seed=seed,variant=variant,split=s,teacher_disagreement=float((pred!=teach[s]).mean()),
                                 nodes=None if fs is None else sum(size(f) for f in fs),**scores))
                saved_predictions[f'{seed}_{variant}_{s}']=pred
        initial=[]
        for variant in ('tcolearn','masked_no_logic'):
            record=json.loads((out/f'seed_{seed}_{variant}.json').read_text())
            initial.append(record['initial_hash']);prev=[FALSE]*8
            for stage,round_row in enumerate(record['rounds']):
                snapshot=torch.load(out/record['checkpoints'][stage],map_location='cpu',weights_only=False)
                head=GatedReadout().to(device);head.load_state_dict(snapshot['head'])
                expected=np.ones(64);expected[np.array(record['order'])[:64-round_row['alive']]]=0
                np.testing.assert_array_equal(head.alive.cpu().numpy(),expected)
                assert snapshot['initial_hash']==record['initial_hash']
                corrections=decode(round_row['corrections']);accumulated=decode(round_row['programs'])
                assert decode(round_row['previous'])==prev
                assert [xor(a,b) for a,b in zip(prev,corrections)]==accumulated
                for s,d in data.items():
                    net=neural(head,z[s]);logic=predictions(accumulated,d['x'],d['lengths'])
                    combined=metrics(np.where(net^logic,1.,-1.),d['y'])
                    if s in ('train','validation'):
                        assert combined['balanced_error']==round_row['after'][s]['balanced_error']
                    trajectories.append(dict(seed=seed,variant=variant,stage=stage,alive=round_row['alive'],split=s,
                                             neural_error=metrics(np.where(net,1.,-1.),d['y'])['balanced_error'],
                                             combined_error=combined['balanced_error'],nodes=round_row['nodes'],
                                             nonfalse_corrections=round_row['nonfalse_corrections']))
                prev=accumulated
            if variant=='tcolearn':assert prev==final
        assert initial[0]==initial[1]
    # An independent scalar evaluator checks every final formula on every held-out trace.
    reference_checks=0
    for s in ('test','longer'):
        d=data[s]
        traces=[ [dict(zip(ATOMS,map(bool,row))) for row in d['x'][i,:n]] for i,n in enumerate(d['lengths'])]
        for f in unique:
            fast=vector_truth(f,d['x'],d['lengths'])[0]
            slow=np.array([evaluate(f,t) for t in traces])
            np.testing.assert_array_equal(fast,slow);reference_checks+=len(traces)
    np.savez_compressed(out/'predictions.npz',**saved_predictions)
    means={}
    for variant in ('teacher','tntst','tcolearn_persistent','direct_oracle_refit'):
        for s in data:
            r=[row for row in rows if row['variant']==variant and row['split']==s]
            means[f'{variant}__{s}']={key:float(np.mean([v[key] for v in r])) for key in ('error','balanced_error','teacher_disagreement','order_pair_error')}
    summary=dict(audit=dict(passed=True,source_assets_seal_hashes=True,fresh_dataset_regenerated=True,
                           teacher_train_validation_replayed=True,persistent_xor_replayed=True,paired_masks_initialization=True,
                           final_scalar_reference_checks=reference_checks,unique_final_formulas=len(unique)),
                 rows=rows,trajectories=trajectories,means=means)
    write(out/'summary.json',summary)
    lines=['# TNTST and TCOlearn: first temporal pilot','',
           'Three frozen transformer teachers; a generic, restricted LTLf catalog over supplied Boolean atoms. '
           'Fresh semantic trace pairs are disjoint from every parent-teacher split. All figures below are means over seeds.', '',
           '| Regime | Split | Oracle balanced error | Teacher disagreement | Order-sensitive error |',
           '|---|---|---:|---:|---:|']
    for variant in ('teacher','tntst','tcolearn_persistent','direct_oracle_refit'):
        for s in ('test','longer'):
            m=means[f'{variant}__{s}']
            lines.append(f"| {variant} | {s} | {m['balanced_error']:.3%} | {m['teacher_disagreement']:.3%} | {m['order_pair_error']:.3%} |")
    lines+=['','Teacher disagreement is raw label disagreement, not balanced error. '
            'TNTST fits only teacher labels; TCOlearn and the direct-oracle baseline use ground truth. '
            'These are different supervision regimes, not a matched distillation leaderboard.','',
            '## Learned programs','']
    for seed in p['seeds']:
        lines += [f'### Seed {seed}','']
        for variant,file in [('TNTST',f'seed_{seed}_tntst.json'),('TCOlearn persistent',f'seed_{seed}_tcolearn.json')]:
            fs=decode(json.loads((out/file).read_text())['programs'])
            lines += [f'{variant}: {sum(size(f) for f in fs)} total AST nodes.','',
                      '```text']+[f'task_{j}: {text(f)}' for j,f in enumerate(fs)]+['```','']
    lines+=['## Scope and accounting','',
            'The candidate grammar is restricted to at most one binary operator with bounded temporal wrappers; '
            'it includes the benchmark target structures. Final accumulated XOR programs may exceed this per-correction grammar. '
            'This tests fixed-vocabulary program identification, not unrestricted LTLf discovery or neural predicate invention. '
            'TCOlearn freezes the encoder and retires pooled readout channels in counts 64/32/8/2/0. It does not remove attention heads. '
            'At zero channels the neural branch is exactly false. Every prior logical correction remains in the composed AST; '
            'direct_oracle_refit is a separately labeled fresh-fit control. Nodes are syntactic counts, not formal MDL or total acquisition cost.', '',
            'Each active round uses 300 readout updates. The masked no-logic control shares initialization, removal order and updates. '
            'All round states and training/validation corrections are saved. The report replays the accumulated XOR construction '
            'and computes held-out intermediate trajectories only after the run is sealed. '
            'Search evaluates the same catalog per fit, but co-learning performs more fits and thus uses more total search compute.', '',
            f"Independent scalar LTLf checks: {reference_checks:,}, covering all {len(unique)} unique final formulas on both held-out splits.", '',
            '[Protocol](protocol.json) | [Metrics, trajectories and audit](summary.json)']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(audit=summary['audit'],means=means),indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT)
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--report',action='store_true')
    args=parser.parse_args()
    with threadpool_limits(limits=4):
        if args.prepare:prepare(args.output)
        elif args.report:report(args.output)
        else:run(args.output)
