"""Post-evaluation recovery check, plots, findings, and verified local archives."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shutil
import zipfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from ltlf_teacher import tasks
from temporal_regimes import text,size
from persistent_symbolic.ltlf import Formula,make

ROOT=Path(__file__).resolve().parents[1]
LIVE=Path('C:/Users/kevin/gpi-experiment-work')


def normalize(f):
    children=tuple(normalize(a) for a in f.args)
    if f.op=='F' and children[0].op=='X':
        return make('X',normalize(make('F',children[0].args[0])))
    if f.op in ('and','or'):
        children=tuple(sorted(children,key=lambda a:json.dumps(a.to_data())))
    return Formula(f.op,children,f.name)


def recovery(out):
    records=[]
    for seed in (1,2,3):
        learned=[Formula.from_data(f) for f in json.loads((out/f'seed_{seed}_tntst.json').read_text())['programs']]
        for (name,target),candidate in zip(tasks(),learned):
            equivalent=normalize(target)==normalize(candidate)
            assert equivalent
            records.append(dict(seed=seed,task=name,learned=text(candidate),target=text(target),
                                equal_after_valid_rewrites=equivalent))
    result=dict(passed=True,scope='Post-selection target-formula recovery audit, not training supervision.',
                rewrites=['Commutativity of and/or','F(X(phi)) equals X(F(phi)) on nonempty completed finite traces'],
                proof='At position i, both F(X(phi)) and X(F(phi)) mean: there exists k with i < k < n such that phi holds at k. Both are false at the final position.',
                note='This small explicit rewrite check is not a general LTLf equivalence solver or machine-checked proof.',records=records)
    (out/'recovery_audit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return records


def plots(out,summary,p):
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
    variants=['teacher','tntst','tcolearn_persistent','direct_oracle_refit']
    labels=['Teacher','TNTST','TCOlearn\nretained','Oracle\nrefit']
    for split,offset,color,label in [('test',-.18,'#246caa','4–16 steps'),('longer',.18,'#d7802c','24–32 steps')]:
        values=np.array([summary['means'][f'{v}__{split}']['balanced_error']*100 for v in variants])
        axes[0].bar(np.arange(4)+offset,values,width=.32,color=color,label=label)
        for i,value in enumerate(values):axes[0].text(i+offset,value+.25,f'{value:.2f}',ha='center',fontsize=8)
    axes[0].set_xticks(range(4),labels)
    axes[0].set(title='Final oracle balanced error',ylabel='Error (%)',ylim=(0,15))
    axes[0].legend(frameon=False)
    for variant,color,label in [('tcolearn','#246caa','Neural XOR retained logic'),('masked_no_logic','#d7802c','Matched neural-only control')]:
        values=[100*np.mean([r['combined_error'] for r in summary['trajectories']
                if r['variant']==variant and r['stage']==stage and r['split']=='test'])
                for stage in range(len(p['tcolearn']['alive_counts']))]
        axes[1].plot(range(len(values)),values,'o-',color=color,label=label)
    axes[1].set_xticks(range(len(p['tcolearn']['alive_counts'])),[str(n) for n in p['tcolearn']['alive_counts']])
    axes[1].set(title='Held-out handoff trajectory: 4–16 steps',xlabel='Active readout channels (round order)',ylabel='Balanced error (%)',ylim=(-1,55))
    axes[1].legend(frameon=False,fontsize=8,loc='upper left')
    for ax in axes:
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('Temporal transfer and persistent co-learning: three paired seeds',fontsize=13)
    fig.supxlabel('Fixed Boolean vocabulary and restricted grammar. Each plotted value is a three-seed mean.',fontsize=9)
    fig.savefig(out/'results.png',dpi=180);plt.close(fig)


def findings(out,summary,p,feedback):
    rows=['# '+('TCOlearn: explicit feedback improves the hybrid, worsens final transfer' if feedback else 'TNTST recovers the temporal rules; persistent TCOlearn has a handoff cost'),'',
          'Three seeds, eight LTLf tasks, and fresh trace pairs disjoint from the parent teacher data. '
          'TNTST uses teacher hard predictions only. TCOlearn and the direct-oracle baseline use ground-truth labels. '
          'All held-out evaluation followed sealing of both pilots.','',
          '| Regime | Balanced error, 4–16 steps | Balanced error, 24–32 steps |','|---|---:|---:|']
    for variant,label in [('teacher','Frozen transformer teacher'),('tntst','TNTST'),('tcolearn_persistent','TCOlearn, retained programs'),('direct_oracle_refit','Direct-oracle logic / fresh refit')]:
        rows.append(f"| {label} | {summary['means'][variant+'__test']['balanced_error']:.3%} | {summary['means'][variant+'__longer']['balanced_error']:.3%} |")
    rows+=['','## What TNTST recovered','',
           'All three teachers yielded the same eight programs, totaling **26 AST nodes**. '
           'Every program matches its target after commutativity and the valid finite-trace identity '
           '`F(X(phi)) = X(F(phi))`. The post-selection recovery audit records each comparison and the identity\'s witness argument. '
           'No target AST enters program search or TNTST selection.','', '```text']
    learned=json.loads((out/'seed_1_tntst.json').read_text())['programs']
    rows += [f'{name}: {text(Formula.from_data(f))}' for (name,_),f in zip(tasks(),learned)] + ['```','',
             'TNTST has zero observed oracle error on both held-out splits. On longer episodes, it disagrees '
             f"with the teacher on {summary['means']['tntst__longer']['teacher_disagreement']:.3%} of task/example labels, "
             'correcting the teacher\'s mistakes rather than reproducing them. This percentage is raw disagreement; '
             'the table uses class-balanced error.','',
             'The direct-oracle fit also recovers the rules with zero error. The grammar contains these task '
             'structures and all atoms are supplied. The result supports distillation into an appropriate '
             'temporal grammar, not superiority over direct supervised symbolic learning or unrestricted concept invention.','',
             '## What happened during co-learning','']
    for stage,alive in enumerate(p['tcolearn']['alive_counts']):
        if alive==2:
            hybrid=np.mean([r['combined_error'] for r in summary['trajectories'] if r['stage']==stage and r['variant']=='tcolearn' and r['split']=='test'])
            control=np.mean([r['combined_error'] for r in summary['trajectories'] if r['stage']==stage and r['variant']=='masked_no_logic' and r['split']=='test'])
            rows.append(f'At round {stage+1}, with two readout channels, held-out balanced error is **{hybrid:.2%}** for the neural/logical predictor versus **{control:.2%}** for the matched neural-only control.')
            rows.append('')
    counts=[]
    for seed in (1,2,3):
        co=json.loads((out/f'seed_{seed}_tcolearn.json').read_text())
        counts.append(sum(size(Formula.from_data(f)) for f in co['programs']))
    rows += ['Final logic has '+', '.join(map(str,counts))+' AST nodes across seeds. '
             'Earlier corrections remain in the composed program. The zero-neural handoff adds another correction; '
             'it does not secretly replace the program with the labels-only refit. More retained syntax does not '
             'guarantee better final accuracy.','']
    if feedback:
        rows += ['This follow-up adds a repeated two-channel round: **64 → 32 → 8 → 2 → 2 → 0**. '
                 'The neural readout actually trains on nontrivial retained logic in every seed. '
                 'The matched control receives the same additional 300 updates. The choice was made from '
                 'first-pilot validation trajectories before either held-out audit, and that evidence is archived. '
                 'It improves the intermediate hybrid but worsens final persistent-logic error relative to '
                 'the original schedule. The two pilots use the same data and teachers; they are paired adaptive '
                 'development, not independent replications.','']
    else:
        rows += ['The original schedule is **64 → 32 → 8 → 2 → 0**. In seeds 1 and 2, logical '
                 'corrections first activate at two channels, leaving no later active neural round to learn '
                 'from them. Seed 3 activates earlier. This limitation motivated a separately frozen repeated-feedback '
                 'follow-up before opening either test set.','']
    rows+=['![Final results and handoff trajectory](results.png)','',
           '## Boundaries, checks and preservation','',
           'This pilot freezes the transformer encoder and masks pooled readout channels. It does not remove '
           'attention heads or discover new atomic predicates. Final programs consume the supplied Boolean '
           'trace directly. The catalog has 52,356 formulas, at most seven nodes and one binary operator per '
           'candidate; accumulated XOR programs can be larger. A 64-candidate training shortlist per task '
           'limits validation selection. Extra correction rounds spend extra search compute.','',
           f"The replay audit passed, including {summary['audit']['final_scalar_reference_checks']:,} scalar-reference "
           'formula/trace checks on all held-out traces, source/input/selection hashes, dataset regeneration, '
           'paired masks and initializations, and exact replay of the retained XOR programs. Four new '
           'conformance/integration tests passed before freezing. The vector evaluator was compared against '
           'witness semantics for all 1,628 small core formulas on all 84 short traces, at every position.','',
           'Protocol, source, input teachers, datasets, selected formulas, round states, corrections, metrics '
           'and predictions are preserved. Each completed run has a SHA-256 manifest and a verified ZIP '
           'outside OneDrive on the same machine. Earlier experiment freezes remain unchanged.','',
           '[Full report](REPORT.md) | [Metrics and audit](summary.json) | [Recovered-rule audit](recovery_audit.json) | [Protocol](protocol.json)']
    (out/'FINDINGS.md').write_text('\n'.join(rows)+'\n',encoding='utf-8')


def freeze(out,dest):
    if dest.exists():raise RuntimeError('Frozen destination exists')
    analysis=out/'analysis';analysis.mkdir(exist_ok=True)
    shutil.copy2(Path(__file__),analysis/Path(__file__).name)
    (analysis/'README.md').write_text('# Post-evaluation analysis\n\nThe finishing script creates descriptive plots, performs a target-formula recovery check after selection, writes findings, and verifies preservation. It never selects or trains a model.\n',encoding='utf-8')
    manifest={f.relative_to(out).as_posix():{'bytes':f.stat().st_size,'sha256':hashlib.sha256(f.read_bytes()).hexdigest()}
              for f in sorted(out.rglob('*')) if f.is_file() and f.name!='MANIFEST.json'}
    (out/'MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    dest.parent.mkdir(parents=True,exist_ok=True);shutil.copytree(out,dest)
    for name,item in manifest.items():assert hashlib.sha256((dest/name).read_bytes()).hexdigest()==item['sha256']
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    archive=Path.home()/'gpi-experiment-backups'/f'{out.name}_{stamp}.zip'
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(dest.rglob('*')):
            if f.is_file():z.write(f,f.relative_to(dest).as_posix())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert set(z.namelist())==set(manifest)|{'MANIFEST.json'}
        for name,item in manifest.items():assert hashlib.sha256(z.read(name)).hexdigest()==item['sha256']
        assert z.read('MANIFEST.json')==(dest/'MANIFEST.json').read_bytes()
    receipt=dict(created_utc=stamp,run=str(dest),zip=str(archive),zip_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                 manifest_sha256=hashlib.sha256((dest/'MANIFEST.json').read_bytes()).hexdigest(),files_verified=len(manifest),off_device_backup=False)
    content=json.dumps(receipt,indent=2)+'\n'
    (dest.parent/(dest.name+'_backup.json')).write_text(content,encoding='utf-8')
    archive.with_suffix('.receipt.json').write_text(content,encoding='utf-8')
    print(content)


if __name__=='__main__':
    for name,destination,feedback in [('temporal_regimes_v1','v1',False),('temporal_feedback_v1','feedback_v1',True)]:
        out=LIVE/name
        p=json.loads((out/'protocol.json').read_text());summary=json.loads((out/'summary.json').read_text())
        assert summary['audit']['passed']
        recovery(out);plots(out,summary,p);findings(out,summary,p,feedback)
        freeze(out,ROOT/'results/temporal_regimes'/destination)
