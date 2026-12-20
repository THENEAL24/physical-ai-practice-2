"""Resume an interrupted full-budget PPO run from a saved 5.5.2 checkpoint.

This is a recovery path, not bit-for-bit replay: the checkpoint contains the
actor, critic, optimizer, and last update, but not the simulator or RNG state.
The archived prefix is preserved. Continue at checkpoint iteration + 1 and
report the segment boundary explicitly. Never run this concurrently with
an active training process.
"""
import argparse
import csv
import json
from pathlib import Path
import re
import shutil

import experiment as engine
from quick import parse_curve


def patch_resume(source):
    marker = '        runner.load(args.resume, map_location=device)'
    source = engine.replace_once(source, marker, marker + '''
        # RSL-RL 5.5.2 restores the last COMPLETED iteration.
        runner.current_learning_iteration += 1
        assert 0 < runner.current_learning_iteration < args.max_iters
        print(f"Продолжение с итерации {runner.current_learning_iteration}")''')
    return engine.replace_once(source, 'num_learning_iterations=args.max_iters,',
                               'num_learning_iterations=args.max_iters - runner.current_learning_iteration,')


def truncate_log(text, cutoff):
    """Omit uncommitted iterations after the archived model, preserve actual prefix."""
    for match in re.finditer(r'Learning iteration (\d+)/\d+', text):
        if int(match[1]) > cutoff:
            return text[:text.rfind('\n', 0, match.start())+1]
    return text


def read_event_curve(folder):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    ev = EventAccumulator(str(folder), size_guidance={'scalars':0}).Reload()
    tags = [s for s in ev.Tags()['scalars'] if s.lower() == 'train/mean_reward']
    if len(tags) != 1:
        raise ValueError(f'{folder}: missing reward curve')
    return [(v.step, v.value) for v in ev.Scalars(tags[0])]


def evaluate_resumed(name, meta):
    """Retry evaluation without touching resumed PPO weights if training has finished."""
    change, n = engine.PLAN[name]
    work, results = engine.WORK, engine.RESULTS
    folder, out = work/'logs'/name, results/name
    final_model = engine.final_checkpoint(folder,n)
    config = json.loads((folder/'config.json').read_text())
    scales = json.loads((folder/'scales.json').read_text())
    with (out/'curve.csv').open() as f:
        pairs = [(int(r['iteration']),float(r['mean_reward'])) for r in csv.DictReader(f)]
    assert pairs and pairs[-1][0]==n-1
    engine.checkout()
    infer_code = work/'inference.py'
    infer_code.write_text(engine.inference_code(infer_code.read_text()))
    infer=['python3','inference.py','--checkpoint',str(final_model.relative_to(work)),'--episodes','10']
    eps=engine.parse_eval(engine.run_logged(infer,work/f'{name}.eval.log'))
    cmd0 = ['python3','train.py']+(['--max_iters',str(n)] if n!=1001 else [])+['--exp_name',name]
    row=dict(**meta,name=name,source=engine.REV,command=' '.join(cmd0),infer=' '.join(infer),
             checkpoint=final_model.name,scales=scales,learning_rate=config['algorithm']['learning_rate'],
             mean_reward=pairs[-1][1],episodes=eps)
    (out/'data.tmp').write_text(json.dumps(row,ensure_ascii=False,indent=2,allow_nan=False))
    (out/'data.tmp').replace(out/'data.json')
    print(name,row['mean_reward'],sum(e['success'] for e in eps),'/10')
    engine.write_report(results)


def resume(name):
    change, n = engine.PLAN[name]
    work, results = engine.WORK, engine.RESULTS
    folder, out = work/'logs'/name, results/name
    if (out/'data.json').exists():
        raise ValueError('Completed experiment must not be resumed')
    if (folder/'finished.json').exists():
        meta = json.loads((folder/'finished.json').read_text())
        if 'resumed_from' in meta and (out/'curve.csv').exists():
            return evaluate_resumed(name,meta)
        raise ValueError('Use the normal evaluation path for completed training')
    weights = sorted((p for p in folder.glob('model_*.pt') if p.stem[6:].isdigit()),
                     key=lambda p:int(p.stem[6:]))
    if not weights:
        raise ValueError('No saved model')
    checkpoint = weights[-1]
    cutoff = int(checkpoint.stem[6:])
    if cutoff >= n-1:
        raise ValueError('Training already complete; use the normal evaluation path')
    config = json.loads((folder/'config.json').read_text())
    scales = json.loads((folder/'scales.json').read_text())
    expected = dict(box_target=8., gripper_box=4., no_floor_collision=.25, robot_target_qpos=.3)
    if change:
        key, value=change.split(' = ')
        expected[key.split('.')[-1]]=float(value)
    assert scales == expected and config['seed']==1 and config['max_iterations']==n
    assert config['num_steps_per_env']==40 and config['algorithm']['learning_rate']==.001
    original_log = (work/f'{name}.log').read_text()
    prefix_log = truncate_log(original_log, cutoff)
    logged = parse_curve(prefix_log)
    prefix = dict((i,v) for i,v in read_event_curve(folder) if i<=cutoff)
    if cutoff not in prefix or cutoff not in logged:
        raise ValueError('Checkpoint update missing from archived scalar or log')
    if (folder/'resume_history').exists():
        raise ValueError('Multiple interruptions require preserving earlier recovery metadata')
    hist = folder/'resume_history'
    hist.mkdir()
    (hist/'original.log').write_text(original_log)
    for p in folder.glob('events.out.tfevents.*'):
        p.rename(hist/p.name)
    engine.checkout()
    original=(work/'train.py').read_text()
    (work/'train_resume.py').write_text(patch_resume(engine.train_code(original,change)))
    cmd = ['python3','train_resume.py','--max_iters',str(n),'--exp_name',name,
           '--resume',str(checkpoint.relative_to(work))]
    resume_log = work/f'{name}.resume.log'
    text = engine.run_logged(cmd,resume_log)
    assert f'Продолжение с итерации {cutoff+1}' in text
    elapsed = int(re.search(r'Обучение завершено за (\d+) с',text)[1])
    # The prefix elapsed value is the RSL-RL log's rounded cumulative time.
    seconds = logged[cutoff][1] + elapsed
    suffix = read_event_curve(folder)
    assert suffix and suffix[0][0]>cutoff and suffix[-1][0]==n-1
    pairs = sorted(prefix.items())+suffix
    final_model = engine.final_checkpoint(folder,n)
    assert json.loads((folder/'config.json').read_text()) == config
    assert json.loads((folder/'scales.json').read_text()) == scales
    meta = dict(change=change,iterations=n,seconds=seconds,
                resumed_from=cutoff,resume_command=' '.join(cmd),
                prefix_seconds=logged[cutoff][1],resume_seconds=elapsed,
                resume_note='Actor, critic, optimizer restored; environment and RNG reinitialized.')
    # Keep both real segment logs. No synthetic elapsed-time or reward rows.
    (work/f'{name}.log').write_text(prefix_log+'\n'+text)
    out.mkdir(exist_ok=True,parents=True)
    with (out/'curve.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n');writer.writerow(['iteration','mean_reward']);writer.writerows(pairs)
    shutil.copyfile(folder/'config.json',out/'ppo.json')
    (folder/'finished.json').write_text(json.dumps(meta,ensure_ascii=False))
    return evaluate_resumed(name,meta)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only',required=True,choices=engine.PLAN)
    args=parser.parse_args();resume(args.only)
