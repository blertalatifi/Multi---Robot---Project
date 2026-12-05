"""Optional shared-policy Double DQN fine-tuning; original checkpoint untouched."""
import argparse, copy, csv, io, json, random
from collections import deque
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import simulation as sim

ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT / 'madqn_final_model.pth'
CANDIDATE = ROOT / 'madqn_optimized_model.pth'
HISTORY = ROOT / 'madqn_training_history.json'
BUDGET = 110
NAMES = tuple(sim.robots)
HOLDOUT = (((0,2),(0,7),(9,2)), ((2,0),(2,9),(7,0)), ((0,3),(1,9),(9,3)), ((3,0),(0,6),(6,0)))

def make_env(positions=None):
    starts = sim.robots.copy() if positions is None else dict(zip(NAMES,positions))
    return sim.ProgressRewardEnvironment(sim.warehouse.copy(), starts, copy.deepcopy(sim.task_assignments), max_steps=BUDGET)

def q_values(model, states):
    return model(torch.as_tensor(np.stack([states[n] for n in NAMES]),dtype=torch.float32))

def evaluate(model, positions=None):
    env=make_env(positions); states=env.reset(); reward=conflicts=blocked=0
    model.eval()
    with torch.inference_mode():
        for step in range(1,BUDGET+1):
            before=env.env.positions.copy(); active=[n for n in NAMES if not env.env.completed[n]]
            actions=dict(zip(NAMES,q_values(model,states).argmax(1).tolist()))
            states,rewards,done,truncated=env.step(actions)
            reward+=sum(rewards.values()); conflicts+=sim.collision_count(before,env.env.positions)
            blocked+=sum(actions[n]!=4 and before[n]==env.env.positions[n] for n in active)
            if done or truncated: break
    return {'Deliveries':sum(env.env.completed.values()),'Tasks':len(NAMES),'Steps':step,'Reward':round(float(reward),2),'Observed conflicts':conflicts,'Blocked move attempts':blocked}

def compare(original_path=ORIGINAL,candidate_path=CANDIDATE):
    rows=[]
    for label,path in [('Original MADQN',original_path),('Fine-tuned MADQN',candidate_path)]:
        model=sim.load_saved_model(path)
        for name,starts in [('Original layout',None)]+[(f'Holdout {i}',p) for i,p in enumerate(HOLDOUT,1)]:
            rows.append({'Policy':label,'Scenario':name,**evaluate(model,starts)})
    return rows

def csv_results(rows):
    out=io.StringIO(); w=csv.DictWriter(out,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows); return out.getvalue()

def train(episodes=300,seed=42,original_path=ORIGINAL,candidate_path=CANDIDATE,history_path=HISTORY):
    original_path,candidate_path,history_path=map(Path,(original_path,candidate_path,history_path))
    if len({p.resolve() for p in (original_path,candidate_path,history_path)})!=3: raise ValueError('Paths must be distinct.')
    if episodes<1: raise ValueError('Episodes must be positive.')
    torch.manual_seed(seed); torch.set_num_threads(1); rng=random.Random(seed)
    model=sim.load_saved_model(original_path); target=copy.deepcopy(model).eval()
    opt=torch.optim.Adam(model.parameters(),lr=.0003); replay=deque(maxlen=30000)
    history=[]; best=None; best_state=None; selected=None; ticks=updates=0; env=make_env()
    # Fixed original training layout; holdouts never used to select weights.
    for ep in range(1,episodes+1):
        states=env.reset(); total=0; losses=[]; epsilon=max(.06,.5*.987**(ep-1)); model.train()
        for _ in range(BUDGET):
            with torch.no_grad(): q=q_values(model,states)
            active=[n for n in NAMES if not env.env.completed[n]]
            actions={n:(rng.randrange(5) if rng.random()<epsilon else int(q[i].argmax())) if n in active else 4 for i,n in enumerate(NAMES)}
            nxt,rewards,done,truncated=env.step(actions); total+=sum(rewards.values())
            for n in active: replay.append((states[n],actions[n],rewards[n],nxt[n],bool(env.env.completed[n] or done or truncated)))
            states=nxt; ticks+=1
            if len(replay)>=64 and ticks%4==0:
                s,a,r,ns,d=zip(*rng.sample(replay,64)); s,ns=(torch.as_tensor(np.stack(x),dtype=torch.float32) for x in (s,ns)); a=torch.tensor(a,dtype=torch.long); r=torch.tensor(r,dtype=torch.float32); d=torch.tensor(d,dtype=torch.float32)
                with torch.no_grad(): y=r+.99*(1-d)*target(ns).gather(1,model(ns).argmax(1,keepdim=True)).squeeze(1)
                loss=F.smooth_l1_loss(model(s).gather(1,a[:,None]).squeeze(1),y)
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),10); opt.step(); losses.append(float(loss.detach())); updates+=1
                if updates%100==0: target.load_state_dict(model.state_dict())
            if done or truncated: break
        row={'Episode':ep,'Training reward':float(total),'Training deliveries':sum(env.env.completed.values()),'Epsilon':epsilon,'Mean loss':float(np.mean(losses)) if losses else None}
        if ep%10==0 or ep==episodes:
            ev=evaluate(model); row.update({'Greedy deliveries':ev['Deliveries'],'Greedy steps':ev['Steps']}); score=(ev['Deliveries'],-ev['Steps'],ev['Reward'])
            if best is None or score>best: best=score; best_state=copy.deepcopy(model.state_dict()); selected=ep
            print(f'Episode {ep}: greedy {ev}',flush=True)
        history.append(row)
    torch.save(best_state,candidate_path)
    history_path.write_text(json.dumps({'seed':seed,'episodes':episodes,'selected_episode':selected,'step_budget':BUDGET,'training_layout':'original fixed starts/tasks/map','history':history},indent=2),encoding='utf-8')
    return compare(original_path,candidate_path)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--train',action='store_true'); p.add_argument('--episodes',type=int,default=300); p.add_argument('--seed',type=int,default=42); a=p.parse_args()
    print(json.dumps(train(a.episodes,a.seed) if a.train else compare(),indent=2))
