"""Select precisely the original retain sampler's draws; never reuse another model's answers."""
import json,random,hashlib
from pathlib import Path
SEED_XOR=0x52455441494E

def sampled_pool_indices(pool_size, seeds=(0,), draws=1600):
    needed = set()
    for s in seeds:
        rng = random.Random(int(s) ^ SEED_XOR)
        needed.update(rng.randrange(pool_size) for _ in range(draws))
    return sorted(needed)

def plan(pool, output, seed=0, updates=200, batch_size=8):
    rows=[json.loads(l) for l in Path(pool).open() if l.strip()]
    rng=random.Random(seed^SEED_XOR);indices=[rng.randrange(len(rows)) for _ in range(updates*batch_size)]
    selected=[]
    for index in sorted(set(indices)):
        r=rows[index]
        selected.append({k:v for k,v in r.items() if k in ['id','source','source_revision','source_dataset','domain']}|dict(
            messages=[dict(role=m['role'],content='' if m['role']=='assistant' else m['content']) for m in r['messages']],
            sampling_pool_size=len(rows),sampling_pool_index=index))
    out=Path(output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected))
    record=dict(seed=seed,updates=updates,batch_size=batch_size,total_draws=len(indices),unique_prompts=len(selected),pool_size=len(rows),pool_source=str(pool),draw_indices=indices,requests_sha256=hashlib.sha256(out.read_bytes()).hexdigest())
    out.with_suffix('.plan.json').write_text(json.dumps(record,indent=2)+'\n');return record

if __name__ == '__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--pool',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,default=0);p.add_argument('--updates',type=int,default=200);p.add_argument('--batch-size',type=int,default=8);a=p.parse_args();r=plan(a.pool,a.output,a.seed,a.updates,a.batch_size);print({k:r[k] for k in ['total_draws','unique_prompts','pool_size']})
