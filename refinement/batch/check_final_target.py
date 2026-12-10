"""Exercise admission against final validated rows with out-of-order batches."""
import random
from run_production import final_row_room

assert final_row_room(69000,[500,500])==0
assert final_row_room(69999,[])==1
try:final_row_room(69999,[2]);raise RuntimeError('Potential overshoot must be rejected')
except AssertionError:pass

for seed in range(20):
    rng=random.Random(seed);done=0;pending=[];admitted=0;target=70000
    for iteration in range(10000):
        room=final_row_room(done,pending,target)
        if room and len(pending)<8:
            count=min(1024,room);pending.append(count);admitted+=count
        assert done+sum(pending)<=target
        if pending:
            count=pending.pop(rng.randrange(len(pending)))
            accepted=sum(rng.random()>=0.025 for _ in range(count))
            done+=accepted
        if done==target and not pending:break
    assert done==target and admitted>=target
print('PASS:70K validated-row target, in-flight worst-case coverage, out-of-order completion, failed-row backfill and exact small tail')
