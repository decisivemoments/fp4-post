"""Audit gains by reference class and run counterexamples with known labels."""
import json
from score import root, custom_accuracy_reward, labels, names

for size in ['1.7','0.6']:
    groups=json.loads((root/f'{size}.json').read_text())
    for boolean in (True,False):
        gg=[g for g in groups if (g[0]['gold'] in ('True','False','Yes','No'))==boolean]
        print(size,'bool' if boolean else 'other',len(gg),
              [(sum(sum(r['scores'][i] for r in g) for g in gg),
                sum(0<sum(r['scores'][i] for r in g)<8 for g in gg)) for i in range(3)])
    for i in (1,2):
        diffs=flips=adds=lost=0
        for g in groups:
            def sign(col):
                hits=sum(r['scores'][col] for r in g)
                return [0 if hits in (0,8) else (1 if r['scores'][col] else -1) for r in g]
            a,b=sign(0),sign(i)
            diffs+=a!=b
            flips+=sum(x*y<0 for x,y in zip(a,b))
            adds+=sum(not x and bool(y) for x,y in zip(a,b))
            lost+=sum(bool(x) and not y for x,y in zip(a,b))
        print(size,names[i],'changed_groups flips newly_active lost',diffs,flips,adds,lost)
for x,y in [('Yes','No'),('No','Yes'),('True','False'),('False','True'),('3','4'),(r'\frac{1}{2}',r'\frac{1}{3}')]:
    for ans in [x,y]:
        out=[[dict(role='assistant',content=labels(ans)[2])]]*3
        print(x,ans,custom_accuracy_reward(out,labels(x)))
