"""Independent exact subset-partition DP verifies synthetic optimum certificates."""

from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from b05_reflection.matrix_input import MatrixInput
from b05_reflection.scheduling import greedy_assignment


def independent_value(document,assignment):
    result=Fraction(0)
    for j,value in enumerate(document['v']):
        failure=Fraction(1)
        for i,target in enumerate(assignment):
            if target==j+1:failure*=1-Fraction(str(document['P'][i][j]))
        result+=Fraction(str(value))*(1-failure)
    return result


def subset_partition_optimum(document):
    n,m=len(document['P']),len(document['v']);full=(1<<n)-1
    values=[]
    for j in range(m):
        target=[]
        for mask in range(1<<n):
            failure=Fraction(1)
            for i in range(n):
                if mask&(1<<i):failure*=1-Fraction(str(document['P'][i][j]))
            target.append(Fraction(str(document['v'][j]))*(1-failure))
        values.append(target)
    dp={0:Fraction(0)}
    for target in values:
        next_dp={}
        for used,score in dp.items():
            remaining=full^used;subset=remaining
            while True:
                key=used|subset;candidate=score+target[subset]
                if key not in next_dp or candidate>next_dp[key]:next_dp[key]=candidate
                if subset==0:break
                subset=(subset-1)&remaining
        dp=next_dp
    return dp[full]


def verify(dataset,*,write=True):
    load=lambda p:json.loads(p.read_text(encoding='utf-8'))
    metadata=load(dataset/'manifest.json');prototypes={p['id']:p for p in load(dataset/'prototype_certificates.json')}
    maxima={}
    for name,prototype in prototypes.items():
        document={k:prototype[k] for k in ('P','v')}
        maxima[name]=subset_partition_optimum(document)
        assert maxima[name]==Fraction(*prototype['optimum']['fraction'])
        assert independent_value(document,prototype['optimum']['witness'])==maxima[name]
    checks=[]
    for row in metadata['cases']:
        name=row['file'];path=dataset/'inputs'/name;document=load(path);certificate=load(dataset/'certificates'/name)
        assert hashlib.sha256(path.read_bytes()).hexdigest()==row['input_sha256']==certificate['input_sha256']
        assert set(document)=={'P','v'}
        prototype=prototypes[row['family']];copies=row['copies'];n=len(prototype['P']);m=len(prototype['v'])
        assert len(document['P'])==n*copies and document['v']==prototype['v']*copies
        for i,values in enumerate(document['P']):
            assert len(values)==m*copies
            assert all(p==prototype['P'][i%n][j%m] if i//n==j//m else p==0 for j,p in enumerate(values))
        assert all(v>0 for v in document['v']) and all(any(p>0 for p in values) and all(0<=p<1 for p in values) for values in document['P'])
        exact=maxima[row['family']]*copies
        assert exact==Fraction(certificate['exact_optimum'])==Fraction(*certificate['exact_optimum_fraction'])
        assert independent_value(document,certificate['attainable_witness']['results'])==exact
        baseline=load(dataset/'baselines'/name)
        assert baseline=={'results':greedy_assignment(MatrixInput.from_json(json.dumps(document)),'regret_desc')}
        value=independent_value(document,baseline['results'])
        assert value==Fraction(certificate['greedy_value']) and value<exact
        checks.append({'file':name,'passed':True,'exact_optimum_fraction':[exact.numerator,exact.denominator],
            'greedy_fraction_of_optimum':float(value/exact)})
    result={'passed':True,'cases':checks,'method':'Independent exact subset-partition dynamic programming on each prototype, witness scoring by target-product formula, and explicit block-separability checks. No LLM or heuristic upper bound.',
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if write:(dataset/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return result


if __name__=='__main__':
    value=verify((ROOT/sys.argv[1]).resolve());print(json.dumps(value,ensure_ascii=False,indent=2))
