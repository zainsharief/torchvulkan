"""Force workgroup orders and LDS buffering on ragged M/N/K against CPU."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
import pytest

CODE = r'''
import json,torch,torchvulkan
from pathlib import Path
g=torch.Generator().manual_seed(971)
a=torch.randint(-128,128,(769,257),dtype=torch.int8,generator=g)
b=torch.randint(-128,128,(519,257),dtype=torch.int8,generator=g).t()
y=torch._int_mm(a.to('vulkan'),b.to('vulkan')).cpu()
# An independent INT32 reference also covers full-range INT8 and ragged K.
records=[line.split() for p in Path('.').glob('tuning*.txt') for line in p.read_text().splitlines() if line.strip()]
try:
    torch.testing.assert_close(y,a.int() @ b.int(),rtol=0,atol=0)
except AssertionError:
    import sys
    print('INT8 tuning records: '+json.dumps(records),file=sys.stderr)
    raise
print(json.dumps(records))
'''

def run(directory):
    env=dict(os.environ,TORCHVULKAN_CACHE_DIR=str(directory))
    r=subprocess.run([sys.executable,'-c',CODE],cwd=directory,env=env,capture_output=True,text=True,timeout=180)
    assert r.returncode==0,r.stderr
    return json.loads(r.stdout)

def test_forced_workgroup_orders(tmp_path):
    if os.environ.get('TORCHVULKAN_EMULATE')=='1':pytest.skip('cooperative INT8 only')
    seed=tmp_path/'seed';seed.mkdir()
    records=run(seed)
    if not records:pytest.skip('no cooperative INT8 tuning on this device')
    record=records[-1]
    assert len(record[2:-1])==12,record
    config=list(map(int,record[2:-1]))
    # One subgroup, one fragment each way yields many rows and a partial final
    # M-group for both group sizes. Keep the driver's supported shape/subgroup.
    config[1:7]=[1,1,1,1,64,1]
    config[8:10]=[0,1]
    for group in [1,4,8]:
        for stages in [2,1]:
            target=tmp_path/f'{group}-{stages}';shutil.copytree(seed,target)
            config[10:12]=[group,stages]
            path=next(target.glob('tuning*.txt'))
            path.write_text(' '.join(record[:2]+list(map(str,config))+['ns=1'])+'\n')
            final=run(target)
            assert list(map(int,final[-1][2:-1]))==config,final
