import subprocess
import sys
from pathlib import Path
from .io import read,write,freeze,lock,digest,verify_run


def worker(cfg,root,stage,arguments):
    label='initialize' if '--initialize' in arguments else 'worker-'+str(len(list(root.glob('worker-*.log'))))
    with (root/(label+'.log')).open('a') as log:
        subprocess.run([sys.executable,'-m','repairlab.backends.worker','--config',cfg['_config_file'],
                        '--run',str(root),'--stage',stage,*arguments],check=True,stdout=log,stderr=subprocess.STDOUT)


def initialize(cfg,root,stage):
    from .provenance import verify_checkpoint
    record=verify_run(root,cfg)
    if not (root/'latest.json').exists():worker(cfg,root,stage,['--initialize'])
    meta=read(root/'latest.json');verify_checkpoint(meta,record['provenance'])
    return meta


def baseline(cfg,root):
    from .evaluation.run import evaluate
    initial=read(root/'initial.json')
    return evaluate(cfg,initial,root/'evaluation'/'initial',k=1)
