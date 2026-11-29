import os,sys,time,json,subprocess
from pathlib import Path
run=Path(__file__).resolve().parent
root=run.parent.parent
status=run/'queue-status.json'
def save(phase,**extra):
    temp=run/'queue-status.tmp'
    temp.write_text(json.dumps(dict(phase=phase,time=time.time(),**extra),indent=2)+'\n')
    temp.replace(status)
try:
    while True:
        try:
            cmd=Path('/proc/23734/cmdline').read_bytes()
            active=b'deeplob-v6-weighted-mse-full-e1-cuda-20261106/train.py' in cmd
        except FileNotFoundError: active=False
        if not active: break
        save('waiting_for_deeplob',pid=23734)
        time.sleep(15)
    available=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
    if available < 5*1024**3: raise RuntimeError('Less than 5 GiB RAM available; run not started')
    env=os.environ.copy()
    env.update(PYTHONPATH=str(run/'source_snapshot'),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    save('starting',available_ram_bytes=available)
    with (run/'run.log').open('xb') as log:
        child=subprocess.Popen(['nice','-n','10',sys.executable,'-u',str(run/'run.py')],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
        save('running',pid=child.pid)
        code=child.wait()
    (run/'exit-code.txt').write_text(str(code)+'\n')
    save('complete' if code==0 else 'failed',exit_code=code)
except BaseException as e:
    save('failed',error=repr(e))
    raise
