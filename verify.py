"""Offline verification entry point for the supplementary material."""
from pathlib import Path
import subprocess, sys, hashlib, os
assert __debug__
root=Path(__file__).resolve().parent
os.chdir(root)
for line in Path('SHA256SUMS').read_text().splitlines():
 digest,rel=line.split('  ',1)
 assert hashlib.sha256(Path(rel).read_bytes()).hexdigest()==digest,rel
print('Bundle checksums verified',flush=True)
cache=root/'build'
cache.mkdir(exist_ok=True)
env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',TMPDIR=str(cache),
         MPLCONFIGDIR=str(cache/'mpl'),XDG_CACHE_HOME=str(cache),
         VECLIB_MAXIMUM_THREADS='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
for name in ('inverse','roots','screen','completion_check','kernels','physics','moment','audit','figures'):
 print('Running',name,flush=True)
 subprocess.run([sys.executable,'-B',name+'.py'],check=True,env=env)
assert len(list(Path('figures').glob('*.pdf')))==4
print('PASS. See figures/ for the four regenerated plots.')
