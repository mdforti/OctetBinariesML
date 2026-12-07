"""Dataset-specific adapter for the adopted fixed-three reference."""
from pathlib import Path
import runpy,sys
if __name__=='__main__':
    code=Path(__file__).resolve().parents[2]/'code'
    sys.path.insert(0,str(code));sys.argv.append('--reference')
    runpy.run_path(str(code/'refit_ensemble.py'),run_name='__main__')
