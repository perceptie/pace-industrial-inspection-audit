from runtime import *
import time
from verify import verify

if __name__=='__main__':
    required=['causal/exp10_causal_retrain_canonical.json','causal/exp10_causal_retrain_expanded.json',
              'forensics/exp_b_multimetric_distortion.json','canonical/exp2b_cross_release_contamination.json',
              'scenario_asset_forensics.json','panels/expanded/exp2a_per_view_predictions.jsonl.gz']
    while not all((OUT/name).is_file() for name in required):
        time.sleep(30)
    dump(OUT/'validation.json',verify())
    subprocess.run([sys.executable,str(OUT/'code'/'integrity.py')],check=True)
