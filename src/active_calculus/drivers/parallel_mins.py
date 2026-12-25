from landscape import *
from objective_margins import calculate
z=W/'cstage';rows=[r for r in json.loads((z/'f1_final.json').read_bytes())['rows'] if r['dataset']=='AeBAD']
def solve_cell(row):
 dest=z/'ae_min_cells'/('%s_%s_%s.json'%(row['a'].replace('/','-'),row['b'].replace('/','-'),row['scope']))
 dest.parent.mkdir(exist_ok=True)
 if dest.exists():return
 data=dataset('AeBAD','canonical');v=calculate(row,data,ctypes.CDLL(str(z/'oracle.so')),600,ctypes.CDLL(str(z/'signcell.so')))
 dest.write_text(json.dumps(dict(a=row['a'],b=row['b'],scope=row['scope'],minimum=v)))
if __name__=='__main__':
 with ProcessPoolExecutor(18) as p:list(p.map(solve_cell,rows))
