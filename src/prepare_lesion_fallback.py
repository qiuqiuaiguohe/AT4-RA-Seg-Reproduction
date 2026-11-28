import json
from pathlib import Path
import numpy as np, torch
from scipy import ndimage
from local_roi_control import load_case,resize
torch.set_num_threads(2)
root=Path(__file__).resolve().parent / 'cohort10'
out=root/'lesion_fallback_pending'
pending=set(json.loads((root/'lesion_fallback_partial.json').read_text())['pending'])
cases=sorted({name.rsplit('-L',1)[0] for name in pending})
if __name__ == '__main__':
    out.mkdir()
    (out/'.gitignore').write_text('inputs/\nresults/\n')
    windows={}
    for case in cases:
        ct,gt,_=load_case(root/'inputs',case)
        labels,n=ndimage.label(gt.numpy()>0)
        for i,box in enumerate(ndimage.find_objects(labels),1):
            if f"{case}-L{i}" not in pending:
                continue
            bounds=[]
            for x in box:
                start=max(0,min(128,(x.start+x.stop)//2-64))
                bounds.append([start,start+128])
            crop=tuple(slice(a,b) for a,b in bounds)
            label=torch.from_numpy(labels[crop]==i)
            mask=torch.zeros_like(gt)
            mask[box]=1
            name=f'{case}-L{i}'
            folder=out/'inputs'/name
            folder.mkdir(parents=True)
            for key,arr,mode in [('ct',ct[crop],'trilinear'),('seg',label,'nearest-exact'),('bbx',mask[crop],'nearest-exact')]:
                data=resize(arr,(256,)*3,mode)[None]
                torch.save(data.numpy() if key=='bbx' else data,folder/f'{name}_{key}.pt')
            windows[name]=bounds
    assert set(windows) == pending
    (out/'windows.json').write_text(json.dumps(windows,indent=2))