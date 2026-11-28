import sys,json
from pathlib import Path
import numpy as np, torch
from scipy import ndimage
from local_roi_control import load_case,resize
torch.set_num_threads(2)
root=Path(__file__).resolve().parent / 'cohort10'
out=root/'lesion_pilot'
cases=['R01-015','R01-029']
if len(sys.argv)==1:
    out.mkdir()
    (out/'.gitignore').write_text('inputs/\nresults/\n')
    windows={}
    for case in cases:
        ct,gt,_=load_case(root/'inputs',case)
        labels,n=ndimage.label(gt.numpy()>0)
        for i,box in enumerate(ndimage.find_objects(labels),1):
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
    (out/'windows.json').write_text(json.dumps(windows,indent=2))
else:
    windows=json.loads((out/'windows.json').read_text())
    rows=[]
    for case in cases:
        _,gt,_=load_case(root/'inputs',case)
        g=gt.numpy()>0
        pred=np.zeros_like(g)
        clipped=np.zeros_like(g)
        labels,_=ndimage.label(g)
        for i,box in enumerate(ndimage.find_objects(labels),1):
            name=f'{case}-L{i}'
            bounds=windows[name]
            crop=tuple(slice(a,b) for a,b in bounds)
            q=torch.from_numpy(np.load(out/'results'/name/'prob.npy',allow_pickle=False))
            local=resize(q,(128,)*3,'trilinear').numpy()>=.5
            pred[crop]|=local
            pad=tuple(slice(max(0,x.start-4),min(256,x.stop+4)) for x in box)
            p=np.zeros_like(g)
            p[crop]=local
            clipped[pad]|=p[pad]
        for tag,p in [('raw',pred),('box_margin_4',clipped)]:
            tp,n,k=int((p&g).sum()),int(p.sum()),int(g.sum())
            rows.append(dict(case=case,mode=tag,pred=n,tp=tp,dice=2*tp/(n+k),iou=tp/(n+k-tp),precision=tp/n if n else 0,recall=tp/k))
    (out/'metrics.json').write_text(json.dumps(rows,indent=2))
    print(json.dumps(rows,indent=2))
