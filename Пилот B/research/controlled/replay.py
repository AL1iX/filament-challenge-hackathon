"""Repeat one fixed scene per design cell, including duplicate center controls."""
from pilot import scene,models,detect,read,HERE,np
from collections import defaultdict

def main():
    nets,_=models([0,5,10])
    records=read(HERE/'scenes.csv')
    ps=defaultdict(list)
    for r in read(HERE/'peaks.csv'):
        ps[int(r['scene']),r['mode'],int(r['m']),int(r['h'])].append([float(r[k]) for k in ('x','y','score')])
    for i in range(9):
        r=records[i]
        windows,keys,gt,_,desc=scene(i,int(r['n']),int(r['snr']))
        assert desc['center']==r['center'] and desc['channel']==r['channel'] and len(gt)==int(r['gt'])
        pred=detect(nets,windows)
        for k,x in zip(keys,pred):
            assert np.array_equal(x,np.array(ps[(i,*k)]).reshape(-1,3))
        copies=np.stack([windows[j,1] for j in range(1,7)])
        blank=detect(nets,np.repeat(copies[:,None],3,axis=1))
        assert all(np.array_equal(x,pred[0]) for x in blank)
    print('Replayed all 13 windows and 6 repeat-center controls for each of 9 blocks')

if __name__=='__main__':
    main()
