from train10 import ROOT,OLD,np,f,folder,seeds,tags
import hashlib
def main():
    read=lambda name:f.read(ROOT/(name+'.csv'))
    tr=read('trials')
    assert len(tr)==63 and len(read('training'))==27
    assert len(read('summary'))==104
    assert len(list(ROOT.glob('eval-*.csv')))==27
    assert len(read('blank'))==81 and len(read('boundary'))==15
    assert len(read('loss'))==2 and read('loss')[0]['identical']=='1'
    scenes=read('scenes')
    old={r['digest'] for r in f.read(OLD/'scenes.csv')}
    assert not old.intersection({v[k] for v in scenes for k in ('normal','raster')})
    for r in read('boundary'):
        if r['mode']=='orig':
            assert int(r['pred_diff_vs_17_9'])==0
        assert int(r['gt'])==492
    for j in range(3):
        for s in seeds:
            for tag in tags:
                vs=read(f'eval-{j}-{s}-{tag}')
                assert all(float(r['infinite_normal'])==float(r['infinite_camera']) for r in vs)
    for r in read('summary'):
        if r['mode'] not in ['normal','raster']:
            continue
        v=[x for x in tr if x['mode']==r['mode'] and (r['scope']=='all' or int(x['fold'])>0)]
        k='delta' if r['tag']=='motion-still' else r['tag']
        assert np.isclose(np.mean([float(x[k]) for x in v]),float(r['mean']))
    for r in read('detections'):
        assert np.isclose(float(r['f1']),200*int(r['tp'])/(int(r['gt'])+int(r['tp'])+int(r['fp'])))
    print('Checks passed')
if __name__=='__main__':
    main()
