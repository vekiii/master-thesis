"""Model 40 with one stride-1 block replaced by the identity (no training), on the VAL split.
Two versions per block: as is, and with the BatchNorm statistics of the remaining layers re-estimated on 8,192
training images (one forward pass in training mode with momentum 0 per batch-mean accumulation)."""
import os, sys, json
os.environ['TF_USE_LEGACY_KERAS']='1'; os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
import numpy as np, tensorflow as tf, tf_keras as keras
sys.path.insert(0, r'D:/New folder/master_rad/project')
from src import models
S='G:/My Drive/master_rad/models/student/'; D='G:/My Drive/master_rad/data/vww_96/'
m40=models.load_model(S+'edgedcnet9_bn_rlr_stem8pad_ch128_b2s1_fitnets1x1_views_96_seed25.keras')
xv=np.load(D+'x_val.npy', mmap_mode='r'); yv=np.load(D+'y_val.npy').astype(int)
xv=np.asarray(xv, np.float32)
xt=np.load(D+'x_train.npy', mmap_mode='r'); rng=np.random.default_rng(0); idx=np.sort(rng.choice(len(xt), 8192, replace=False)); xtr=np.asarray(xt[idx], np.float32)
L=keras.layers
def drop(model, b):
    pre=f'b{b}_'; inp=keras.Input(model.input_shape[1:], name='image'); x=inp; w={}
    for l in model.layers[1:]:
        if l.name.startswith(pre): continue
        n=l.__class__.from_config(l.get_config()); x=n(x); w[n.name]=l.get_weights()
    out=keras.Model(inp,x)
    for l in out.layers:
        if w.get(l.name): l.set_weights(w[l.name])
    return out
def recal_bn(model):
    bns=[l for l in model.layers if isinstance(l, L.BatchNormalization)]
    # exact batch statistics over 8192 images: accumulate mean/var per BN via a feature model
    feats=keras.Model(model.inputs, [l.input for l in bns])
    sums=[None]*len(bns); sq=[None]*len(bns); n=0
    for i in range(0, len(xtr), 512):
        outs=feats(xtr[i:i+512], training=False)
        for k,o in enumerate(outs):
            o=tf.reshape(o, (-1, o.shape[-1])).numpy().astype(np.float64)
            sums[k]=o.sum(0) if sums[k] is None else sums[k]+o.sum(0); sq[k]=(o**2).sum(0) if sq[k] is None else sq[k]+(o**2).sum(0)
        n+=outs[0].shape[0]*0+1
    # BN inputs depend on earlier BNs: do it layer by layer for exactness
    for k,l in enumerate(bns):
        f=keras.Model(model.inputs, l.input); s=0; s2=0; c=0
        for i in range(0, len(xtr), 1024):
            o=tf.reshape(f(xtr[i:i+1024], training=False), (-1, l.input.shape[-1])).numpy().astype(np.float64)
            s+=o.sum(0); s2+=(o**2).sum(0); c+=len(o)
        mean=s/c; var=s2/c-mean**2
        g,b,_,_=l.get_weights(); l.set_weights([g,b,mean.astype(np.float32),np.maximum(var,0).astype(np.float32)])
    return model
def evaluate(model):
    lg=model.predict(xv, batch_size=512, verbose=0); p=tf.nn.softmax(lg).numpy()
    acc=float((lg.argmax(1)==yv).mean()); ce=float(-np.log(np.clip(p[np.arange(len(yv)),yv],1e-12,1)).mean())
    rec=float((lg.argmax(1)[yv==1]==1).mean()); spec=float((lg.argmax(1)[yv==0]==0).mean())
    return dict(acc=round(acc,4), ce=round(ce,4), recall=round(rec,3), specificity=round(spec,3))
res={'full_40': evaluate(m40)}
print('full 40', res['full_40'], flush=True)
for b in (1,3,5,7,9):
    d=drop(m40,b); r=evaluate(d); rb=evaluate(recal_bn(drop(m40,b)))
    res[f'no_b{b}']={'as_is': r, 'bn_recalibrated': rb, 'params': int(d.count_params())}
    print(f'no_b{b}', r, '| BN recal', rb, flush=True)
json.dump(res, open('block_identity_val.json','w'), indent=1)
