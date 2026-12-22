import numpy as np,json,pathlib
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
rng=np.random.default_rng(20261222)
bands=np.array([125,250,500,1000,2000,4000,8000],float)
weights=np.array([.03,.08,.18,.28,.25,.13,.05]); weights/=weights.sum()
def alpha_db_km(f,T,hr,pa):
    T0=293.15; pr=101.325; T01=273.16
    psat_ratio=10**(-6.8346*(T01/T)**1.261+4.6151)
    h=hr*psat_ratio/(pa/pr)
    frO=(pa/pr)*(24+4.04e4*h*(0.02+h)/(0.391+h))
    frN=(pa/pr)*(T/T0)**-0.5*(9+280*h*np.exp(-4.17*((T/T0)**(-1/3)-1)))
    a=8.686*f**2*(1.84e-11*(pa/pr)**-1*(T/T0)**0.5+(T/T0)**-2.5*(0.01275*np.exp(-2239.1/T)/(frO+f**2/frO)+0.1068*np.exp(-3352/T)/(frN+f**2/frN)))
    return a*1000
def absorption(scale=1.0):
    total=np.zeros_like(bands)
    for z in np.arange(0,20,0.5):
        pa=101.325*np.exp(-z/7.5)
        T=288-6.5*min(z,11)+ (0 if z<11 else min((z-11)*1.0,40)) # crude, capped
        T=max(210,min(T,300))
        hr=70*np.exp(-z/3)+1
        total+=alpha_db_km(bands,T,hr,max(pa,1e-4))*0.5
    return total*scale
abs_med=absorption()
print('absorption dB by band',dict(zip(bands.astype(int),np.round(abs_med,1))))
def received(source,scale=1.0):
    band_levels=source+10*np.log10(weights)-100-absorption(scale)-63
    total=10*np.log10(np.sum(10**(band_levels/10)))
    return total,band_levels
for src in [90,100,120,140]:
    print(src,received(src)[0],np.round(received(src)[1],1))
# Monte Carlo detection probability
N=200000
def prob(mu,sd):
    src=rng.normal(mu,sd,N); scale=rng.lognormal(0,0.35,N); thresh=rng.normal(0,5,N)
    # approximate total absorption effective from band model at scale: use dominant 500-1000hz absorption
    eff=np.interp(scale,[0.3,1,3],[absorption(0.3)[3],abs_med[3],absorption(3)[3]]) if False else None
    # vector approx: received total approx src-100 - effective absorption where eff = -10log10(sum w*10^(-abs*scale/10))
    # compute in chunks
    rec=np.empty(N)
    for i in range(0,N,20000):
        sc=scale[i:i+20000,None]
        rec[i:i+20000]=src[i:i+20000]-163+10*np.log10(np.sum(weights*10**(-abs_med*sc/10),axis=1))
    return float((rec>thresh).mean()), [float(np.percentile(rec,p)) for p in [10,50,90]]
res={'absorption_db_by_band':{str(int(b)):float(a) for b,a in zip(bands,abs_med)},'received_total_db':{str(s):float(received(s)[0]) for s in [90,100,120,140]},'ordinary_detection_probability':prob(90,7),'record_detection_probability':prob(120,5)}
pathlib.Path(__file__).with_name('results.json').write_text(json.dumps(res,indent=2))
fig,ax=plt.subplots(figsize=(7,3.6)); ax.bar([str(int(b)) for b in bands],abs_med); ax.set_yscale('log'); ax.set_xlabel('Octave band Hz'); ax.set_ylabel('Integrated absorption dB, first 20 km lower bound'); fig.tight_layout(); fig.savefig(pathlib.Path(__file__).parent/'figures/fig_absorption.pdf'); fig.savefig(pathlib.Path(__file__).parent/'figures/fig_absorption.png',dpi=220); plt.close(fig)
alt=np.arange(1,101); spl=90-20*np.log10(alt*1000)
fig,ax=plt.subplots(figsize=(7,3.6)); ax.plot(alt,spl,label='Geometric only'); ax.axhline(0,color='gray',ls='--'); ax.set_xscale('log'); ax.set_xlabel('Altitude km'); ax.set_ylabel('SPL dB'); ax.legend(); fig.tight_layout(); fig.savefig(pathlib.Path(__file__).parent/'figures/fig_attenuation.pdf'); fig.savefig(pathlib.Path(__file__).parent/'figures/fig_attenuation.png',dpi=220)
print(json.dumps(res,indent=2))
