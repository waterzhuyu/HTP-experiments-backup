"""HTP's eight definitions on generated GPS, plus physical distributions.

Definitions transcribed from upstream 66b5f0c stage4_evaluation.py; no upstream
entrypoint or official TEST set is invoked. PR-Dist there is JSD, not a mean.
"""
import numpy as np
from scipy.stats import entropy,wasserstein_distance
import shapely
from .data import BOUNDS


def haversine(a,b):
    a=np.deg2rad(np.asarray(a));b=np.deg2rad(np.asarray(b));d=b-a
    q=np.sin(d[...,1]/2)**2+np.cos(a[...,1])*np.cos(b[...,1])*np.sin(d[...,0]/2)**2
    return 2*6371*np.arcsin(np.sqrt(np.clip(q,0,1)))


def js_counts(a,b):
    a=np.asarray(a,dtype=float)+1e-10;b=np.asarray(b,dtype=float)+1e-10
    a/=a.sum();b/=b.sum();m=(a+b)/2
    return float((entropy(a,m,base=2)+entropy(b,m,base=2))/2)


def adaptive_js(a,b):
    a=np.asarray(a);b=np.asarray(b)
    if not len(a) or not len(b):return None
    low=min(a.min(),b.min());high=max(a.max(),b.max())
    n=min(max(int(np.log2(len(a)+len(b)))+1,5),50)
    if abs(high-low)<1e-10:high=low+1e-6
    edges=np.linspace(low-1e-6,high+1e-6,num=n)
    # Upstream normalizes counts by sample count before adding epsilon.
    return js_counts(np.histogram(a,edges)[0]/len(a),np.histogram(b,edges)[0]/len(b))


def cosine(a,b):
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.dot(a,b)/den) if den>1e-20 else 0.


def pattern(a,b,k=100):
    if len(a)<k:raise ValueError('Upstream top-k requires at least k bins')
    x=set(np.argsort(a)[::-1][:k]);y=set(np.argsort(b)[::-1][:k])
    precision=len(x&y)/k;recall=len(x&y)/len(x|y)
    return 2*precision*recall/(precision+recall) if precision+recall else 0.


def run_unique(x):
    x=np.asarray(x,dtype=int)
    return x[np.r_[True,x[1:]!=x[:-1]]] if len(x) else x


def describe(records,road_wkt,city,round_gps=False):
    lo=np.asarray(BOUNDS[city][:2]);hi=np.asarray(BOUNDS[city][2:])
    nx=int(haversine(lo,[hi[0],lo[1]])*1000//100);ny=int(haversine(lo,[lo[0],hi[1]])*1000//100)
    grid=np.zeros(nx*ny);roads=np.zeros(len(road_wkt));lines={}
    travel=[];segments=[];radius=[];pr=[];speeds=[];max_stop=[];counts=[];bad=0
    for r in records:
        gps=np.round(r['gps'],6) if round_gps else np.asarray(r['gps'])
        opath=np.asarray(r['opath']);times=np.asarray(r.get('relative_time',r.get('time')))
        if len(gps)!=len(opath) or len(gps)!=len(times):raise ValueError('GPS/road/time alignment mismatch')
        seg=haversine(gps[:-1],gps[1:]);travel.append(float(seg.sum()));segments.extend(seg)
        radius.append(float(haversine(gps,gps.mean(0)).mean()));counts.append(len(gps))
        np.add.at(roads,run_unique(opath),1)
        inside=np.all((gps>lo)&(gps<hi),axis=1);bad+=int((~inside).sum())
        ij=((gps[inside]-lo)/(hi-lo)*[nx,ny]).astype(int)
        np.add.at(grid,run_unique(ij[:,1]*nx+ij[:,0]),1)
        for point,road in zip(gps,opath,strict=True):
            if int(road) not in lines:lines[int(road)]=shapely.from_wkt(road_wkt[int(road)])
            line=lines[int(road)];p=shapely.Point(point)
            nearest=line.interpolate(line.project(p));pr.append(float(haversine(point,[nearest.x,nearest.y])))
        dt=np.diff(times)
        if np.any(dt<=0):raise ValueError('Non-increasing times')
        speed=seg*1000/dt;speeds.extend(speed)
        stop=0.;longest=0.
        for v,d in zip(speed,dt,strict=True):
            stop=stop+float(d) if v<=.5 else 0.;longest=max(longest,stop)
        max_stop.append(longest)
    return dict(travel=travel,segments=segments,radius=radius,pr=pr,roads=roads,grid=grid,
        speeds=speeds,max_stop=max_stop,counts=counts,out_of_bounds_fraction=bad/sum(counts))


def distribution_metrics(real,generated,road_wkt,city):
    if not real or len(real)!=len(generated):raise ValueError('Require nonempty paired successful records')
    r=describe(real,road_wkt,city);g=describe(generated,road_wkt,city,round_gps=True)
    htp=dict(T_Dist=adaptive_js(r['travel'],g['travel']),S_Dist=adaptive_js(r['segments'],g['segments']),
        Radius=adaptive_js(r['radius'],g['radius']),G_Den=cosine(r['grid'],g['grid']),
        G_Pat=pattern(r['grid'],g['grid']),R_Den=cosine(r['roads'],g['roads']),
        R_Pat=pattern(r['roads'],g['roads']),PR_Dist=adaptive_js(r['pr'],g['pr']))
    # New physical metrics use full precision, predetermined common bins.
    g=describe(generated,road_wkt,city)
    bins=dict(speeds=[0,.5,1,2,5,10,15,20,30,40,60,np.inf],
        max_stop=[0,15,30,60,120,300,600,1800,np.inf],counts=[0,20,40,80,120,160,200,400,800,np.inf])
    extra={f'{key}_js_fixed':js_counts(np.histogram(r[key],edges)[0]/len(r[key]),np.histogram(g[key],edges)[0]/len(g[key]))
        if len(r[key]) and len(g[key]) else None for key,edges in bins.items()}
    extra.update(pr_wasserstein_m=float(wasserstein_distance(r['pr'],g['pr'])*1000),
        pr_real_mean_m=float(np.mean(r['pr'])*1000),pr_generated_mean_m=float(np.mean(g['pr'])*1000),
        mean_generated_points=float(np.mean(g['counts'])),mean_real_points=float(np.mean(r['counts'])),
        generated_speed_over_60mps_fraction=float(np.mean(np.asarray(g['speeds'])>60)) if g['speeds'] else None,
        generated_out_of_bounds_fraction=g['out_of_bounds_fraction'])
    return dict(htp8=htp,physical=extra,samples=len(real),
        metric_alignment='Unaligned population distributions of generated GPS; HTP8 rounds generated GPS to six decimals, no reference point counts or timestamps used for decoding',
        road_metric_caveat='Generated opath at generated points, so EMPTY choices affect density; emitted complete route is given and grammar-enforced')
