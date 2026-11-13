"""Exact public HTP metric functions, plus separately named physical summaries."""
import numpy as np
from scipy.stats import wasserstein_distance
from .common import load_upstream

load_upstream()
import stage4_evaluation as official


def score_population(real_gps,real_roads,generated_gps,generated_roads,roads,city):
    if len(real_gps)!=len(real_roads) or len(generated_gps)!=len(generated_roads):
        raise ValueError('Population road/GPS sample counts differ')
    if not real_gps or not generated_gps:raise ValueError('Empty metric population')
    if any(len(g)!=len(r) for g,r in [*zip(real_gps,real_roads),*zip(generated_gps,generated_roads)]):
        raise ValueError('Pointwise road assignment lengths differ')
    # Match official main: round GENERATED GPS only, prior to all eight metrics.
    generated_gps=[np.round(np.asarray(x),6) for x in generated_gps]
    rd=official.eval_road_density(real_roads,roads);gd=official.eval_road_density(generated_roads,roads)
    rp=official.eval_gps2road_distance(real_gps,real_roads,roads)
    gp=official.eval_gps2road_distance(generated_gps,generated_roads,roads)
    rt,rs=official.eval_travel_and_segment_distance(real_gps)
    gt,gs=official.eval_travel_and_segment_distance(generated_gps)
    rr=official.eval_radius(real_gps);gr=official.eval_radius(generated_gps)
    rg=official.eval_grid_density(real_gps,city,100);gg=official.eval_grid_density(generated_gps,city,100)
    scores=dict(T_Dist=official.calculate_jsd(rt,gt),S_Dist=official.calculate_jsd(rs,gs),
        Radius=official.calculate_jsd(rr,gr),G_Den=official.cosine_similarity(rg,gg),
        G_Pat=official.eval_pattern(rg,gg,100),R_Den=official.cosine_similarity(rd,gd),
        R_Pat=official.eval_pattern(rd,gd,100),PR_Dist=official.calculate_jsd(rp,gp))
    return dict(htp8={k:float(v) for k,v in scores.items()},
        additional=dict(pr_wasserstein_m=float(wasserstein_distance(np.asarray(rp)*1000,np.asarray(gp)*1000)),
            real_pr_mean_m=float(np.mean(rp)*1000),generated_pr_mean_m=float(np.mean(gp)*1000),
            real_points=int(sum(map(len,real_gps))),generated_points=int(sum(map(len,generated_gps))),
            real_samples=len(real_gps),generated_samples=len(generated_gps)),
        convention='Exact vendor functions: GENERATED GPS rounded6 decimals; source km preserved for JSD. No pointwise or time warping.')


PAPER={
    'chengdu':dict(T_Dist=.00027,G_Pat=.84360,R_Pat=.94118,PR_Dist=.02955),
    'porto':dict(T_Dist=.00020,G_Pat=.83019,R_Pat=.92683,PR_Dist=.01799),
}


def physical_distributions(real_gps,real_times,generated_gps,city):
    """Native reference time; generated time comes only from given city cadence."""
    cadence=10. if city=='chengdu' else 15.
    speed_edges=np.array([0,.1,.5,1,2,3,5,8,12,20,30,45,60,90,np.inf])
    stop_edges=np.array([0,1,10,30,60,120,300,600,1800,3600,np.inf])
    count_edges=np.array([0,20,40,60,80,100,120,160,200,256,512,np.inf])

    def summarize(gps,times):
        speeds=[];stops=[];counts=[]
        if len(gps)!=len(times):raise ValueError('Physical metric sample/time mismatch')
        for points,t in zip(gps,times,strict=True):
            points=np.asarray(points);t=np.asarray(t,dtype=float)
            if len(points)!=len(t):raise ValueError('Physical metric point/time mismatch')
            dt=np.diff(t)
            if not np.isfinite(t).all() or np.any(dt<=0):raise ValueError('Nonpositive/nonfinite reference time')
            distance=np.array([official.geodistance(*a,*b)*1000 for a,b in zip(points[:-1],points[1:])])
            v=distance/dt;speeds.extend(v.tolist());counts.append(len(points))
            longest=current=0.
            for velocity,seconds in zip(v,dt,strict=True):
                current=current+seconds if velocity<=.5 else 0.
                longest=max(longest,current)
            stops.append(longest)
        return np.asarray(speeds),np.asarray(stops),np.asarray(counts)

    rv,rs,rn=summarize(real_gps,real_times)
    gv,gs,gn=summarize(generated_gps,[np.arange(len(x))*cadence for x in generated_gps])
    if not len(rv) or not len(gv):raise ValueError('No intervals available for speed metric')
    js=lambda x,y,b:float(official.JS_divergence(np.histogram(x,b)[0],np.histogram(y,b)[0]))
    bounds=(103.92,30.56,104.21,30.79) if city=='chengdu' else (-8.69,41.13,-8.55,41.19)
    points=np.concatenate(generated_gps)
    outside=(points[:,0]<=bounds[0])|(points[:,0]>=bounds[2])|(points[:,1]<=bounds[1])|(points[:,1]>=bounds[3])
    return dict(speed_js_fixed=js(rv,gv,speed_edges),longest_stop_js_fixed=js(rs,gs,stop_edges),
        point_count_js_fixed=js(rn,gn,count_edges),real_mean_longest_stop_seconds=float(rs.mean()),
        generated_mean_longest_stop_seconds=float(gs.mean()),generated_speed_over_60mps_fraction=float(np.mean(gv>60)),
        generated_out_of_bounds_fraction=float(outside.mean()),
        histogram_edges={k:[float(x) if np.isfinite(x) else '+inf' for x in v] for k,v in
                         [('speed_mps',speed_edges),('longest_stop_seconds',stop_edges),('point_count',count_edges)]},
        definition='Raw unrounded GPS; speed is interval geodesic distance / seconds; stop <=0.5m/s and longest contiguous stopped duration per trip. Generated timestamps are index*given city cadence, never warped to true duration.',
        generated_cadence_seconds=cadence)


def paper_gate(metrics,city,full_coverage):
    delta={k:abs(metrics[k]-v)/abs(v) for k,v in PAPER[city].items()}
    return dict(reference=PAPER[city],absolute_relative_gaps=delta,
        numeric_match=all(v<=.10 for v in delta.values()),full_test_coverage=bool(full_coverage),
        gate_passed=bool(full_coverage and all(v<=.10 for v in delta.values())),
        rule='Notion four-metric absolute relative gap <=10%; full requested TEST coverage required for full-table equivalence.')
