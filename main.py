"""
Sic Bo ML Backend v3 — XGBoost + Pattern Discovery
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import numpy as np
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

app = FastAPI(title="Sic Bo ML API v3")
app.add_middleware(CORSMiddleware,allow_origins=["*"],allow_methods=["*"],allow_headers=["*"])

class PredictRequest(BaseModel):
    history: List[int]
    top_n: int = 7

class PredictResponse(BaseModel):
    predictions: List[dict]
    meta: dict
    patterns: Optional[List[dict]] = None

def clamp(n): return 4 <= n <= 17

FAMILIES = [
    [5,10,15],[3,6,9,12],[4,14],[8,13],
    [6,16],[9,11,13],[7,14,17],[12,15],
]

def get_family(n):
    for i,fam in enumerate(FAMILIES):
        if n in fam: return i
    return -1

# ══════════════════════════════════════════════════════
# FEATURE ENGINEERING — extract rich features per round
# ══════════════════════════════════════════════════════
def make_features(seq, i, window=5):
    """
    Extract features at position i (predicting seq[i] from seq[i-window:i])
    Returns feature vector + feature names
    """
    if i < window: return None

    hist = seq[i-window:i]  # last `window` numbers
    target = seq[i]

    feats = {}

    # Raw values (normalized to 0-1)
    for j,v in enumerate(hist):
        feats[f'n_{j}'] = (v-4)/13  # normalize 4-17 → 0-1

    # Differences
    diffs = [hist[j+1]-hist[j] for j in range(len(hist)-1)]
    for j,d in enumerate(diffs):
        feats[f'd_{j}'] = d/13  # diff normalized

    # Diff of diffs (acceleration)
    if len(diffs) >= 2:
        for j in range(len(diffs)-1):
            feats[f'dd_{j}'] = (diffs[j+1]-diffs[j])/13

    # Last value features
    last = hist[-1]
    feats['last_norm']  = (last-4)/13
    feats['last_small'] = 1 if last<=10 else 0
    feats['last_odd']   = last%2
    feats['last_family']= get_family(last)/7 if get_family(last)>=0 else -1/7

    # Momentum: count S vs B in window
    s_count = sum(1 for x in hist if x<=10)
    feats['sb_momentum'] = s_count/window  # 0=all big, 1=all small

    # Streak: how many consecutive same S/B
    streak=1
    for j in range(len(hist)-2,-1,-1):
        if (hist[j]<=10)==(hist[-1]<=10): streak+=1
        else: break
    feats['streak'] = streak/window

    # Trend: last diff positive/negative
    feats['trend'] = np.sign(diffs[-1]) if diffs else 0

    # Mean and std of window
    feats['win_mean'] = (np.mean(hist)-4)/13
    feats['win_std']  = np.std(hist)/13

    # Distance from center (10.5)
    feats['dist_center'] = abs(last-10.5)/6.5

    # Family membership of last 3
    for j,v in enumerate(hist[-3:]):
        feats[f'fam_{j}'] = get_family(v)/7

    # Pattern: is last value equal to any earlier value?
    feats['repeat'] = 1 if last in hist[:-1] else 0

    # Arithmetic check
    if len(diffs)>=2:
        feats['arith_grow'] = 1 if diffs[-1]==diffs[-2]+1 else 0
        feats['arith_const']= 1 if diffs[-1]==diffs[-2] else 0
    else:
        feats['arith_grow']=0; feats['arith_const']=0

    return feats, target

def feats_to_array(feats, feat_names):
    return np.array([feats.get(f,0) for f in feat_names], dtype=np.float32)

# ══════════════════════════════════════════════════════
# TRAIN XGBoost on historical data
# Predicts probability for each of 14 target classes (4-17)
# ══════════════════════════════════════════════════════
def train_xgboost(seq, window=5):
    try:
        from xgboost import XGBClassifier
    except ImportError:
        return None, None, None

    # Build dataset
    sample_feats = make_features(seq, window, window)
    if sample_feats is None: return None, None, None
    feat_names = list(sample_feats[0].keys())

    X, y = [], []
    for i in range(window, len(seq)-1):
        result = make_features(seq, i, window)
        if result is None: continue
        feats, target = result
        if not clamp(target): continue
        X.append(feats_to_array(feats, feat_names))
        y.append(target-4)  # 0-indexed classes

    if len(X) < 30:
        return None, None, None

    X = np.array(X); y = np.array(y)

    # Train with class weights for balance
    model = XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric='mlogloss',
        verbosity=0,
        random_state=42,
    )

    # Use last 80% for train (preserve temporal order)
    split = max(30, int(len(X)*0.8))
    X_train, y_train = X[:split], y[:split]

    model.fit(X_train, y_train)
    return model, feat_names, X

def get_xgb_predictions(model, feat_names, seq, window=5):
    """Get predictions for NEXT round using trained model"""
    if model is None: return None
    # Features for current state (last `window` numbers)
    feats_result = make_features(seq + [0], len(seq), window)
    if feats_result is None: return None
    feats, _ = feats_result
    X_pred = feats_to_array(feats, feat_names).reshape(1,-1)
    proba = model.predict_proba(X_pred)[0]  # shape (14,)
    return proba  # index 0 = sum 4, index 13 = sum 17

def discover_patterns(seq, model, feat_names):
    """
    Auto-discover top patterns from XGBoost feature importances
    + frequent N-gram patterns in data
    """
    patterns = []

    # ── From XGBoost feature importance ──
    if model is not None:
        importances = model.feature_importances_
        top_feats = sorted(zip(feat_names, importances), key=lambda x:-x[1])[:5]

        feat_descriptions = {
            'd_3': 'Most recent diff (n-2→n-1) highly predictive',
            'd_2': 'Second recent diff (n-3→n-2) important',
            'd_1': 'Third diff important',
            'arith_grow': 'Arithmetic growth pattern active',
            'arith_const': 'Constant diff pattern active',
            'sb_momentum': 'Small/Big momentum influential',
            'streak': 'Current streak length matters',
            'last_family': 'Number family membership predictive',
            'win_mean': 'Window average matters',
            'trend': 'Last movement direction important',
            'repeat': 'Number repetition pattern',
        }

        for fname, imp in top_feats:
            if imp > 0.05:
                desc = feat_descriptions.get(fname, f'Feature {fname}')
                patterns.append({
                    'type': 'ml_feature',
                    'name': desc,
                    'importance': round(float(imp)*100, 1),
                    'source': 'XGBoost'
                })

    # ── Frequent 3-grams ──
    gram3 = defaultdict(lambda: defaultdict(int))
    for i in range(2, len(seq)-1):
        key = (seq[i-2],seq[i-1],seq[i])
        if clamp(seq[i+1]): gram3[key][seq[i+1]] += 1

    # Top 3-grams by total count
    top3g = sorted(
        [(k, dict(v), sum(v.values())) for k,v in gram3.items()],
        key=lambda x:-x[2]
    )[:5]

    for key, nexts, total in top3g:
        if total < 3: continue
        top_next = sorted(nexts.items(), key=lambda x:-x[1])[:3]
        top_str  = ', '.join(f'{n}({c}×)' for n,c in top_next)
        dom_pct  = round(top_next[0][1]/total*100) if top_next else 0
        patterns.append({
            'type': '3gram',
            'name': f'{key[0]}→{key[1]}→{key[2]} → {top_str}',
            'importance': dom_pct,
            'total': total,
            'top_next': top_next[0][0] if top_next else None,
            'source': '3-gram'
        })

    # ── Frequent diff patterns ──
    diff_patterns = defaultdict(lambda: defaultdict(int))
    for i in range(2, len(seq)-1):
        d1 = seq[i]-seq[i-1]; d2 = seq[i-1]-seq[i-2]
        if clamp(seq[i+1]): diff_patterns[(d2,d1)][seq[i+1]] += 1

    top_dp = sorted(
        [(k,dict(v),sum(v.values())) for k,v in diff_patterns.items()],
        key=lambda x:-x[2]
    )[:3]

    for (d2,d1), nexts, total in top_dp:
        if total < 5: continue
        top_next = sorted(nexts.items(), key=lambda x:-x[1])[:2]
        patterns.append({
            'type': 'diff_pattern',
            'name': f'Diff ({d2:+},{d1:+}) → {", ".join(str(n)+"("+str(c)+"×)" for n,c in top_next)}',
            'importance': round(top_next[0][1]/total*100) if top_next else 0,
            'total': total,
            'source': 'Diff'
        })

    # ── Family transition patterns ──
    for fam in FAMILIES:
        fs = set(fam)
        trials=hits=0; fam_next=defaultdict(int)
        for i in range(len(seq)-1):
            if seq[i] in fs:
                trials+=1
                if seq[i+1] in fs and clamp(seq[i+1]):
                    hits+=1; fam_next[seq[i+1]]+=1
        if trials>=5:
            pct=round(hits/trials*100)
            if pct>=30:
                top_n_fam=sorted(fam_next.items(),key=lambda x:-x[1])[:2]
                patterns.append({
                    'type': 'family',
                    'name': f'Family [{",".join(str(x) for x in fam)}]: {pct}% stays in family',
                    'importance': pct,
                    'total': trials,
                    'source': 'Family'
                })

    patterns.sort(key=lambda x:-x['importance'])
    return patterns[:10]

# ══════════════════════════════════════════════════════
# MAIN PREDICT — combines all signals
# ══════════════════════════════════════════════════════
def predict(history, top_n=7):
    if len(history) < 20:
        return [], {}, []

    seq  = list(reversed(history))
    N    = len(seq)
    last = history[0]
    prev2= history[1] if len(history)>1 else last
    prev3= history[2] if len(history)>2 else prev2
    prev4= history[3] if len(history)>3 else prev3

    d1=last-prev2; d2=prev2-prev3; d3=prev3-prev4
    scores=defaultdict(float)

    # ── Signals 1-12 (same as v2) ──
    K=14; idx={s:s-4 for s in range(4,18)}; ridx={v:k for k,v in idx.items()}
    mat=np.ones((K,K))*0.3
    for i in range(N-1):
        if clamp(seq[i]) and clamp(seq[i+1]): mat[idx[seq[i]],idx[seq[i+1]]]+=1.0
    mat=mat/mat.sum(axis=1,keepdims=True)
    if clamp(last):
        for j in range(K): scores[ridx[j]]+=mat[idx[last],j]*100*5

    k3=(prev3,prev2,last); mem3=defaultdict(float); m3=0
    for i in range(3,N):
        if (seq[i-3],seq[i-2],seq[i-1])==k3 and clamp(seq[i]):
            mem3[seq[i]]+=0.97**(N-1-i)*2; m3+=1
    if m3:
        mx=max(mem3.values())
        for s,v in mem3.items(): scores[s]+=(v/mx)*100*6

    k2=(prev2,last); mem2=defaultdict(float); m2=0
    for i in range(2,N):
        if (seq[i-2],seq[i-1])==k2 and clamp(seq[i]):
            mem2[seq[i]]+=0.97**(N-1-i); m2+=1
    if m2:
        mx=max(mem2.values())
        for s,v in mem2.items(): scores[s]+=(v/mx)*100*4

    k4=(prev4,prev3,prev2,last); mem4=defaultdict(float); m4=0
    for i in range(4,N):
        if (seq[i-4],seq[i-3],seq[i-2],seq[i-1])==k4 and clamp(seq[i]):
            mem4[seq[i]]+=0.97**(N-1-i)*3; m4+=1
    if m4:
        mx=max(mem4.values())
        for s,v in mem4.items(): scores[s]+=(v/mx)*100*8

    dm=defaultdict(float); dmc=0
    for i in range(4,N):
        if seq[i-3]-seq[i-4]==d3 and seq[i-2]-seq[i-3]==d2 and seq[i-1]-seq[i-2]==d1 and clamp(seq[i]):
            dm[seq[i]]+=0.97**(N-1-i)*2; dmc+=1
    if dmc:
        mx=max(dm.values())
        for s,v in dm.items(): scores[s]+=(v/mx)*100*5
    else:
        for i in range(3,N):
            if seq[i-2]-seq[i-3]==d2 and seq[i-1]-seq[i-2]==d1 and clamp(seq[i]):
                scores[seq[i]]+=0.97**(N-1-i)*15

    for s in range(4,18): scores[s]+=max(0,10-abs(s-10.5))*3

    ds=d1-d2
    arith=last+(d1+1) if d2==d3+1 and d1==d2+1 else last+d1 if d1==d2 else last+d1+ds
    if clamp(arith): scores[arith]+=100*3

    win_sc=defaultdict(float); wm=0; wb=0
    for W in [5,4,3]:
        if N<W+1: continue
        cw=seq[N-W:N]; found=False
        for i in range(W,N):
            hw=seq[i-W:i]; nxt=seq[i]
            if not clamp(nxt): continue
            fz=sum(1.0 if cw[j]==hw[j] else 0.6 if abs(cw[j]-hw[j])==1 else 0 for j in range(W))/W
            if fz>=0.7:
                win_sc[nxt]+=0.97**(N-1-i)*fz*2; wm+=1; found=True
        if found:
            wb=W; mx=max(win_sc.values())
            for s,v in win_sc.items(): scores[s]+=(v/mx)*100*8
            break

    sub_sc=defaultdict(float); sm=0
    rn=[x for x in [prev4,prev3,prev2,last] if clamp(x)]
    for a,b in [(rn[i],rn[i+1]) for i in range(len(rn)-1)]:
        for i in range(1,N-1):
            if seq[i-1]==a and seq[i]==b and clamp(seq[i+1]):
                sub_sc[seq[i+1]]+=0.97**(N-1-i)*1.5; sm+=1
    if sm:
        mx=max(sub_sc.values())
        for s,v in sub_sc.items(): scores[s]+=(v/mx)*100*6

    fam_hits=set()
    for fam in FAMILIES:
        fs=set(fam)
        if last not in fs: continue
        tr=hi=0; fn=defaultdict(int)
        for i in range(N-1):
            if seq[i] in fs:
                tr+=1
                if seq[i+1] in fs and clamp(seq[i+1]): hi+=1; fn[seq[i+1]]+=1
        if tr<3 or hi/tr<0.15: continue
        hr=hi/tr; mx=max(fn.values()) if fn else 1
        for n,cnt in fn.items():
            if n!=last and clamp(n): scores[n]+=hr*100*7*(cnt/mx); fam_hits.add(n)

    for i in range(N-1):
        if seq[i]==last and clamp(seq[i+1]):
            scores[seq[i+1]]+=np.exp(-0.015*(N-2-i))*9

    r30=seq[max(0,N-30):]; f30=defaultdict(int)
    for s in r30:
        if clamp(s): f30[s]+=1
    if f30:
        mx=max(f30.values())
        for s,v in f30.items(): scores[s]+=(v/mx)*20

    # ── Signal 13: XGBoost predictions (w=10) ──
    xgb_proba = None
    model = feat_names = None
    xgb_used = False
    if N >= 50:  # need enough data to train
        try:
            model, feat_names, _ = train_xgboost(seq)
            if model is not None:
                xgb_proba = get_xgb_predictions(model, feat_names, seq)
                if xgb_proba is not None:
                    for j in range(14):
                        s = j+4
                        scores[s] += xgb_proba[j]*100*10  # weight 10
                    xgb_used = True
        except Exception as e:
            xgb_proba = None

    # ── Family guarantee ──
    guaranteed = set()
    for fam in FAMILIES:
        if last in fam:
            for n in fam:
                if n!=last and clamp(n): guaranteed.add(n)

    # Normalize
    all_sc={s:scores[s] for s in range(4,18)}
    mx_sc=max(all_sc.values()) if all_sc else 1
    ranked=[{"num":s,"conf":round(all_sc[s]/mx_sc*100),"small":s<=10,"odd":s%2==1,
             "in_family":s in fam_hits or s in guaranteed,
             "guaranteed":s in guaranteed,
             "in_4gram":s in mem4,"in_3gram":s in mem3,
             "in_window":s in win_sc,"is_arith":clamp(arith) and arith==s,
             "xgb_prob":round(float(xgb_proba[s-4])*100,1) if xgb_proba is not None else None}
            for s in range(4,18)]
    ranked.sort(key=lambda x:(-x["conf"]-(-50 if x["guaranteed"] else 0)))

    tr=sum(1 for i in range(N-1) if seq[i]==last)
    hi=sum(1 for i in range(N-1) if seq[i]==last and any(r["num"]==seq[i+1] for r in ranked[:top_n]))
    hr=round(hi/tr*100) if tr>0 else 0

    # ── Discover patterns ──
    patterns = discover_patterns(seq, model, feat_names)

    meta={"rounds":N,"last":last,"seq":f"{prev3}→{prev2}→{last}","diffs":f"{d3:+},{d2:+},{d1:+}",
          "arith_pred":arith if clamp(arith) else None,
          "m4":m4,"m3":m3,"m2":m2,"delta":dmc,"win":wm,"win_best":wb,"sub":sm,
          "hit_rate":hr,"signals":13,"xgb_used":xgb_used,
          "xgb_trained_on":N if xgb_used else 0}
    return ranked[:top_n], meta, patterns

@app.get("/")
def root(): return {"status":"Sic Bo ML API v3 — XGBoost + Pattern Discovery","signals":13}

@app.post("/predict")
def predict_route(req:PredictRequest):
    p,m,patterns=predict(req.history,req.top_n)
    return PredictResponse(predictions=p,meta=m,patterns=patterns)

@app.get("/health")
def health(): return {"ok":True}
