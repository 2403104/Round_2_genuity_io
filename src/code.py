!pip install genuity
import genuity
genuity.activate_license("eyJ1c2VyIjoicmFnaGF2QGV4YW1wbGUuY29tIiwicGxhbiI6InRyaWFsIiwiZXhwIjoxNzY1Nzc1NzcwfQ.axr0ShXS82rLNCEG6kByiaDtMv3eFkTsDEfLSkPtoMsxjM_AiGEJkg2tV2CwXXJ_irMjlCITLC96K-uvH-EGBQ")


import sys, os, gc, time, random
import pandas as pd
sys.path.insert(0, "/kaggle/input/round-2-inter-iit/Round_2_Inter_IIT")


from generators import G1, G2, G3, G4, G5
print("Generators imported successfully.")
print("\nTesting G1.generate(5):")
print(G1.generate(5))

LIM = 5000
TRAIN_SAMPLES = 20000
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)


columns_L = [
  "fixed acidity",
  "volatile acidity",
  "citric acid",
  "residual sugar",
  "chlorides",
  "free sulfur dioxide",
  "total sulfur dioxide",
  "density",
  "pH",
  "sulphates",
  "alcohol",
  "quality"
]
tables_info = {
  "G1": ["fixed acidity","volatile acidity","citric acid","residual sugar","chlorides"],
  "G2": ["volatile acidity","citric acid","free sulfur dioxide","total sulfur dioxide","pH"],
  "G3": ["free sulfur dioxide","total sulfur dioxide","density","pH","sulphates"],
  "G4": ["sulphates","alcohol","quality","density"],
  "G5": ["fixed acidity","residual sugar","chlorides","pH","alcohol","quality"]
}


import xgboost
def make_regressor():
    try:
        import xgboost as xgb
        try:
            _ = xgb.XGBRegressor(tree_method='gpu_hist', predictor='gpu_predictor', verbosity=0)
            return lambda: xgboost.XGBRegressor(tree_method='gpu_hist', predictor='gpu_predictor',
                                                n_estimators=300, max_depth=6, learning_rate=0.08, verbosity=0)
        except:
            return lambda: xgb.XGBRegressor(tree_method='hist', n_estimators=300, max_depth=6,
                                            learning_rate=0.08, verbosity=0)
    except:
        try:
            import lightgbm as lgb
            return lambda: lgb.LGBMRegressor(n_estimators=500, num_leaves=64, learning_rate=0.05)
        except:
            from sklearn.ensemble import RandomForestRegressor
            return lambda: RandomForestRegressor(n_estimators=200, max_depth=14, n_jobs=-1)

REG_FACTORY = make_regressor()

def numeric_only(df):
    return df.select_dtypes(include=[np.number]).copy()

def clip_to_valid_ranges(df):
    ranges = {
        "fixed acidity": (0, 20),
        "volatile acidity": (0, 2),
        "citric acid": (0, 1.5),
        "residual sugar": (0, 50),
        "chlorides": (0, 1),
        "free sulfur dioxide": (0, 300),
        "total sulfur dioxide": (0, 500),
        "density": (0.98, 1.02),
        "pH": (2.0, 5.0),
        "sulphates": (0, 2),
        "alcohol": (5, 20),
        "quality": (0, 10)
    }
    for col, (lo, hi) in ranges.items():
        if col in df.columns:
            arr = df[col].values
            arr = np.where(np.isfinite(arr), arr, np.nan)
            df[col] = np.clip(arr, lo, hi)
    return df

def iqr_filter(y, lower_q=0.05, upper_q=0.95):
    q1 = y.quantile(lower_q)
    q3 = y.quantile(upper_q)
    iqr = q3 - q1
    if iqr == 0 or np.isnan(iqr):
        return pd.Series([True]*len(y), index=y.index)
    low = q1 - 1.5 * iqr
    high = q3 + 1.5 * iqr
    return (y >= low) & (y <= high)

def nearest_match(source_df, base_df, common_cols):
    if len(common_cols) == 0:
        n = min(len(source_df), len(base_df))
        return base_df.iloc[:n].reset_index(drop=True), source_df.iloc[:n].reset_index(drop=True)
    src = source_df.reset_index(drop=True)
    base = base_df.reset_index(drop=True)
    def finite_mask(df, cols):
        try:
            return np.isfinite(df[cols].values.astype(float)).all(axis=1)
        except:
            return np.array([True] * len(df))
    mask_src = finite_mask(src, common_cols)
    mask_base = finite_mask(base, common_cols)
    src_f = src.loc[mask_src].reset_index(drop=True)
    base_f = base.loc[mask_base].reset_index(drop=True)
    if len(src_f) == 0 or len(base_f) == 0:
        n = min(len(src), len(base))
        return base.iloc[:n].reset_index(drop=True), src.iloc[:n].reset_index(drop=True)
    X_base = base_f[common_cols].values.astype(float)
    X_src = src_f[common_cols].values.astype(float)
    mu = X_base.mean(axis=0)
    sigma = X_base.std(axis=0)
    sigma[sigma == 0] = 1.0
    X_base_s = (X_base - mu) / sigma
    X_src_s = (X_src - mu) / sigma
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=1).fit(X_base_s)
    _, idxs = nn.kneighbors(X_src_s)
    return base_f.iloc[idxs.flatten()].reset_index(drop=True), src_f.reset_index(drop=True)

def build_Xy_for(target_col, source_gen_name, base_gen_name, samples):
    src = GEN_MAP[source_gen_name].generate(samples)
    base = GEN_MAP[base_gen_name].generate(samples)
    common = list(set(TABLES_INFO[source_gen_name]).intersection(TABLES_INFO[base_gen_name]))
    mb, ms = nearest_match(src, base, common)
    X = numeric_only(mb)
    if target_col in X.columns:
        X = X.drop(columns=[target_col])
    if target_col not in ms.columns:
        src2 = GEN_MAP[source_gen_name].generate(samples)
        base2 = GEN_MAP[base_gen_name].generate(samples)
        X = numeric_only(base2).iloc[:len(src2)].reset_index(drop=True)
        y = src2[target_col].astype(float).iloc[:len(X)].reset_index(drop=True)
    else:
        y = ms[target_col].astype(float)
    mask = (~X.isna().any(axis=1)) & np.isfinite(y.values)
    X, y = X[mask].reset_index(drop=True), y[mask].reset_index(drop=True)
    if len(y) > 20:
        mask2 = iqr_filter(y)
        X, y = X[mask2].reset_index(drop=True), y[mask2].reset_index(drop=True)
    if len(X) < 100:
        src2 = GEN_MAP[source_gen_name].generate(samples)
        base2 = GEN_MAP[base_gen_name].generate(samples)
        X = numeric_only(base2).iloc[:len(src2)].reset_index(drop=True)
        y = src2[target_col].astype(float).iloc[:len(X)].reset_index(drop=True)
    return X, y

def train_regressor(X, y, show_val=True):
    if X.shape[1] == 0:
        m = float(np.nanmean(y.values))
        class M:
            def __init__(self, m): self.m = m
            def predict(self, Xp): return np.full(len(Xp), self.m)
        return M(), []
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X.values)
    Xtr, Xv, ytr, yv = train_test_split(Xs, y.values, test_size=0.15, random_state=SEED)
    model = REG_FACTORY()
    try:
        model.fit(Xtr, ytr)
    except:
        from sklearn.linear_model import Ridge
        model = Ridge()
        model.fit(Xtr, ytr)
    if show_val:
        try:
            pv = model.predict(Xv)
            rmse = np.sqrt(np.mean((pv - yv)**2))
            ss_res = np.sum((yv - pv)**2)
            ss_tot = np.sum((yv - yv.mean())**2)
            r2 = 1 - ss_res/ss_tot if ss_tot>0 else np.nan
            print(f"      Validation RMSE: {rmse:.4f}, R2: {r2:.4f} (n_val={len(yv)})")
        except:
            pass
    class W:
        def __init__(self, m, s, f): self.m=m; self.s=s; self.f=f
        def predict(self, dfX):
            arr = dfX[self.f].values.astype(float)
            arr = self.s.transform(arr)
            return self.m.predict(arr)
    return W(model, scaler, list(X.columns))

def adjust_correlation(df, col, ref, tgt=0.25, a=0.3):
    if col not in df.columns or ref not in df.columns:
        return df
    x = df[ref].values
    y = df[col].values
    if len(x) < 3: return df
    c = np.corrcoef(x, y)[0,1]
    if np.isnan(c): return df
    if tgt == 0: return df
    if (np.sign(c) != np.sign(tgt)) or (abs(c) < abs(tgt)):
        xm = x - x.mean()
        xs = xm / (np.std(xm)+1e-9)
        ys = np.std(y)+1e-9
        df[col] = (1-a)*y + a*(xs*ys)
    return df

def select_iterative_order(info):
    gens = list(info.keys())
    gs = sorted(gens, key=lambda g:(-len(info[g]), g))
    o = []
    used = set()
    first = gs[0]
    o.append(first)
    used.update(info[first])
    rem = [g for g in gs if g != first]
    while rem:
        best, bo = None, -1
        for g in rem:
            ov = len(set(info[g]).intersection(used))
            if ov > bo:
                best, bo = g, ov
        if best is None: best = rem[0]
        o.append(best)
        used.update(info[best])
        rem.remove(best)
    return o

def iterative_fusion_enhanced(train_samples=TRAIN_SAMPLES, lim=LIM, base_rows=1000):
    t0 = time.time()
    gc.collect()
    order = select_iterative_order(TABLES_INFO)
    print("Iterative order chosen:", order)
    base_name = order[0]
    base_df = GEN_MAP[base_name].generate(base_rows).reset_index(drop=True)
    base_df = clip_to_valid_ranges(base_df)
    have = set(base_df.columns)
    for g in order[1:]:
        print("\nProcessing generator:", g)
        cols = TABLES_INFO[g]
        new = [c for c in cols if c not in have]
        if not new:
            print("  No new columns from", g)
            have.update(cols)
            continue
        print("  New columns:", new)
        cand = [x for x in order if x != g]
        cand_sorted = sorted(cand, key=lambda x: len(set(TABLES_INFO[x]).intersection(cols)), reverse=True)
        p = cand_sorted[0] if cand_sorted else base_name
        s = cand_sorted[1] if len(cand_sorted)>1 else p
        for col in new:
            print(f"   Training {col} using {g}, matched to {p},{s}")
            X1, y1 = build_Xy_for(col, g, p, train_samples)
            if s != p:
                X2, y2 = build_Xy_for(col, g, s, max(train_samples//2, 2000))
                Xtr = pd.concat([X1, X2], ignore_index=True)
                ytr = pd.concat([y1, y2], ignore_index=True)
            else:
                Xtr, ytr = X1, y1
            print(f"    -> Xtrain {Xtr.shape}, y {len(ytr)}")
            model = train_regressor(Xtr, ytr)
            for f in model.f:
                if f not in base_df.columns:
                    base_df[f] = 0.0
            preds = model.predict(base_df[model.f].astype(float).fillna(0.0))
            base_df[col] = preds
            base_df = clip_to_valid_ranges(base_df)
            if col == "quality":
                if "alcohol" in base_df.columns:
                    base_df = adjust_correlation(base_df, "quality", "alcohol", 0.25, 0.25)
                if "sulphates" in base_df.columns:
                    base_df = adjust_correlation(base_df, "quality", "sulphates", 0.20, 0.15)
                if "volatile acidity" in base_df.columns:
                    base_df = adjust_correlation(base_df, "quality", "volatile acidity", -0.18, 0.15)
            if col in ("density","sulphates","free sulfur dioxide","total sulfur dioxide"):
                if "pH" in base_df.columns:
                    base_df = adjust_correlation(base_df, col, "pH", 0.10, 0.12)
            print(f"    -> Filled {col}")
            have.add(col)
        have.update(cols)

    final_df = base_df.copy()
    miss = [c for c in COLUMNS_L if c not in final_df.columns]
    if miss:
        print("Missing:", miss)
        for c in miss:
            srcs = [g for g, col in TABLES_INFO.items() if c in col]
            if not srcs:
                final_df[c] = 0.0
            else:
                tmp = GEN_MAP[srcs[0]].generate(base_rows)
                final_df[c] = tmp[c].values

    final = final_df[COLUMNS_L].copy()
    final = clip_to_valid_ranges(final)

    wide = ["alcohol","residual sugar","free sulfur dioxide","total sulfur dioxide","fixed acidity"]
    for col in final.columns:
        if col in ["quality","pH","density","chlorides","volatile acidity","citric acid","sulphates"]:
            continue
        if col in wide:
            s = float(final[col].std()) if final[col].std()>0 else 0
            noise = np.random.normal(0, s*0.003, size=len(final))
            final[col] = final[col] + noise

    final = clip_to_valid_ranges(final)

    if np.all(np.abs(final["quality"] - np.rint(final["quality"])) < 1e-6):
        final["quality"] = np.rint(final["quality"]).astype(int)

    final.to_csv("output_file.csv", index=False)
    print("Saved output_file.csv", final.shape)
    print(final.head())

iterative_fusion_enhanced()