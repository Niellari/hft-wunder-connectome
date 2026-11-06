"""H13 exact empirical marginal-W1 extension, paired against H13 sample manifest."""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, shutil, time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
import yaml

ROOT = Path(__file__).resolve().parents[2]
CFG_PATH = ROOT / "notebooks/configs/h13_overlap_w1_exact.yaml"
CFG = yaml.safe_load(CFG_PATH.read_text())
DATA = ROOT / CFG["data"]["path"]
BASE_OUT = ROOT / CFG["output"]["base_directory"]
OUT = BASE_OUT / "w1_exact"
OUT.mkdir(parents=True, exist_ok=True)
MANIFEST = ROOT / CFG["sampling"]["manifest"]
H13_CFG = ROOT / CFG["sampling"]["h13_config"]
spec = importlib.util.spec_from_file_location("h8", ROOT / CFG["cache"]["h8_runner"])
h8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h8)

N = int(CFG["data"]["expected_row_groups"])
NW = int(CFG["data"]["windows_per_group"])
ROWS = int(CFG["data"]["rows_per_group"])
W = int(CFG["data"]["window_rows"])
FIELDS = [f"i{u}_dv{c}" for u in (0, 1) for c in range(4)]
SEED = int(CFG["experiment"]["seed"])
K = 2
DIMS = 400
CHANNELS = 4


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_group(pf, g):
    t = pf.read_row_group(int(g), columns=FIELDS, use_threads=True)
    x = np.column_stack([t[c].to_numpy(zero_copy_only=False) for c in FIELDS]).astype(np.float32)
    assert x.shape == (ROWS, 8) and np.isfinite(x).all()
    return x


def profile_windows(windows, unit):
    """Raw [window,100,8] → sorted [window,4,100] for one instrument."""
    a = np.asarray(windows, dtype=np.float32)[:, :, unit * 4:(unit + 1) * 4]
    return np.sort(a.transpose(0, 2, 1), axis=2)


def window_profiles_at_endpoints(x, endpoints, unit):
    ends = np.asarray(endpoints, dtype=np.int64)
    assert np.all((ends >= W - 1) & (ends < ROWS))
    view = np.lib.stride_tricks.sliding_window_view(x, W, axis=0)
    return profile_windows(view[ends - (W - 1)].transpose(0, 2, 1), unit)


def group_mse(x):
    d = np.diff(x.astype(np.float64), axis=0)
    return np.mean(d * d, axis=0)


def derive_scales(group_ms):
    groups = np.arange(N, dtype=np.int64)
    fold = groups % 5
    cv = np.empty((5, 2, 4), dtype=np.float64)
    for f in range(5):
        cv[f] = np.sqrt(group_ms[fold != f].mean(axis=0).reshape(2, 4))
    split = N // 2  # H13 A=0..5302 (5,303 groups), B=5303..10606.
    A = np.sqrt(group_ms[:split].mean(axis=0).reshape(2, 4))
    B = np.sqrt(group_ms[split:].mean(axis=0).reshape(2, 4))
    assert np.isfinite(cv).all() and (cv > 0).all() and (A > 0).all() and (B > 0).all()
    return cv, np.stack([A, B])


def read_manifest():
    with MANIFEST.open(newline="") as f:
        return list(csv.DictReader(f))


def manifest_rows(rows, scope, fold, arm, object_type):
    out = []
    for r in rows:
        if r["scope"] != scope or r["arm"] != arm or r["object_type"] != object_type:
            continue
        if fold is None:
            if r["fold"] not in ("", "None", "null"):
                continue
        elif int(r["fold"]) != int(fold):
            continue
        out.append((int(r["row_group_index"]), int(r["window_index_or_endpoint"])))
    return out


def flat_ids(keys):
    return np.asarray([g * NW + i for g, i in keys], dtype=np.int64)


def profile_manifest_nonoverlap(rows, scope, fold, arm, object_type):
    keys = manifest_rows(rows, scope, fold, arm, object_type)
    ids = flat_ids(keys)
    assert len(ids), (scope, fold, arm, object_type)
    return ids, keys


def profile_manifest_overlap(pf, keys, unit):
    # Keys contain (row_group, endpoint); preserve H13 manifest order.
    by_group = {}
    for g, endpoint in keys:
        by_group.setdefault(g, []).append(endpoint)
    chunks = []
    for g, endpoints in by_group.items():
        x = read_group(pf, g)
        chunks.append(window_profiles_at_endpoints(x, endpoints, unit))
    return np.concatenate(chunks, axis=0)


def transform(profiles, scales):
    a = np.asarray(profiles, dtype=np.float64)
    return (a / np.asarray(scales, dtype=np.float64)[None, :, None]).reshape(len(a), DIMS)


def distance_matrix(profiles, scales):
    z = transform(profiles, scales)
    return cdist(z, z, metric="cityblock") / DIMS


def fit_model(Xarm, scales, seed, split, unit, arm, train_keys):
    z = transform(Xarm, scales)
    D = cdist(z, z, metric="cityblock") / DIMS
    medoid_positions, fit_labels, loss = h8.kmedoids(D, K, seed, starts=3, max_iter=30)
    medoids = np.asarray(Xarm[medoid_positions], dtype=np.float32).copy()
    model = {
        "medoids": medoids, "scales": np.asarray(scales, dtype=np.float64),
        "seed": int(seed), "split": split, "unit": int(unit), "arm": arm,
        "medoid_positions": np.asarray(medoid_positions, dtype=np.int64),
        "fit_loss": float(loss), "fit_labels": fit_labels,
    }
    return model


def predict_profiles(profiles, model, chunk_size=25_000):
    n = len(profiles)
    labels = np.empty(n, dtype=np.int8)
    distances = np.empty(n, dtype=np.float32)
    med = transform(model["medoids"], model["scales"])
    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        q = transform(profiles[start:stop], model["scales"])
        d = cdist(q, med, metric="cityblock") / DIMS
        labels[start:stop] = d.argmin(axis=1)
        distances[start:stop] = d.min(axis=1).astype(np.float32)
    return labels, distances

def predict_ids(profiles, object_ids, unit, model, chunk_size=25_000):
    ids = np.asarray(object_ids, dtype=np.int64)
    labels = np.empty(len(ids), dtype=np.int8)
    distances = np.empty(len(ids), dtype=np.float32)
    med = transform(model["medoids"], model["scales"])
    for start in range(0, len(ids), chunk_size):
        stop = min(start + chunk_size, len(ids))
        q = transform(profiles[ids[start:stop], unit], model["scales"])
        d = cdist(q, med, metric="cityblock") / DIMS
        labels[start:stop] = d.argmin(axis=1)
        distances[start:stop] = d.min(axis=1).astype(np.float32)
    return labels, distances


def align(reference, other):
    c = np.zeros((2, 2), dtype=np.int64)
    np.add.at(c, (reference.astype(int), other.astype(int)), 1)
    r, col = linear_sum_assignment(-c)
    mapping = {int(j): int(i) for i, j in zip(r, col)}
    return mapping, np.asarray([mapping[int(v)] for v in other], dtype=np.int8)


def silhouette_for(profiles, labels, scales):
    if len(np.unique(labels)) < 2:
        return None
    return float(silhouette_score(distance_matrix(profiles, scales), labels, metric="precomputed"))


def occupancy(labels):
    c = np.bincount(np.asarray(labels, dtype=int), minlength=2) / len(labels)
    return float(c[0]), float(c[1])

def medoid_geometry_rows(split, unit, nonoverlap, overlap, scales):
    """Distances are comparable only because both medoid sets share this split scale."""
    med = {"nonoverlap": nonoverlap["medoids"], "overlap": overlap["medoids"]}
    rows = []
    within = {}
    for arm in ("nonoverlap", "overlap"):
        d = cdist(transform(med[arm], scales), transform(med[arm], scales), metric="cityblock") / DIMS
        within[arm] = float(d[0, 1])
        rows.append({"split":split,"unit":unit,"quantity":"within_arm_medoid_separation",
                     "arm":arm,"value":within[arm],"metric":"exact marginal W1; shared split-specific channel RMS scales"})
    cross = cdist(transform(med["nonoverlap"], scales), transform(med["overlap"], scales), metric="cityblock") / DIMS
    rr, cc = linear_sum_assignment(cross)
    matched = cross[rr,cc]
    rows.append({"split":split,"unit":unit,"quantity":"cross_arm_min_permutation_total_displacement",
                 "arm":"nonoverlap_vs_overlap","value":float(matched.sum()),
                 "metric":"Hungarian minimum total pairwise medoid W1 under shared split-specific channel RMS scales"})
    rows.append({"split":split,"unit":unit,"quantity":"cross_arm_min_permutation_mean_displacement",
                 "arm":"nonoverlap_vs_overlap","value":float(matched.mean()),
                 "metric":"Hungarian minimum mean pairwise medoid W1 under shared split-specific channel RMS scales"})
    return rows


def add_eval(rows, split, fold, unit, scope, arm, labels, dist, sil):
    c0, c1 = occupancy(labels)
    rows.append({
        "split": split, "fold": fold, "unit": f"i{unit}", "eval_scope": scope, "arm": arm,
        "n_eval": int(len(labels)), "cluster0_share": c0, "cluster1_share": c1,
        "nearest_medoid_mean": float(np.mean(dist)), "nearest_medoid_median": float(np.median(dist)),
        "silhouette_sample": sil,
    })


def write_csv(path, rows):
    if not rows:
        return
    fields = sorted(set().union(*(r.keys() for r in rows)))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def build_profiles_and_group_mse(pf, path):
    profiles = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(N * NW, 2, 4, W))
    mses = np.empty((N, 8), dtype=np.float64)
    for g in range(N):
        x = read_group(pf, g)
        mses[g] = group_mse(x)
        windows = x.reshape(NW, W, 8).transpose(0, 2, 1).reshape(NW, 2, 4, W)
        profiles[g * NW:(g + 1) * NW] = np.sort(windows, axis=-1)
        if (g + 1) % 500 == 0 or g + 1 == N:
            profiles.flush()
            print(f"sorted-profile source pass {g+1}/{N}", flush=True)
    profiles.flush()
    return profiles, mses


def rolling_profiles_for_keys(pf, keys, unit):
    return profile_manifest_overlap(pf, keys, unit)


def main():
    started = time.time()
    source_hash = sha(DATA)
    assert source_hash == CFG["data"]["expected_sha256"]
    pf = pq.ParquetFile(DATA)
    assert pf.metadata.num_row_groups == N
    h13_rows = read_manifest()
    assert len(h13_rows) > 0
    h13_cfg = yaml.safe_load(H13_CFG.read_text())
    assert h13_cfg["data"]["expected_sha256"] == source_hash
    assert sha(MANIFEST) == CFG["sampling"]["manifest_sha256"]
    # Snapshot exact input IDs; never resample or edit H13 manifest.
    shutil.copy2(MANIFEST, OUT / "sample_manifest.csv")
    temp_profiles_path = OUT / "_sorted_profiles.tmp.npy"
    print("building exact raw sorted profiles and train-scale sufficient statistics", flush=True)
    profiles, group_ms = build_profiles_and_group_mse(pf, temp_profiles_path)
    scales_cv, scales_ab = derive_scales(group_ms)
    np.save(OUT / "scales_cv.npy", scales_cv)
    np.save(OUT / "scales_ab.npy", scales_ab)
    group = np.arange(N, dtype=np.int64)
    fold_ids = group % 5
    fold_counts = np.bincount(fold_ids, minlength=5)
    np.save(OUT / "group_increment_mse.npy", group_ms)
    fold_rows = []
    for f in range(5):
        fold_rows.append({"fold": f, "train_row_groups": int(N-fold_counts[f]),
                          "test_row_groups": int(fold_counts[f]),
                          "train_nonoverlap_windows": int((N-fold_counts[f])*NW),
                          "test_nonoverlap_windows": int(fold_counts[f]*NW),
                          **{f"i{u}_dv{c}_scale": float(scales_cv[f,u,c]) for u in (0,1) for c in range(4)}})
    write_csv(OUT / "fold_scales_and_counts.csv", fold_rows)

    cv_metrics, cv_agreement, fit_metrics, medoid_geometry = [], [], [], []
    models = {}
    model_meta = []
    medoid_store = {}
    for f in range(5):
        test_groups = np.flatnonzero(fold_ids == f)
        test_ids = (test_groups[:, None] * NW + np.arange(NW)).reshape(-1)
        primary_keys = manifest_rows(h13_rows, "cv", f, "shared", "primary_silhouette_sample")
        primary_ids = flat_ids(primary_keys)
        assert len(primary_ids) == 1000
        primary_profiles = profiles[primary_ids]
        rolling_keys = manifest_rows(h13_rows, "cv", f, "shared", "rolling_silhouette_sample")
        assert len(rolling_keys) == 1000
        rolling_labels_by_unit = {}
        primary_labels_by_unit = {}
        for u in (0, 1):
            scale = scales_cv[f, u]
            fitted = {}
            for arm in ("nonoverlap", "overlap"):
                if arm == "nonoverlap":
                    fit_ids, train_keys = profile_manifest_nonoverlap(h13_rows, "cv", f, arm, "train_nonoverlap")
                    Xarm = profiles[fit_ids, u]
                else:
                    train_keys = manifest_rows(h13_rows, "cv", f, arm, "train_overlap")
                    assert len(train_keys) == 5000
                    Xarm = profile_manifest_overlap(pf, train_keys, u)
                assert len(Xarm) == 5000
                seed = SEED + f
                model = fit_model(Xarm, scale, seed, f"cv_f{f}", u, arm, train_keys)
                fitted[arm] = model
                models[(f"cv_f{f}",u,arm)] = model
                medoid_key = f"cv_f{f}_i{u}_{arm}"
                medoid_store[medoid_key] = model["medoids"]
                fit_c0, fit_c1 = occupancy(model["fit_labels"])
                fit_metrics.append({"split": f"cv_f{f}", "unit": f"i{u}", "arm": arm,
                                    "fit_objects": len(Xarm), "seed": seed, "fit_loss": model["fit_loss"],
                                    "fit_mean_distance": model["fit_loss"]/len(Xarm),
                                    "fit_cluster0_share": fit_c0, "fit_cluster1_share": fit_c1})
                model_meta.append({
                    "model_id": medoid_key, "split": f"cv_f{f}", "unit": f"i{u}", "arm": arm,
                    "seed": int(seed), "k": 2, "restarts": 3, "max_iterations": 30,
                    "distance": "mean across four dv channels of empirical W1 over 100 sorted raw values, divided channelwise by train-only RMS increment; implemented as cityblock/400",
                    "scales": scale.tolist(), "medoid_npz_key": medoid_key,
                    "medoid_training_positions": model["medoid_positions"].tolist(),
                    "training_manifest_ids": train_keys,
                    "fit_loss": model["fit_loss"],
                })
            lab_non, d_non = predict_ids(profiles, test_ids, u, fitted["nonoverlap"])
            lab_ov, d_ov = predict_ids(profiles, test_ids, u, fitted["overlap"])
            p_non, _ = predict_profiles(primary_profiles[:,u], fitted["nonoverlap"])
            p_ov, _ = predict_profiles(primary_profiles[:,u], fitted["overlap"])
            primary_labels_by_unit[u] = (p_non, p_ov)
            sil_non = silhouette_for(primary_profiles[:,u], p_non, scale)
            sil_ov = silhouette_for(primary_profiles[:,u], p_ov, scale)
            add_eval(cv_metrics, "cv", f"f{f}", u, "nonoverlap_test", "nonoverlap", lab_non, d_non, sil_non)
            add_eval(cv_metrics, "cv", f"f{f}", u, "nonoverlap_test", "overlap", lab_ov, d_ov, sil_ov)
            mapping, aligned = align(lab_non, lab_ov)
            medoid_geometry.extend(medoid_geometry_rows(f"cv_f{f}", f"i{u}", fitted["nonoverlap"], fitted["overlap"], scale))
            cv_agreement.append({"split":"cv","fold":f,"unit":f"i{u}","eval_scope":"nonoverlap_test",
                                 "n_eval":len(lab_non),"ari":float(adjusted_rand_score(lab_non,lab_ov)),
                                 "nmi":float(normalized_mutual_info_score(lab_non,lab_ov)),
                                 "aligned_disagreement":float(np.mean(aligned != lab_non)),
                                 "overlap_label0_to_nonoverlap":mapping[0],"overlap_label1_to_nonoverlap":mapping[1]})
            # Preserve primary alignment mapping for rolling comparison.
            rolling_profiles = rolling_profiles_for_keys(pf, rolling_keys, u)
            rl_non, rd_non = predict_profiles(rolling_profiles, fitted["nonoverlap"])
            rl_ov, rd_ov = predict_profiles(rolling_profiles, fitted["overlap"])
            rs_non = silhouette_for(rolling_profiles, rl_non, scale)
            rs_ov = silhouette_for(rolling_profiles, rl_ov, scale)
            add_eval(cv_metrics, "cv", f"f{f}", u, "rolling_100x10", "nonoverlap", rl_non, rd_non, rs_non)
            add_eval(cv_metrics, "cv", f"f{f}", u, "rolling_100x10", "overlap", rl_ov, rd_ov, rs_ov)
            aligned_rolling = np.asarray([mapping[int(v)] for v in rl_ov], dtype=np.int8)
            cv_agreement.append({"split":"cv","fold":f,"unit":f"i{u}","eval_scope":"rolling_100x10",
                                 "n_eval":len(rl_non),"ari":float(adjusted_rand_score(rl_non,rl_ov)),
                                 "nmi":float(normalized_mutual_info_score(rl_non,rl_ov)),
                                 "aligned_disagreement_reusing_primary_map":float(np.mean(aligned_rolling != rl_non)),
                                 "overlap_label0_to_nonoverlap":mapping[0],"overlap_label1_to_nonoverlap":mapping[1]})
        print(f"CV fold {f+1}/5 complete", flush=True)

    # A/B fits and comparison on the exact B non-overlap objects from the H13 manifest.
    ab_metrics, ab_agreement = [], []
    ab_models = {}
    B_groups = np.arange(N//2, N, dtype=np.int64)
    B_ids = (B_groups[:,None] * NW + np.arange(NW)).reshape(-1)
    for half_name, half_index in (("A",0),("B",1)):
        for u in (0,1):
            scale = scales_ab[half_index,u]
            fit_models = {}
            for arm in ("nonoverlap","overlap"):
                objtype = f"{half_name}_train_nonoverlap" if arm=="nonoverlap" else f"{half_name}_train_overlap"
                train_keys = manifest_rows(h13_rows, f"ab_{half_name}", None, arm, objtype)
                if arm == "nonoverlap":
                    fit_ids = flat_ids(train_keys)
                    Xarm = profiles[fit_ids,u]
                else:
                    assert len(train_keys) == 5000
                    Xarm = profile_manifest_overlap(pf, train_keys, u)
                assert len(Xarm) == 5000
                seed = SEED + 21000 + half_index*10 + u
                model = fit_model(Xarm, scale, seed, f"ab_{half_name}", u, arm, train_keys)
                fit_models[arm] = model
                ab_models[(half_name,u,arm)] = model
                key = f"ab_{half_name}_i{u}_{arm}"
                medoid_store[key] = model["medoids"]
                fc0,fc1 = occupancy(model["fit_labels"])
                fit_metrics.append({"split":f"ab_{half_name}","unit":f"i{u}","arm":arm,"fit_objects":len(Xarm),
                                    "seed":seed,"fit_loss":model["fit_loss"],"fit_mean_distance":model["fit_loss"]/len(Xarm),
                                    "fit_cluster0_share":fc0,"fit_cluster1_share":fc1})
                model_meta.append({"model_id":key,"split":f"ab_{half_name}","unit":f"i{u}","arm":arm,
                                   "seed":int(seed),"k":2,"restarts":3,"max_iterations":30,
                                   "distance":"mean across four dv channels of empirical W1 over 100 sorted raw values, divided channelwise by train-only RMS increment; implemented as cityblock/400",
                                   "scales":scale.tolist(),"medoid_npz_key":key,
                                   "medoid_training_positions":model["medoid_positions"].tolist(),
                                   "training_manifest_ids":train_keys,"fit_loss":model["fit_loss"]})
                labels, dist = predict_ids(profiles, B_ids, u, model)
                c0,c1 = occupancy(labels)
                ab_metrics.append({"training_half":half_name,"unit":f"i{u}","arm":arm,"eval_scope":"full_B_nonoverlap",
                                   "n_eval":len(labels),"cluster0_share":c0,"cluster1_share":c1,
                                   "nearest_medoid_mean":float(dist.mean()),"nearest_medoid_median":float(np.median(dist))})
            if half_name == "A":
                medoid_geometry.extend(medoid_geometry_rows("ab_A", f"i{u}", fit_models["nonoverlap"], fit_models["overlap"], scale))
            print(f"A/B {half_name} models complete for i{u}", flush=True)
    for u in (0,1):
        predictions = {}
        for half in ("A","B"):
            model_scale = scales_ab[0 if half=="A" else 1,u]
            for arm in ("nonoverlap","overlap"):
                lab, _ = predict_ids(profiles, B_ids, u, ab_models[(half,u,arm)])
                predictions[(half,arm)] = lab
        for arm in ("nonoverlap","overlap"):
            ref, other = predictions[("A",arm)], predictions[("B",arm)]
            mapping, aligned = align(ref,other)
            ab_agreement.append({"unit":f"i{u}","comparison":f"A_{arm}_vs_B_{arm}_local_reference",
                                 "n_eval":len(ref),"ari":float(adjusted_rand_score(ref,other)),
                                 "nmi":float(normalized_mutual_info_score(ref,other)),
                                 "aligned_disagreement":float(np.mean(aligned!=ref)),
                                 "B_label0_to_A":mapping[0],"B_label1_to_A":mapping[1],
                                 "reference_note":"B-local refit is in-sample reference on these same B windows; not independent heldout/target prediction"})
        ref, other = predictions[("A","nonoverlap")], predictions[("A","overlap")]
        mapping, aligned = align(ref,other)
        ab_agreement.append({"unit":f"i{u}","comparison":"A_overlap_vs_A_nonoverlap_on_B",
                             "n_eval":len(ref),"ari":float(adjusted_rand_score(ref,other)),
                             "nmi":float(normalized_mutual_info_score(ref,other)),
                             "aligned_disagreement":float(np.mean(aligned!=ref)),
                             "overlap_label0_to_nonoverlap":mapping[0],"overlap_label1_to_nonoverlap":mapping[1],
                             "reference_note":"same B non-overlap objects, both predictions from A-fitted models"})

    write_csv(OUT/"cv_metrics.csv",cv_metrics)
    write_csv(OUT/"cv_arm_agreement.csv",cv_agreement)
    write_csv(OUT/"ab_transfer_metrics.csv",ab_metrics)
    write_csv(OUT/"ab_transfer_agreement.csv",ab_agreement)
    write_csv(OUT/"fit_metrics.csv",fit_metrics)
    write_csv(OUT/"medoid_geometry.csv",medoid_geometry)
    np.savez_compressed(OUT/"sorted_medoid_profiles.npz",**medoid_store)
    (OUT/"model_parameters.json").write_text(json.dumps({
        "source_sha256":source_hash,"sample_manifest_sha256":sha(MANIFEST),
        "model_count":len(model_meta),"models":model_meta,
        "geometry":"per instrument, four separate raw-dv marginal empirical distributions; channel-averaged exact W1 via sorted 100-value samples; channelwise frozen train-only RMS increment scales; no coordinate centering/standardization; not a joint 4D distribution metric"
    },indent=2)+"\n")
    shutil.copy2(MANIFEST,OUT/"sample_manifest.csv")
    summary = {
        "status":"complete","source_sha256":source_hash,"source_fields_read":FIELDS,
        "targets_valid_is_scored_read":False,"row_group_count":N,"rows_per_group":ROWS,
        "fold_rule":"int64(row_group_index) % 5","fold_row_group_counts":fold_counts.tolist(),
        "fold_window_counts":(fold_counts*NW).tolist(),"fold_cv_scales_shape":list(scales_cv.shape),
        "ab_scales_shape":list(scales_ab.shape),"scales_train_only":True,
        "distance":"d(A,B)=mean_{c=0..3}(mean(abs(sort(A[c])-sort(B[c])))/RMS_scale[c]); exact equal-weight empirical W1 per channel; no mean/std coordinate standardization; marginal/channel-averaged metric, not a joint 4D distribution distance",
        "H13_sample_manifest_reused_exactly":True,"sample_manifest_sha256":sha(MANIFEST),
        "ab_split":"A row groups 0..5302; B row groups 5303..10606; row_group_index halves are not chronology",
        "ab_reference_caveat":"B-local refit agreement is in-sample reference agreement on same B windows, not independent heldout validation or target prediction; fit windows overlap in source rows/groups with evaluation",
        "rolling_sample":"same H13 100 heldout groups x 10 consecutive endpoints per fold; endpoint-only windows [t-99,t]",
        "overlap_arm":"50 consecutive step-1 endpoint windows per same 100 training row groups; not exhaustive rolling pool",
        "runtime_seconds":time.time()-started,"outputs":["cv_metrics.csv","cv_arm_agreement.csv","ab_transfer_metrics.csv","ab_transfer_agreement.csv","fit_metrics.csv","medoid_geometry.csv","fold_scales_and_counts.csv","scales_cv.npy","scales_ab.npy","sorted_medoid_profiles.npz","model_parameters.json","sample_manifest.csv"]
    }
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    # Keep compact derived parameters and metrics; remove the 6.3-GiB transient cache.
    del profiles
    temp_profiles_path.unlink(missing_ok=True)
    (OUT/"group_increment_mse.npy").unlink(missing_ok=True)
    print(json.dumps(summary,indent=2),flush=True)


def smoke():
    pf = pq.ParquetFile(DATA)
    rows = read_manifest()
    path = OUT / "_smoke_profiles.tmp.npy"
    profiles = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(N*NW,2,4,W))
    for g in (0,1,2,3,4,5,6,7,8,9):
        x=read_group(pf,g); profiles[g*NW:(g+1)*NW]=np.sort(x.reshape(NW,W,8).transpose(0,2,1).reshape(NW,2,4,W),axis=-1)
    # Only exercise code-level geometry and object shapes; the full scale pass follows.
    f=0; u=0; cvkeys=manifest_rows(rows,"cv",f,"nonoverlap","train_nonoverlap")
    ovkeys=manifest_rows(rows,"cv",f,"overlap","train_overlap")
    assert len(cvkeys)==len(ovkeys)==5000
    rng=np.random.default_rng(SEED); toy=np.sort(rng.normal(size=(500,4,100)),axis=-1).astype(np.float32)
    scale=np.ones(4); D=distance_matrix(toy,scale); assert D.shape==(500,500) and np.allclose(D,D.T)
    m,l,loss=h8.kmedoids(D,2,SEED,starts=3,max_iter=30)
    q=cdist(transform(toy[:7],scale),transform(toy[m],scale),metric="cityblock")/DIMS
    assert q.shape==(7,2) and q.argmin(1).shape==(7,)
    assert (N//2)==5303
    del profiles; path.unlink(missing_ok=True)
    print(json.dumps({"status":"smoke_pass","cv0_fit_manifest_count":len(cvkeys),"cv0_overlap_manifest_count":len(ovkeys),
                      "distance_matrix_shape":list(D.shape),"prediction_matrix_shape":list(q.shape),"nearest_labels_shape":[7],
                      "ab_cut":N//2,"expected_A_groups":[0,5302],"expected_B_groups":[5303,10606]},indent=2))


def pilot():
    pf = pq.ParquetFile(DATA)
    scales = np.ones((4,),dtype=float)
    chosen = [0,5303,N-1]
    all_profiles=[]
    t0=time.perf_counter()
    for g in chosen:
        x=read_group(pf,g)
        all_profiles.append(profile_windows(x.reshape(NW,W,8),0))
    extract=time.perf_counter()-t0
    z=np.concatenate(all_profiles)[:500]
    t1=time.perf_counter(); D=distance_matrix(z,scales); fit_matrix=time.perf_counter()-t1
    h8.kmedoids(D,2,SEED,starts=3,max_iter=30)
    print(json.dumps({"groups":chosen,"profile_count":len(z),"extract_and_sort_seconds":extract,
                      "exact_500x500_seconds":fit_matrix,"matrix_bytes":int(D.nbytes)},indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    if args.pilot: pilot()
    elif args.smoke: smoke()
    else: main()
