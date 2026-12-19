"""추가 분석: 부모·자식 제한 Ablation, 엔트로피 기준, LicketySPLIT 비교, 클래스 수·변수 수 분리, 새 독립 검증.

docs/analysis/follow_up/<실험>/ 의 macro_f1_by_dataset.csv 와 summary_resources.csv 를 읽는다
(없으면 results 브랜치의 reports/<실험>/). 지니 기준 결과는 exp_all_search_ind_a(cart), exp_all_search_ind_c(lldt).

    python scripts/ana_future_work.py

데이터셋 단위 비교: 평균 차이(%p), 95% bootstrap 신뢰구간(데이터셋 재표집 10,000회, seed 0),
데이터셋별 차이의 중앙값, 승-패, Wilcoxon 부호 순위 검정(보정 전 p).
새 독립 검증의 단측 검정만 사전에 고정한 확증 검정이고, 나머지는 탐색적 분석이다.
"""

import argparse
import io
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


LOCAL = Path(__file__).resolve().parent.parent / "docs" / "analysis" / "follow_up"


def read(ref, exp, file):
    """docs/analysis/follow_up/ 에 저장된 결과를 먼저 읽고, 없으면 results 브랜치의 보고서를 읽는다."""
    local = LOCAL / exp / file
    if local.exists():
        return pd.read_csv(local)
    out = subprocess.run(["git", "show", f"{ref}:reports/{exp}/{file}"], capture_output=True, text=True)
    return pd.read_csv(io.StringIO(out.stdout)) if out.returncode == 0 else None


def compare(a, b, label):
    """a − b (%p), 같은 데이터셋끼리."""
    d = (a - b).dropna() * 100
    rng = np.random.default_rng(0)
    boot = rng.choice(d.values, size=(10000, len(d)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    nz = d[d != 0]
    p = stats.wilcoxon(nz).pvalue if len(nz) > 0 else float("nan")
    print(f"| {label} | {len(d)} | {d.mean():+.2f} | [{lo:+.2f}, {hi:+.2f}] | {d.median():+.2f} | "
          f"{(d > 0).sum()}-{(d < 0).sum()} | {p:.3f} |")
    return d


HEAD = "| 비교 | 데이터셋 | 평균 차이(%p) | 95% CI | 중앙값 | 승-패 | p (보정 전) |\n|---|---|---|---|---|---|---|"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="origin/results")
    r = ap.parse_args().ref

    gini_a = read(r, "exp_all_search_ind_a", "macro_f1_by_dataset.csv").set_index("dataset")
    gini_c = read(r, "exp_all_search_ind_c", "macro_f1_by_dataset.csv").set_index("dataset")
    cart, lldt = gini_a["cart"], gini_c["lldt"]
    print("## 기준: 지니 LLDT − CART (논문 값 재현 확인)\n" + HEAD)
    compare(lldt, cart, "LLDT − CART (지니)")

    ent = read(r, "exp_entropy_ind", "macro_f1_by_dataset.csv")
    if ent is not None:
        ent = ent.set_index("dataset")
        print("\n## 1. 엔트로피 기준\n" + HEAD)
        compare(ent["lldt_entropy"], ent["cart_entropy"], "LLDT − CART (엔트로피)")
        compare(ent["cart_entropy"], cart, "CART 엔트로피 − 지니")
        compare(ent["lldt_entropy"], lldt, "LLDT 엔트로피 − 지니")
        print(f"\n평균 Macro-F1: CART_E {ent['cart_entropy'].mean():.4f}, LLDT_E {ent['lldt_entropy'].mean():.4f}, "
              f"CART {cart.mean():.4f}, LLDT {lldt.mean():.4f}")
    else:
        print("\n(exp_entropy_ind 결과 없음)")

    for sp_exp in ("exp_split_bin_ind", "exp_split_ind"):
      sp = read(r, sp_exp, "macro_f1_by_dataset.csv")
      if sp is not None:
        sp = sp.set_index("dataset")["licketysplit"]
        ds = sp.index
        print(f"\n## 2. LicketySPLIT 비교 ({sp_exp}, {len(ds)}종)\n" + HEAD)
        compare(lldt[ds], sp, "LLDT − LicketySPLIT")
        compare(sp, cart[ds], "LicketySPLIT − CART")
        compare(lldt[ds], cart[ds], "LLDT − CART (같은 데이터셋)")
        print(f"\n평균 Macro-F1: LicketySPLIT {sp.mean():.4f}, LLDT {lldt[ds].mean():.4f}, CART {cart[ds].mean():.4f}")
        sp_bin = read(r, "exp_split_bin_ind", "macro_f1_by_dataset.csv")
        if sp_exp == "exp_split_ind" and sp_bin is not None:
            multi = [d for d in ds if d not in set(sp_bin["dataset"])]
            print(f"\n### 다중 클래스 {len(multi)}종만\n" + HEAD)
            compare(lldt[multi], sp[multi], "LLDT − LicketySPLIT")
            compare(sp[multi], cart[multi], "LicketySPLIT − CART")
            compare(lldt[multi], cart[multi], "LLDT − CART")
        res_s = read(r, sp_exp, "summary_resources.csv")
        res_a = read(r, "exp_all_search_ind_a", "summary_resources.csv")
        res_c = read(r, "exp_all_search_ind_c", "summary_resources.csv")
        if res_s is not None and res_a is not None and res_c is not None:
            pick = lambda df, m, col: df[(df.model == m) & (df.imbalance == "none")].set_index("dataset")[col].reindex(ds)
            leaves = lambda df, m: pick(df, m, "n_leaves")
            depth = lambda df, m: pick(df, m, "depth")
            lc, ll, ls = leaves(res_a, "cart"), leaves(res_c, "lldt"), leaves(res_s, "licketysplit")
            print(f"잎 수, CART 대비 데이터셋별 중앙값: LLDT {np.median(ll / lc):.2f}배, LicketySPLIT {np.median(ls / lc):.2f}배")
            print(f"평균 깊이: CART {depth(res_a, 'cart').mean():.2f}, LLDT {depth(res_c, 'lldt').mean():.2f}, "
                  f"LicketySPLIT {depth(res_s, 'licketysplit').mean():.2f}")
            t = lambda df, m: pick(df, m, "fit_wall_s")
            ratio = t(res_s, "licketysplit") / t(res_c, "lldt")
            line = f"학습 시간, LLDT 대비 데이터셋별 중앙값: LicketySPLIT {ratio.median():.1f}배"
            if sp_exp == "exp_split_ind" and sp_bin is not None:
                line += f" (이진 {ratio[~ratio.index.isin(multi)].median():.1f}배, 다중 클래스 {ratio[multi].median():.1f}배)"
            print(line + ". 핵심 탐색은 C++, LLDT는 Python 구현이라 참고용")
      else:
        print(f"\n({sp_exp} 결과 없음)")

    cf = read(r, "exp_cls_feat_ind", "macro_f1_by_dataset.csv")
    if cf is not None:
        cf = cf.set_index("dataset")
        delta_new = (cf["lldt"] - cf["cart"]) * 100
        delta_org = (lldt - cart) * 100
        print("\n## 3. 클래스 수·변수 수 분리 (같은 데이터셋의 원본 대 변형, LLDT − CART %p)")
        for suffix, title in [("_bin", "다중 클래스 → 이진 (변수 그대로)"), ("_p16", "변수 30개 이상 → 16개 (클래스 그대로)")]:
            rows = [(k[: -len(suffix)], delta_org[k[: -len(suffix)]], v) for k, v in delta_new.items() if k.endswith(suffix)]
            t = pd.DataFrame(rows, columns=["dataset", "orig", "variant"]).set_index("dataset")
            nz = (t.orig - t.variant)[lambda s: s != 0]
            p = stats.wilcoxon(nz).pvalue if len(nz) else float("nan")
            print(f"\n### {title}: {len(t)}종")
            print(f"원본 평균 {t.orig.mean():+.2f}, 변형 평균 {t.variant.mean():+.2f}, "
                  f"원본이 더 큰 데이터셋 {(t.orig > t.variant).sum()}/{len(t)}, 짝지은 Wilcoxon p = {p:.3f}")
            print(f"변형에서 LLDT 승-패 {(t.variant > 0).sum()}-{(t.variant < 0).sum()}")
            print(t.round(2).to_string())
    else:
        print("\n(exp_cls_feat_ind 결과 없음)")

    ab = read(r, "exp_ablation_limits_ind", "macro_f1_by_dataset.csv")
    if ab is not None:
        ab = ab.set_index("dataset")
        full_f1, full_res = [], []
        for b in "abcdefgh":
            f = read(r, f"exp_full_la_ind_{b}", "macro_f1_by_dataset.csv")
            s = read(r, f"exp_full_la_ind_{b}", "summary_resources.csv")
            if f is not None:
                full_f1.append(f.set_index("dataset"))
            if s is not None:
                full_res.append(s)
        full = pd.concat(full_f1)["lldt_full"]
        print("\n## 4. 부모 후보 제한·자식 변수 제한 Ablation (Macro-F1)\n" + HEAD)
        compare(full, cart, "전체 Look-ahead − CART (자식 이득 효과)")
        compare(ab["lldt_parent_only"], full, "부모 후보만 제한 − 전체")
        compare(ab["lldt_child_only"], full, "자식 변수만 제한 − 전체")
        compare(ab["lldt"], ab["lldt_parent_only"], "LLDT − 부모 후보만 제한")
        compare(ab["lldt"], ab["lldt_child_only"], "LLDT − 자식 변수만 제한")
        compare(ab["lldt"], cart, "LLDT(이번 실행) − CART")
        res_ab = read(r, "exp_ablation_limits_ind", "summary_resources.csv")
        res_a = read(r, "exp_all_search_ind_a", "summary_resources.csv")
        if res_ab is not None and res_a is not None:
            col = lambda df, m, c: df[df.model == m].set_index("dataset")[c]
            fr = pd.concat(full_res)
            ev_c = col(res_a, "cart", "split_eval_count")
            print("\n분할 평가 수(CART 대비 데이터셋별 중앙값)와 학습 시간(같은 실험의 LLDT 대비 중앙값)")
            for m in ("lldt", "lldt_parent_only", "lldt_child_only"):
                ev = np.median(col(res_ab, m, "split_eval_count") / ev_c)
                tm = np.median(col(res_ab, m, "fit_wall_s") / col(res_ab, "lldt", "fit_wall_s"))
                print(f"  {m}: 분할 평가 {ev:.2f}배, 시간 LLDT 대비 {tm:.2f}배")
            ev_f = np.median(col(fr, "lldt_full", "split_eval_count") / ev_c)
            tm_f = np.median(col(fr, "lldt_full", "fit_wall_s") / col(fr, "lldt", "fit_wall_s"))
            print(f"  lldt_full: 분할 평가 {ev_f:.2f}배, 시간 LLDT 대비 {tm_f:.2f}배 (exp_full_la_ind 안의 LLDT 기준)")
    else:
        print("\n(exp_ablation_limits_ind 결과 없음)")

    tb = read(r, "exp_tabbench_val", "macro_f1_by_dataset.csv")
    if tb is not None:
        tb = tb.set_index("dataset")
        print("\n## 5. 새 독립 검증 (벤치마크 16종, 사전 고정 가설: LLDT − CART > 0)\n" + HEAD)
        d = compare(tb["lldt"], tb["cart"], "LLDT − CART (새 16종)")
        nz = d[d != 0]
        p1 = stats.wilcoxon(nz, alternative="greater").pvalue if len(nz) > 0 else float("nan")
        print(f"  확증 검정(사전 고정, 단측 Wilcoxon): p = {p1:.4f} → {'지지' if p1 < 0.05 else '지지 안 됨'} (α = 0.05)")
        res = read(r, "exp_tabbench_val", "summary_resources.csv")
        if res is not None:
            res = res[res["imbalance"] == "none"].pivot(index="dataset", columns="model", values="fit_wall_s")
            ratio = res["lldt"] / res["cart"]
            print(f"  학습 시간 LLDT/CART 중앙값 {ratio.median():.2f}배 (최소 {ratio.min():.2f}, 최대 {ratio.max():.2f})")
    else:
        print("\n(exp_tabbench_val 결과 없음)")


if __name__ == "__main__":
    main()
