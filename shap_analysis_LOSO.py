"""
SHAP analysis aggregated across all LOSO folds (SVM, bestk_sweep).

For each classifier, computes SHAP values independently on each of the 25
LOSO folds' held-out test segments, using that fold's own fitted pipeline,
and concatenates the results into a single aggregated analysis — as if all
25 held-out subjects were evaluated together.

Aggregation needs the SAME feature columns in every fold. For the SVM in
'bestk_sweep' mode, the selector chose the Morlet similarity of EGG2 and EGG3
in all 25 folds, but ONE fold also kept the Morlet similarity of EGG4. With
RESTRICT_TO_COMMON_FEATURES = True (default) the SHAP values are still computed
with each fold's own model and ALL the features that model used, and then only
the columns selected in every fold are kept (the extra feature's contribution
is discarded; SHAP values are additive per feature, so the remaining ones are
unchanged). With RESTRICT_TO_COMMON_FEATURES = False, a model whose selected
columns differ across folds is skipped with a warning, as before.

SHAP is computed on the SEGMENT-level model output, so it does not depend on
the participant-level decision rule (>50 % of segments pathological).
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import shap
import seaborn as sns

# ------------------------------------------------------------------------------------------------------------------- #
# configuration
# ------------------------------------------------------------------------------------------------------------------- #

_HERE          = os.path.dirname(os.path.abspath(__file__))
LOSO_SAVE_DIR  = os.path.join(_HERE, "loso_results_out_NaN_uniforme_50")   # SAVE_DIR do loso_evaluation.py
SAVE_DIR       = os.path.join(_HERE, "shap_analysis_loso_SVM_50")

# 'full' ou 'bestk_sweep' — corresponde ao mode_slug usado no LOSO
MODE_SLUG = "bestk_sweep"

TOP_N = 20
MODELS_TO_ANALYSE = ["SVM"]   # nome da pasta do modelo; None = todos os disponíveis

KERNEL_EXPLAINER_NSAMPLES = None   # None = fórmula adaptativa

# True : keep only the features selected in EVERY fold (see module docstring)
# False: skip the model if the selected features differ between folds
RESTRICT_TO_COMMON_FEATURES = True

N_SUBJECTS = 25


# ------------------------------------------------------------------------------------------------------------------- #
# public functions
# ------------------------------------------------------------------------------------------------------------------- #

def run() -> None:
    print(f"\n{'='*60}")
    print(f"  SHAP analysis agregada — LOSO [{MODE_SLUG}]")
    print(f"{'='*60}\n")

    os.makedirs(SAVE_DIR, exist_ok=True)

    models_root = os.path.join(LOSO_SAVE_DIR, MODE_SLUG, "saved_models")
    shared_root = os.path.join(models_root, "_shared")

    if not os.path.isdir(models_root):
        raise FileNotFoundError(f"Não encontrado: {models_root}")

    # descobre os nomes de modelo a partir das subpastas existentes
    available_models = sorted(
        d for d in os.listdir(models_root)
        if os.path.isdir(os.path.join(models_root, d)) and d != "_shared"
    )
    models = MODELS_TO_ANALYSE or available_models

    # descobre os folds a partir das pastas em _shared
    fold_dirs = sorted(
        d for d in os.listdir(shared_root)
        if os.path.isdir(os.path.join(shared_root, d))
    )
    print(f"[info] {len(fold_dirs)} folds encontrados em {shared_root}")

    # carregado UMA vez (usado como background do KernelExplainer)
    df_features = joblib.load(os.path.join(_HERE, "saved_models_out_NaN", "df_features.joblib"))

    for model_name in models:
        print(f"\n{'─'*55}")
        print(f"  {model_name}")
        print(f"{'─'*55}")

        model_dir = os.path.join(models_root, model_name)
        folds = _load_folds(model_dir, shared_root, fold_dirs)
        if not folds:
            print(f"  [WARN] Nenhum fold válido encontrado para {model_name}")
            continue

        # ── features usadas na agregação ──────────────────────────────────
        features_used = _features_for_aggregation(folds, model_name)
        if features_used is None:
            continue

        all_shap_values, all_X_test, all_y_test = [], [], []

        for f in folds:
            pipeline, columns, selected = f["pipeline"], f["columns"], f["selected"]
            preprocessor = pipeline[:-1]    # tudo menos o classificador (inclui o selector)
            clf = pipeline.named_steps["clf"]

            X_test_df = pd.DataFrame(
                preprocessor.transform(f["X_test"][columns].values.astype(float)),
                columns=selected,
            )

            # ── background do SHAP: treino deste fold (só KernelExplainer) ──
            X_train_df = None
            if "RandomForest" not in type(clf).__name__ and \
                    "LogisticRegression" not in type(clf).__name__:
                test_subject = f["test_subject"]
                df_train = df_features[df_features["subject_id"] != test_subject]
                X_train_df = pd.DataFrame(
                    preprocessor.transform(df_train[columns].values.astype(float)),
                    columns=selected,
                )

            # SHAP com TODAS as features que o modelo deste fold usou...
            _, shap_vals = _get_explainer(clf, X_train_df, X_test_df)
            if isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3:
                shap_vals = shap_vals[:, :, 1]

            # ...e só depois fica com as colunas comuns a todos os folds
            idx = [selected.index(c) for c in features_used]
            all_shap_values.append(shap_vals[:, idx])
            all_X_test.append(X_test_df[features_used])
            all_y_test.append(f["y_test"])

        # ── concatena todos os folds num único conjunto ───────────────────
        shap_values_agg = np.concatenate(all_shap_values, axis=0)
        X_test_agg       = pd.concat(all_X_test, axis=0, ignore_index=True)
        y_test_agg        = np.concatenate(all_y_test, axis=0)

        print(f"  [info] Agregado: {shap_values_agg.shape[0]} segmentos "
              f"de {len(all_shap_values)} folds, {shap_values_agg.shape[1]} features")

        _plot_summary(shap_values_agg, X_test_agg, model_name, SAVE_DIR, TOP_N)
        _plot_scatter_top(shap_values_agg, X_test_agg, y_test_agg, model_name, SAVE_DIR)

    print(f"\n[done] Plots agregados guardados em {SAVE_DIR}/")


# ------------------------------------------------------------------------------------------------------------------- #
# private functions
# ------------------------------------------------------------------------------------------------------------------- #

def _load_folds(model_dir: str, shared_root: str, fold_dirs: list) -> list:
    """Load pipeline, columns, test data and the columns really used by the classifier, per fold."""
    folds = []
    for fold_dir in fold_dirs:
        pipeline_path = os.path.join(model_dir, f"{fold_dir}_pipeline.joblib")
        if not os.path.exists(pipeline_path):
            print(f"  [SKIP] {fold_dir}: pipeline não encontrado")
            continue

        pipeline = joblib.load(pipeline_path)
        columns = joblib.load(os.path.join(shared_root, fold_dir, "columns.joblib"))
        testdata = joblib.load(os.path.join(shared_root, fold_dir, "testdata.joblib"))

        if "selector" in pipeline.named_steps:
            support = pipeline.named_steps["selector"].get_support()
            selected = [c for c, keep in zip(columns, support) if keep]
        else:
            selected = list(columns)

        folds.append({
            "tag": fold_dir,
            "test_subject": testdata.get("test_subject") or fold_dir.replace("fold_", ""),
            "pipeline": pipeline,
            "columns": columns,
            "selected": selected,
            "X_test": testdata["X_test"],
            "y_test": testdata["y_test"],
        })
    return folds


def _features_for_aggregation(folds: list, model_name: str):
    """Features kept in the aggregated analysis, or None if the model must be skipped."""
    reference = folds[0]["selected"]
    if all(f["selected"] == reference for f in folds):
        print(f"  [info] Mesmas {len(reference)} features em todos os {len(folds)} folds: {reference}")
        return reference

    if not RESTRICT_TO_COMMON_FEATURES:
        print(f"  [WARN] As colunas selecionadas variam entre folds para {model_name} em modo "
              f"'{MODE_SLUG}' — agregação direta não é válida. A saltar este modelo.")
        return None

    common = [c for c in reference if all(c in f["selected"] for f in folds)]
    if not common:
        print(f"  [WARN] Nenhuma feature é comum a todos os folds para {model_name}. A saltar.")
        return None

    print(f"  [info] Features comuns a todos os folds ({len(common)}): {common}")
    for f in folds:
        extra = [c for c in f["selected"] if c not in common]
        if extra:
            print(f"  [info] {f['tag']}: o modelo usou também {extra} — contribuição excluída da agregação")
    return common


def _get_explainer(clf, X_train_df, X_test_df):
    if "RandomForest" in type(clf).__name__:
        print(f"    [shap] TreeExplainer")
        explainer = shap.TreeExplainer(clf)
        shap_vals = explainer.shap_values(X_test_df)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]

    elif "LogisticRegression" in type(clf).__name__:
        print(f"    [shap] LinearExplainer")
        # LinearExplainer precisa de um background — usa o próprio X_test
        # como aproximação leve quando X_train_df não foi construído
        explainer = shap.LinearExplainer(clf, X_test_df)
        shap_vals = explainer.shap_values(X_test_df)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]

    else:
        # SVC só tem predict_proba se foi criado com probability=True; caso contrário
        # usa-se a decision_function (margem). A escolha é igual em todos os folds
        # porque o classificador é construído da mesma forma.
        if hasattr(clf, "predict_proba"):
            predict_fn = lambda x: clf.predict_proba(x)[:, 1]
            output = "predict_proba (probabilidade da classe patológica)"
        else:
            predict_fn = clf.decision_function
            output = "decision_function (margem; positivo = patológico)"
        print(f"    [shap] KernelExplainer — saída: {output}")

        explainer = shap.KernelExplainer(predict_fn, X_train_df)
        n_samples = KERNEL_EXPLAINER_NSAMPLES or (2 * X_test_df.shape[1] + 2048)
        shap_vals = explainer.shap_values(X_test_df, nsamples=n_samples)

    return explainer, shap_vals


def _plot_summary(shap_values, X_test_df, model_name, save_dir, top_n=20):
    plt.figure(figsize=(10, max(6, top_n * 0.4)))
    shap.summary_plot(
        shap_values, X_test_df,
        max_display=top_n, show=False, plot_type="dot",
    )
    plt.title(f"{model_name} — SHAP summary, aggregated across 25 LOSO folds "
              f"\nPositive SHAP → pathological  |  Negative SHAP → control",
              fontsize=10)
    plt.tight_layout()
    fname = os.path.join(save_dir, f"shap_summary_loso_{model_name.replace(' ', '_')}.png")
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [shap] Summary plot guardado → {fname}")


def _plot_scatter_top(shap_values, X_test_df, y_test, model_name, save_dir):
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top4_idx      = np.argsort(mean_abs_shap)[::-1][:4]
    top4_feats    = [X_test_df.columns[i] for i in top4_idx]

    df_plot = pd.DataFrame(
        {f: X_test_df[f].values for f in top4_feats} |
        {"Class": ["Control" if l == 0 else "Pathological" for l in y_test]}
    )

    palette = {"Control": "#1D9E75", "Pathological": "#D85A30"}
    g = sns.PairGrid(df_plot, vars=top4_feats, hue="Class",
                     palette=palette, diag_sharey=False)
    g.map_diag(sns.kdeplot, fill=True, alpha=0.4, linewidths=1.5)
    try:
        g.map_offdiag(sns.kdeplot, levels=4, alpha=0.6, linewidths=1.2,
                      warn_singular=False)
    except (IndexError, ValueError) as e:
        print(f"    [WARN] KDE offdiag falhou ({e}) — só scatter")
    g.map_offdiag(sns.scatterplot, alpha=0.4, s=25,
                  edgecolors="white", linewidths=0.3)
    g.add_legend(title="Class", fontsize=9)
    g.figure.suptitle(f"{model_name} — top 4 SHAP features (LOSO, agregado)",
                      y=1.02, fontsize=11)

    fname = os.path.join(save_dir, f"shap_kde_loso_{model_name.replace(' ', '_')}.png")
    g.figure.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [shap] KDE pairplot guardado → {fname}")


if __name__ == "__main__":
    run()
