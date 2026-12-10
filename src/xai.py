"""Güncel model için SHAP ve LIME açıklamaları."""
import pandas as pd


def shap_etkileri(model, girdi, referans):
    import shap
    f = lambda x: model.predict_proba(pd.DataFrame(x, columns=girdi.columns))[:, 1]
    arka = referans.sample(100, random_state=42)
    deger = shap.Explainer(f, arka)(girdi).values[0]
    return pd.Series(deger, index=girdi.columns, name="SHAP")


def lime_etkileri(model, girdi, referans):
    from lime.lime_tabular import LimeTabularExplainer
    f = lambda x: model.predict_proba(pd.DataFrame(x, columns=girdi.columns))
    aciklayici = LimeTabularExplainer(referans.to_numpy(float), feature_names=list(girdi.columns),
                                      mode="classification", random_state=42)
    sonuc = aciklayici.explain_instance(girdi.to_numpy(float)[0], f, num_features=6)
    return pd.Series(dict(sonuc.as_list()), name="LIME")
