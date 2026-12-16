"""Registry of detector classes keyed by method name.

Imports the concrete classes lazily so that a missing optional dependency
(e.g. ``pytorch-tabnet``) does not break the rest of the code base.
"""
from __future__ import annotations

from importlib import import_module
from typing import Callable

__all__ = ["DETECTORS", "register", "get_detector"]

# method_name -> "module:class" string
DETECTORS: dict[str, str] = {
    "logreg":                   "hwssdcl.baselines.classical.logreg:LogRegDetector",
    "svm_rbf":                  "hwssdcl.baselines.classical.svm:SVMDetector",
    "random_forest":            "hwssdcl.baselines.classical.random_forest:RandomForestDetector",
    "xgboost":                  "hwssdcl.baselines.classical.xgboost:XGBoostDetector",
    "l1_hard_ensemble":         "hwssdcl.baselines.classical.l1_hard_ensemble:L1HardEnsemble",
    "stacking_mitra2024":       "hwssdcl.baselines.recent_handwriting.stacking:StackingMitra2024",
    "fuzzy_hybrid_ulrehman2025":"hwssdcl.baselines.recent_handwriting.fuzzy_hybrid:FuzzyHybridUlRehman2025",
    "xai_boosting_ho2025":      "hwssdcl.baselines.recent_handwriting.xai_boosting:XAIBoostingHo2025",
    "lora_moe_wang2026":        "hwssdcl.baselines.recent_handwriting.lora_moe:LoRAMoEWang2026",
    "tabpfn":                   "hwssdcl.baselines.recent_handwriting.tabpfn_wrapper:TabPFNDetector",
    "mlp_flat":                 "hwssdcl.baselines.deep_flat.mlp:MLPFlatDetector",
    "cnn1d":                    "hwssdcl.baselines.deep_flat.cnn1d:CNN1DDetector",
    "tabnet":                   "hwssdcl.baselines.deep_flat.tabnet:TabNetDetector",
    "ft_transformer":           "hwssdcl.baselines.deep_flat.ft_transformer:FTTransformerDetector",
    "gcn":                      "hwssdcl.baselines.gnn_supervised.gcn:GCNDetector",
    "gat":                      "hwssdcl.baselines.gnn_supervised.gat:GATDetector",
    "appnp":                    "hwssdcl.baselines.gnn_supervised.appnp:APPNPDetector",
    "population_gcn":           "hwssdcl.baselines.gnn_supervised.population_gcn:PopulationGCN",
    "dgi":                      "hwssdcl.baselines.gcl.dgi:DGIDetector",
    "grace":                    "hwssdcl.baselines.gcl.grace:GRACEDetector",
    "grace_dcl":                "hwssdcl.baselines.gcl.grace_dcl:GRACEDCLDetector",
    "bgrl":                     "hwssdcl.baselines.gcl.bgrl:BGRLDetector",
    "sugrl":                    "hwssdcl.baselines.gcl.sugrl:SUGRLDetector",
    "regcl":                    "hwssdcl.baselines.gcl.regcl:ReGCLDetector",
    "pigcl":                    "hwssdcl.baselines.gcl.pigcl:PiGCLDetector",
    "g2cl":                     "hwssdcl.baselines.gcl.g2cl:G2CLDetector",
    "dgcn_gd":                  "hwssdcl.baselines.gcl.dgcn_gd:DGCNGDDetector",
    "hw_ssdcl":                 "hwssdcl.models.hw_ssdcl:HWSSDCLDetector",
}


def register(name: str, cls: str) -> None:
    DETECTORS[name] = cls


def get_detector(name: str) -> Callable:
    if name not in DETECTORS:
        raise KeyError(f"Unknown method {name!r}. Known: {sorted(DETECTORS)}")
    module_path, cls_name = DETECTORS[name].split(":")
    module = import_module(module_path)
    return getattr(module, cls_name)
