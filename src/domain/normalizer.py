import logging
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# Features normalizadas pelo modelo v2
FEATURES_V2 = [
    "Liquidez_Corrente",
    "Grau_Alavancagem",
    "Margem_Liquida",
    "Variacao_FCO",
    "Giro_Ativo",
    "AT_bruto",
    "PT_bruto",
    "PL_bruto",
]


class CompanyNormalizer:
    """
    Z-score por empresa individual.
    Fit no conjunto de treino; transform aplica a qualquer split.
    Se σ=0 (série constante), armazena σ=1 e loga warning.
    """

    def __init__(self, features: list[str] = FEATURES_V2):
        self.features = features
        # params[cd_cvm][feature] = {"mu": float, "sigma": float}
        self.params: dict[int, dict[str, dict[str, float]]] = {}

    def fit(self, df: pd.DataFrame) -> "CompanyNormalizer":
        """Calcula (mu, sigma) por (CD_CVM, feature) usando os dados fornecidos."""
        self.params = {}
        for cd_cvm, grupo in df.groupby("CD_CVM"):
            self.params[cd_cvm] = {}
            for feat in self.features:
                if feat not in grupo.columns:
                    continue
                serie = grupo[feat].dropna()
                mu = float(serie.mean()) if len(serie) > 0 else 0.0
                sigma = float(serie.std(ddof=0)) if len(serie) > 1 else 0.0
                if sigma == 0.0:
                    log.warning(
                        f"CompanyNormalizer: σ=0 para CD_CVM={cd_cvm}, feature={feat}. "
                        f"Usando σ=1 para evitar divisão por zero."
                    )
                    sigma = 1.0
                self.params[cd_cvm][feat] = {"mu": mu, "sigma": sigma}
        log.info(f"CompanyNormalizer fit: {len(self.params)} empresas, {len(self.features)} features")
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Aplica z-score por empresa. Empresas não vistas no fit retornam NaN.
        Retorna novo DataFrame com colunas normalizadas (sufixo _norm para AT/PT/PL).
        """
        df = df.copy()
        for feat in self.features:
            if feat not in df.columns:
                continue
            col_out = f"{feat.replace('_bruto', '')}_norm" if feat.endswith("_bruto") else feat

            # Vetorizado: mapear mu e sigma por CD_CVM
            mus    = df["CD_CVM"].map(
                lambda cd: self.params[cd][feat]["mu"]    if cd in self.params and feat in self.params[cd] else np.nan
            )
            sigmas = df["CD_CVM"].map(
                lambda cd: self.params[cd][feat]["sigma"] if cd in self.params and feat in self.params[cd] else np.nan
            )

            df[col_out] = (df[feat] - mus) / sigmas
        return df

    def inverse_transform(
        self, values: np.ndarray, cd_cvm: int, feature: str
    ) -> np.ndarray:
        """
        Desnormaliza array de valores para a escala original de uma empresa/feature.
        Lança KeyError descritivo se CD_CVM ou feature não encontrados.
        """
        if cd_cvm not in self.params:
            raise KeyError(
                f"CompanyNormalizer: CD_CVM={cd_cvm} não encontrado nos parâmetros. "
                f"Verifique se o fit foi executado com dados desta empresa."
            )
        if feature not in self.params[cd_cvm]:
            raise KeyError(
                f"CompanyNormalizer: feature='{feature}' não encontrada para CD_CVM={cd_cvm}."
            )
        p = self.params[cd_cvm][feature]
        return np.array(values) * p["sigma"] + p["mu"]

    def save(self, path: Path) -> None:
        """Serializa os parâmetros com pickle."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"type": "CompanyNormalizer", "features": self.features, "params": self.params}, f)
        log.info(f"CompanyNormalizer salvo em {path}")

    @classmethod
    def load(cls, path: Path) -> "CompanyNormalizer":
        """Carrega parâmetros de um arquivo pickle."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        obj = cls(features=data["features"])
        obj.params = data["params"]
        return obj


class SectorNormalizer:
    """
    Z-score por setor (Setor_CVM).
    Fallback para normalização global se setor tiver < 5 empresas no treino.
    """

    MIN_EMPRESAS_SETOR = 5

    def __init__(self, features: list[str] = FEATURES_V2):
        self.features = features
        # params[setor][feature] = {"mu": float, "sigma": float}
        self.params: dict[str, dict[str, dict[str, float]]] = {}
        # params globais como fallback
        self._global_params: dict[str, dict[str, float]] = {}
        # setores que usaram fallback global
        self._fallback_setores: set[str] = set()

    def fit(self, df: pd.DataFrame, sector_col: str = "Setor_CVM") -> "SectorNormalizer":
        """
        Calcula (mu, sigma) por setor. Setores com < 5 empresas usam parâmetros globais.
        sector_col: nome da coluna de setor no DataFrame.
        """
        if sector_col not in df.columns:
            raise ValueError(f"Coluna '{sector_col}' não encontrada no DataFrame.")

        # Calcular parâmetros globais como fallback
        self._global_params = {}
        for feat in self.features:
            if feat not in df.columns:
                continue
            serie = df[feat].dropna()
            mu = float(serie.mean()) if len(serie) > 0 else 0.0
            sigma = float(serie.std(ddof=0)) if len(serie) > 1 else 1.0
            if sigma == 0.0:
                sigma = 1.0
            self._global_params[feat] = {"mu": mu, "sigma": sigma}

        # Calcular parâmetros por setor
        self.params = {}
        self._fallback_setores = set()

        for setor, grupo in df.groupby(sector_col):
            n_empresas = grupo["CD_CVM"].nunique() if "CD_CVM" in grupo.columns else len(grupo)

            if n_empresas < self.MIN_EMPRESAS_SETOR:
                log.info(
                    f"SectorNormalizer: setor '{setor}' tem {n_empresas} empresa(s) "
                    f"(< {self.MIN_EMPRESAS_SETOR}). Usando normalização global."
                )
                self._fallback_setores.add(setor)
                self.params[setor] = self._global_params.copy()
                continue

            self.params[setor] = {}
            for feat in self.features:
                if feat not in grupo.columns:
                    continue
                serie = grupo[feat].dropna()
                mu = float(serie.mean()) if len(serie) > 0 else 0.0
                sigma = float(serie.std(ddof=0)) if len(serie) > 1 else 0.0
                if sigma == 0.0:
                    log.warning(
                        f"SectorNormalizer: σ=0 para setor='{setor}', feature={feat}. "
                        f"Usando σ=1."
                    )
                    sigma = 1.0
                self.params[setor][feat] = {"mu": mu, "sigma": sigma}

        log.info(
            f"SectorNormalizer fit: {len(self.params)} setores "
            f"({len(self._fallback_setores)} com fallback global)"
        )
        return self

    def transform(self, df: pd.DataFrame, sector_col: str = "Setor_CVM") -> pd.DataFrame:
        """Aplica z-score por setor. Setores não vistos no fit usam parâmetros globais."""
        df = df.copy()
        for feat in self.features:
            if feat not in df.columns:
                continue
            col_out = f"{feat.replace('_bruto', '')}_norm" if feat.endswith("_bruto") else feat
            values = []
            for _, row in df.iterrows():
                setor = row.get(sector_col)
                v = row[feat]
                if pd.isna(v):
                    values.append(float("nan"))
                    continue
                # Usar parâmetros do setor ou fallback global
                if setor in self.params and feat in self.params[setor]:
                    p = self.params[setor][feat]
                elif feat in self._global_params:
                    p = self._global_params[feat]
                else:
                    values.append(float("nan"))
                    continue
                values.append((v - p["mu"]) / p["sigma"])
            df[col_out] = values
        return df

    def inverse_transform(
        self, values: np.ndarray, sector: str, feature: str
    ) -> np.ndarray:
        """Desnormaliza array de valores para a escala original de um setor/feature."""
        if sector in self.params and feature in self.params[sector]:
            p = self.params[sector][feature]
        elif feature in self._global_params:
            p = self._global_params[feature]
        else:
            raise KeyError(
                f"SectorNormalizer: setor='{sector}', feature='{feature}' não encontrados."
            )
        return np.array(values) * p["sigma"] + p["mu"]

    def save(self, path: Path) -> None:
        """Serializa os parâmetros com pickle."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "type": "SectorNormalizer",
                "features": self.features,
                "params": self.params,
                "global_params": self._global_params,
                "fallback_setores": self._fallback_setores,
            }, f)
        log.info(f"SectorNormalizer salvo em {path}")

    @classmethod
    def load(cls, path: Path) -> "SectorNormalizer":
        """Carrega parâmetros de um arquivo pickle."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        obj = cls(features=data["features"])
        obj.params = data["params"]
        obj._global_params = data["global_params"]
        obj._fallback_setores = data["fallback_setores"]
        return obj
