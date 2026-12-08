
import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.base import BaseEstimator, TransformerMixin


def select_columns(X, variables):
    if hasattr(X, "loc"):
        return X.loc[:, variables]
    # ndarray : on suppose que les colonnes sont déjà dans le bon ordre
    return X

class FeatureEngineering(BaseEstimator, TransformerMixin):

    def __init__(
        self,
        vars_a_regrouper=None,
        vars_numeriques=None,
        threshold=0.03,
        other_label='Autres'
    ):
        self.vars_a_regrouper = vars_a_regrouper
        self.vars_numeriques = vars_numeriques
        self.threshold = threshold
        self.other_label = other_label

    def fit(self, X, y=None):
        vars_cat = (
            ['activ_princ_cm', 'regions', 'departements']
            if self.vars_a_regrouper is None
            else self.vars_a_regrouper
        )
        vars_num = [] if self.vars_numeriques is None else self.vars_numeriques

        self.rare_categories_ = {}

        for col in vars_cat:
            if col in X.columns:
                freq = X[col].value_counts(normalize=True, dropna=True)
                self.rare_categories_[col] = freq[
                    freq < self.threshold
                ].index.tolist()

        self.cols_to_log_ = []

        for col in vars_num:
            if col in X.columns:
                valeurs = pd.to_numeric(X[col], errors='coerce').dropna()
                if len(valeurs) > 0 and valeurs.nunique() > 1:
                    if (valeurs >= 0).all() and skew(valeurs) > 1:
                        self.cols_to_log_.append(col)

        return self

    def transform(self, X):
        Xv = X.copy()

        for col, modalites_rares in self.rare_categories_.items():
            if col in Xv.columns and len(modalites_rares) > 0:
                masque_rare = Xv[col].isin(modalites_rares) & Xv[col].notna()
                Xv.loc[masque_rare, col] = self.other_label

        for col in self.cols_to_log_:
            if col in Xv.columns:
                num_vals = pd.to_numeric(Xv[col], errors='coerce').clip(lower=0)
                Xv[col] = np.log1p(num_vals)

        return Xv
# création de transformers pour la gestion des outliers
class Winsorizor(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        # Calcul des quartiles
        Q1 = np.nanquantile(X, q=0.25, axis=0)
        Q3 = np.nanquantile(X, q=0.75, axis=0)

        # Calcul de l'écart interquartile
        IQR = Q3 - Q1

        # Détermination des bornes
        self.lower_ = Q1 - 1.5 * IQR
        self.upper_ = Q3 + 1.5 * IQR

        # Conservation des noms des variables
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)

        self.n_features_in_ = X.shape[1]

        return self

    def transform(self, X):
        X_new = np.asarray(X, dtype=float).copy()

        # Limitation des valeurs extrêmes
        X_new = np.clip(
            X_new,
            a_min=self.lower_,
            a_max=self.upper_
        )

        return X_new

    def get_feature_names_out(self, input_features=None):

        if input_features is not None:
            return np.asarray(input_features, dtype=object)

        if hasattr(self, "feature_names_in_"):
            return self.feature_names_in_

        return np.asarray(
            [f"x{i}" for i in range(self.n_features_in_)],
            dtype=object
        )

