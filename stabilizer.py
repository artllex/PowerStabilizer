# Author: Arkadiusz Pajda <arkadiusz.pajda.97@onet.pl>
# License: BSD 3 clause

from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np
import pandas as pd
from scipy import stats
import warnings
from typing import Tuple, Optional, List, Dict, Union
from plotly.subplots import make_subplots
import plotly.graph_objects as go
import plotly.io as pio
import datetime
import os
import logging



class PowerStabilizer(BaseEstimator, TransformerMixin):
    def __init__(
            self, 
            specific_methods: Optional[List[str]] = None,
            distribution_names: Optional[Dict[str, str]] = None,
            columns: Optional[List[str]] = None,
            boxcox_lambda: Optional[float] = None,
            yeojohnson_lambda: Optional[float] = None,
            negative_cols: Optional[Union[Dict[str, bool], List[str]]] = None,
            save_plots: bool = False,
            save_path: Optional[str] = 'reports/power_stabilizer.html',
            verbose: bool = True
            ):
        """
        Transformer for stabilizing the distribution 
        of numerical columns.

        Parameters:
        - specific_methods (list of str, optional):
          List of specific transformation methods.
          Default: 
          ['lognorm', 'laplace', 'chi2', 'loglaplace', 'powernorm'].
          If a given name is not present, 
          standard logic (Box-Cox or Yeo-Johnson) is used.
        - distribution_names (dict, optional): Dictionary mapping 
        column names to distribution names.
        - columns (list of str, optional): List of columns 
        to transform. If None, transforms numeric columns.
        - boxcox_lambda (float, optional): If provided, 
        used as lambda in Box-Cox transformation.
        - yeojohnson_lambda (float, optional): If provided, 
        used as lambda in Yeo-Johnson transformation.
        - negative_cols (dict or list): If a list is provided, 
        it will be automatically converted to a dictionary 
        in the form {col: True, ...}. For columns marked 
        as having negative values (True), Box-Cox transformation 
        will not be applied – Yeo-Johnson transformation will 
        be used, unless a specific method is defined in 
        distribution_names.
        - save_plots (bool): If True, generates an HTML report 
        (only in fit_transform method).
        - save_path (str, optional): Path to save the HTML report.
        - verbose (bool): If True, prints messages to the console.
        """
        if specific_methods is None:
            self.specific_methods = (
                ['lognorm', 'laplace', 'chi2', 'loglaplace', 'powernorm']
                )
        else:
            self.specific_methods = specific_methods
        if negative_cols is not None and isinstance(negative_cols, list):
            self.negative_cols = {col: True for col in negative_cols}
        else:
            self.negative_cols = negative_cols
        self.distribution_names = distribution_names
        self.columns = columns
        self.boxcox_lambda = boxcox_lambda
        self.yeojohnson_lambda = yeojohnson_lambda
        self.save_plots = save_plots
        self._base_save_path = save_path
        self._timestamped_save_path = None
        self.verbose = verbose
        self.reports_ = {}
        self.fitted_params_ = {}
        self.html_content = (
            "<html><head><meta charset='utf-8'>"
            "<title>Raport Stabilizacji Rozkładu</title>"
            "<style>"
            "body { font-family: Arial, sans-serif; margin: 20px; }"
            ".column-section { margin-bottom: 50px; }"
            ".summary { margin-top: 20px; }"
            ".summary table { border-collapse: collapse; width: 100%; }"
            ".summary th, .summary td { border: 1px solid #dddddd; "
            "text-align: left; padding: 8px; }"
            ".summary th { background-color: #f2f2f2; }"
            "pre { background-color: #f8f8f8; padding: 10px; border: "
            "1px solid #dddddd; white-space: pre-wrap; }"
            "table.plot-grid { width: 100%; }"
            "table.plot-grid td { padding: 10px; }"
            "table.plot-grid img, "
            ".plotly-figure { width: 100%; height: auto; }"
            "</style></head>"
            "<body><h1>Raport Stabilizacji Rozkładu</h1>"
        )
        self.logger = logging.getLogger(__name__)
    @property
    def save_path(self):
        """
        Właściwość zwraca save_path z dołączonym timestampem.
        Dzięki temu oryginalny parametr nie jest modyfikowany,
        co umożliwia prawidłowe klonowanie obiektu.
        """
        if self._timestamped_save_path is None:
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            base, ext = os.path.splitext(self._base_save_path)
            self._timestamped_save_path = f"{base}_{timestamp}{ext}"
        return self._timestamped_save_path
    
    def get_params(self, deep=True):
        # Nadpisuje get_params, by zwrócić oryginalną 
        # wartość save_path, co umożliwi poprawne klonowanie obiektu.
        params = super().get_params(deep=deep)
        params["save_path"] = self._base_save_path
        return params

    # ========================
    # Metody fit – wyliczanie parametrów
    # ========================
    def _fit_lognorm(self, series: pd.Series) -> Tuple[Dict, str]:
        params = {'method': 'lognorm'}
        report = "Transformacja logarytmiczna dla rozkładu lognorm."
        return params, report

    def _fit_laplace(self, series: pd.Series) -> Tuple[Dict, str]:
        mean_val = series.mean()
        std_val = series.std()
        params = {'method': 'laplace', 'mean': mean_val, 'std': std_val}
        report = "Standaryzacja dla laplace."
        return params, report

    def _fit_chi2(self, series: pd.Series) -> Tuple[Dict, str]:
        params = {'method': 'chi2'}
        report = "Transformacja pierwiastkowa dla chi2."
        return params, report

    def _fit_loglaplace(self, series: pd.Series) -> Tuple[Dict, str]:
        params = {'method': 'loglaplace'}
        report = "Transformacja logarytmiczno-znakowa dla loglaplace."
        return params, report

    def _fit_boxcox(self, series: pd.Series) -> Tuple[Dict, str]:
        if (series <= 0).any():
            raise ValueError(
                "Wartości <= 0, Box-Cox nie może być zastosowany."
                )
        if self.boxcox_lambda is None:
            _, fitted_lambda = stats.boxcox(series)
        else:
            fitted_lambda = self.boxcox_lambda
        params = {'method': 'boxcox', 'lmbda': fitted_lambda}
        report = f"Box-Cox, lambda = {fitted_lambda:.4f}."
        return params, report

    def _fit_yeojohnson(self, series: pd.Series) -> Tuple[Dict, str]:
        if series.nunique() <= 1 or np.allclose(series, series.iloc[0]):
            self.logger.info("Seria jest niemal stała – ustawiono lambda na 1")
            fitted_lambda = 1
        else:
            if self.yeojohnson_lambda is None:
                try:
                    _, fitted_lambda = stats.yeojohnson(series)
                except Exception as e:
                    if "bracket" in str(e).lower():
                        self.logger.info("BracketError: Nie udało się znaleźć" 
                                         " poprawnego przedziału – ustawiono" 
                                         " lambda na 1")
                        fitted_lambda = 1
                    else:
                        raise e
            else:
                fitted_lambda = self.yeojohnson_lambda

        params = {'method': 'yeojohnson', 'lmbda': fitted_lambda}
        report = f"Yeo-Johnson, lambda = {fitted_lambda:.4f}."
        return params, report


    def _fit_powernorm(self, series: pd.Series) -> Tuple[Dict, str]:
        params, report = self._fit_yeojohnson(series)
        params['method'] = 'powernorm'
        report = f"Yeo-Johnson dla powernorm, lambda = {params['lmbda']:.4f}."
        return params, report

    # ========================
    # Metody transform – wykorzystanie zapisanych parametrów
    # ========================
    def _transform_lognorm(self, series: pd.Series, params: Dict) -> pd.Series:
        return pd.Series(np.log(series), index=series.index)

    def _transform_laplace(self, series: pd.Series, params: Dict) -> pd.Series:
        mean_val = params.get('mean')
        std_val = params.get('std')
        return pd.Series((series - mean_val) / std_val, index=series.index)

    def _transform_chi2(self, series: pd.Series, params: Dict) -> pd.Series:
        return pd.Series(np.sqrt(series), index=series.index)

    def _transform_loglaplace(
            self, 
            series: pd.Series, 
            params: Dict
            ) -> pd.Series:
        return pd.Series(np.sign(series) * np.log1p(np.abs(series)), 
                         index=series.index)

    def _transform_boxcox(self, series: pd.Series, params: Dict) -> pd.Series:
        lmbda = params.get('lmbda')
        if (series <= 0).any():
            raise ValueError("Box-Cox wymaga wartości > 0.")
        return pd.Series(stats.boxcox(series, lmbda=lmbda), 
                         index=series.index)

    def _transform_yeojohnson(
            self, 
            series: pd.Series, 
            params: Dict
            ) -> pd.Series:
        lmbda = params.get('lmbda')
        return pd.Series(stats.yeojohnson(series, lmbda=lmbda), 
                         index=series.index)

    def _transform_powernorm(
            self, 
            series: pd.Series, 
            params: Dict
            ) -> pd.Series:
        # powernorm wykorzystuje tę samą transformację, co yeojohnson
        return self._transform_yeojohnson(series, params)

    # ========================
    # Metody fit, transform i fit_transform
    # ========================
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None):
        """
        Metoda fit analizuje dane wejściowe i wylicza parametry 
        transformacji dla każdej kolumny. Wyniki zapisywane 
        są w atrybucie fitted_params_.
        """
        if self.verbose:
            self.logger.info("Dopasowanie transformera PowerStabilizer.") 
        if self.columns is not None:
            cols = self.columns
        else:
            cols = X.select_dtypes(include=[np.number]).columns.tolist()
        self.fitted_params_ = {}
        self.reports_ = {}

        fit_methods = {
            'lognorm': self._fit_lognorm,
            'laplace': self._fit_laplace,
            'chi2': self._fit_chi2,
            'loglaplace': self._fit_loglaplace,
            'powernorm': self._fit_powernorm,
        }

        for col in cols:
            series = X[col]
            dist_name = None
            if self.distribution_names and col in self.distribution_names:
                dist_name = self.distribution_names[col].strip().lower()

            if dist_name and dist_name in fit_methods:
                params, rep = fit_methods[dist_name](series)
            else:
                if (self.negative_cols is not None and 
                    col in self.negative_cols and self.negative_cols[col]):
                    params, rep = self._fit_yeojohnson(series)
                else:
                    if (series <= 0).any():
                        params, rep = self._fit_yeojohnson(series)
                    else:
                        try:
                            params, rep = self._fit_boxcox(series)
                        except Exception as e:
                            warnings.warn(
                                f"Box-Cox failed for column '{col}': {e}." 
                                " Using Yeo-Johnson.")
                            params, rep = self._fit_yeojohnson(series)
            self.fitted_params_[col] = params
            self.reports_[col] = rep
            if self.verbose:
                self.logger.info(f"{col}: {rep}")

        return self

    def transform(
            self, 
            X: pd.DataFrame, 
            y: Optional[pd.Series] = None
            ) -> pd.DataFrame:
        """
        Metoda transform dokonuje ostatecznej transformacji danych 
        wykorzystując wcześniej zapisane parametry z metody fit.
        """
        if self.columns is not None:
            cols = self.columns
        else:
            cols = X.select_dtypes(include=[np.number]).columns.tolist()
        X_transformed = X.copy()

        transform_methods = {
            'lognorm': self._transform_lognorm,
            'laplace': self._transform_laplace,
            'chi2': self._transform_chi2,
            'loglaplace': self._transform_loglaplace,
            'boxcox': self._transform_boxcox,
            'yeojohnson': self._transform_yeojohnson,
            'powernorm': self._transform_powernorm,
        }

        for col in cols:
            if col not in self.fitted_params_:
                raise ValueError(
                    f"Brak dopasowanych parametrów dla kolumny '{col}'. " 
                    "Użyj fit przed transform."
                    )
            params = self.fitted_params_[col]
            method = params.get('method')
            series = X[col]

            if method in transform_methods:
                transformed = transform_methods[method](series, params)
            else:
                transformed = series.copy()

            X_transformed[col] = transformed

            if self.save_plots:
                plot_html = (
                    self._generate_plots(
                        col, series.dropna(), 
                        transformed.dropna(), 
                        self.reports_[col]
                        )
                    )
                self.html_content += plot_html

        return X_transformed

    def fit_transform(
            self, 
            X: pd.DataFrame, 
            y: Optional[pd.Series] = None
            ) -> pd.DataFrame:
        self.fit(X, y)
        transformed_data = self.transform(X, y)

        if self.save_plots and self.save_path is not None:
            self.html_content += "</body></html>"
            os.makedirs("reports", exist_ok=True)
            with open(self.save_path, "w", encoding="utf-8") as f:
                f.write(self.html_content)
            if self.verbose:
                self.logger.info("Raport HTML został zapisany " 
                      f"do pliku '{self.save_path}'.")
        if self.verbose:
            self.logger.info("\n")
            
        return transformed_data

    def _generate_plots(
            self, 
            col: str, 
            original: pd.Series, 
            transformed: pd.Series, 
            method_info: str
            ) -> str:
        """
        Generuje wykresy (z użyciem Plotly) dla danej kolumny:
          - Lewy: histogram oryginalnych danych.
          - Prawy: histogram danych po transformacji.
        Zwraca HTML-owy fragment z osadzonym wykresem.
        """
        if not self.save_plots:
            return ""
        fig = make_subplots(rows=1, cols=2, 
                            subplot_titles=[f"{col} - przed", f"{col} - po"])
        fig.add_trace(
            go.Histogram(
                x=original, nbinsx=30, opacity=0.75, name="Oryginalne"
                ), row=1, col=1
                )
        fig.add_trace(
            go.Histogram(
                x=transformed, nbinsx=30, opacity=0.75, name="Oczyszczone"
                ), row=1, col=2
                )
        fig.update_layout(title_text=method_info, showlegend=True, height=375)
        fig_html = pio.to_html(fig, include_plotlyjs='cdn', full_html=False)
        section = f"<h3>Kolumna: {col}</h3>{fig_html}<hr>"
        return section

    def get_reports(self) -> Dict[str, str]:
        return self.reports_
    
    def get_feature_names_out(
            self, 
            input_features: Optional[List[str]] = None
            ) -> np.ndarray:
        if input_features is None:
            if self.columns is not None:
                input_features = self.columns
            else:
                raise ValueError(
                    "Nie podano cech wejściowych i 'columns' jest None."
                    )
        return np.array(input_features)
    
    def get_html_report(self) -> str:
        """
        Zwraca wygenerowany raport HTML.
        """
        return self.html_content


# Przykład użycia:
if __name__ == "__main__":
    import numpy as np
    import pandas as pd
    from data_classes.stabilizer import PowerStabilizer

    df = pd.DataFrame({
        'col1': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        'col2': [-5, -3, -1, 0, 1, 3, 5, 7, 9, 11],
        'col3': [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    })
    distribution_names = {
        'col3': 'lognorm'
    }
    negative_cols = {
        'col2': True
    }

    print("Transformation report:")
    stabilizer = PowerStabilizer(
        distribution_names=distribution_names,
        negative_cols=negative_cols,
        save_plots=False,
        verbose=True
    )
    df_transformed = stabilizer.fit_transform(df)
    print("Data after transformation:")
    print(df_transformed)
