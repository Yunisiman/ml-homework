"""Home Credit Default Risk experiments for sections 3.2–3.5."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier, early_stopping
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


@dataclass
class CreditData:
    features: pd.DataFrame
    target: np.ndarray
    numeric: list[str]
    categorical: list[str]
    train: np.ndarray
    test: np.ndarray
    raw_shape: tuple[int, int]
    missing_numeric_share: float
    columns_with_missing_values: int

    @property
    def constant_ap(self):
        y_train, y_test = self.target[self.train], self.target[self.test]
        return average_precision_score(y_test, np.full(len(y_test), y_train.mean()))


def input_paths(folder):
    names = {path.name.casefold(): path for path in folder.glob('*') if path.is_file()}
    return names.get('application_train.csv'), names.get('homecredit_columns_description.csv')


def prepare_data(table):
    """Use the common preprocessing and 70:30 split prescribed in the assignment."""
    target = table['TARGET'].to_numpy()
    if set(np.unique(target)) != {0, 1}:
        raise ValueError('TARGET должен содержать классы 0 и 1 без пропусков.')
    features = table.drop(columns=['TARGET', 'SK_ID_CURR'])
    numeric = features.select_dtypes(include='number').columns.tolist()
    categorical = [name for name in features.columns if name not in numeric]
    missing_share = float(features[numeric].isna().mean().mean())
    missing_columns = int(features[numeric].isna().any().sum())
    for name in numeric:
        column = features[name]
        if column.isna().any():
            median = column.median()
            if pd.isna(median):
                raise ValueError(f'Нет наблюдений для оценки медианы: {name}')
            features[name] = column.fillna(median)
    for name in categorical:
        features[name] = features[name].astype('string').fillna('NA').astype('category')
    train, test = train_test_split(np.arange(len(table)), test_size=0.3, random_state=0)
    return CreditData(features, target.astype(np.int8), numeric, categorical, train, test,
                      table.shape, missing_share, missing_columns)


def load_credit(table_path, description_path):
    for encoding in ('utf-8-sig', 'cp1252', 'latin-1'):
        try:
            description = pd.read_csv(description_path, encoding=encoding)
            break
        except UnicodeDecodeError:
            if encoding == 'latin-1':
                raise
    if not {'Table', 'Row', 'Description'}.issubset(description.columns):
        raise ValueError('В словаре Home Credit ожидаются столбцы Table, Row и Description.')
    table = pd.read_csv(table_path, low_memory=False)
    if table.shape != (307511, 122):
        raise ValueError(f'Размер application_train.csv {table.shape}, ожидается (307511, 122).')
    if table['SK_ID_CURR'].isna().any() or not table['SK_ID_CURR'].is_unique:
        raise ValueError('Номера заявок SK_ID_CURR должны быть заполненными и уникальными.')
    return prepare_data(table), description


def catboost(**kwargs):
    return CatBoostClassifier(random_state=0, verbose=0, thread_count=3,
                              allow_writing_files=False, **kwargs)


def lightgbm(**kwargs):
    return LGBMClassifier(random_state=0, verbose=-1, n_jobs=3, **kwargs)


def metrics(model, X, data, name, elapsed):
    scores = model.predict_proba(X.iloc[data.test])[:, 1]
    y_test = data.target[data.test]
    return {'Модель': name, 'Время обучения, с': elapsed,
            'PR-AUC': average_precision_score(y_test, scores),
            'ROC-AUC': roc_auc_score(y_test, scores)}


def evaluate(model, X, data, name, **fit_options):
    X_train = X.iloc[data.train]
    y_train = data.target[data.train]
    start = perf_counter()
    model.fit(X_train, y_train, **fit_options)
    elapsed = perf_counter() - start
    return metrics(model, X, data, name, elapsed)


def numeric_models(data):
    X = data.features[data.numeric]
    models = [
        ('DecisionTree, числовые', DecisionTreeClassifier(random_state=0)),
        ('RandomForest, числовые', RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1)),
        ('LightGBM, числовые', lightgbm()),
        ('CatBoost, числовые', catboost()),
    ]
    return [evaluate(model, X, data, name) for name, model in models]


def categorical_models(data):
    models = [
        ('LightGBM, категории', lightgbm(), {'categorical_feature': data.categorical}),
        ('CatBoost, категории', catboost(cat_features=data.categorical), {}),
    ]
    onehot = pd.get_dummies(data.features, columns=data.categorical, dtype=float)
    onehot.columns = [f'f{i}' for i in range(onehot.shape[1])]
    results = [evaluate(lightgbm(), onehot, data, 'LightGBM, one-hot'),
               evaluate(catboost(), onehot, data, 'CatBoost, one-hot')]
    for name, model, options in models:
        results.append(evaluate(model, data.features, data, name, **options))
    return results, onehot.shape[1]


def train_with_stopping(data):
    X = data.features[data.numeric]
    train, val = train_test_split(data.train, test_size=0.2, random_state=0)
    X_train, X_val = X.iloc[train], X.iloc[val]
    y_train, y_val = data.target[train], data.target[val]
    cb = catboost(iterations=2000, learning_rate=0.05, eval_metric='PRAUC')
    lg = lightgbm(n_estimators=2000, learning_rate=0.05, metric='average_precision')
    start = perf_counter()
    cb.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=50)
    cb_time = perf_counter() - start
    start = perf_counter()
    lg.fit(X_train, y_train, eval_set=[(X_val, y_val)], eval_metric='average_precision',
           callbacks=[early_stopping(50, first_metric_only=True, verbose=False)])
    lg_time = perf_counter() - start
    cb_history = cb.get_evals_result()
    assert 'PRAUC' in cb_history['validation']
    histories = {'CatBoost': cb_history['validation']['PRAUC'],
                 'LightGBM': lg.evals_result_['valid_0']['average_precision']}
    rows = [metrics(cb, X, data, 'CatBoost, ранняя остановка', cb_time),
            metrics(lg, X, data, 'LightGBM, ранняя остановка', lg_time)]
    for row, name, best in zip(rows, histories, [cb.get_best_iteration() + 1, lg.best_iteration_]):
        row['Лучшая итерация'] = best
        row['Проверено итераций'] = len(histories[name])
    return cb, lg, rows, histories, {name: list(scores) for name, scores in cb_history.items()}


def plot_learning_curves(rows, histories):
    _, ax = plt.subplots(figsize=(11, 5))
    for color, (name, history), row in zip(['tab:blue', 'tab:orange'], histories.items(), rows):
        best = row['Лучшая итерация']
        metric = 'PRAUC' if name == 'CatBoost' else 'Average precision'
        ax.plot(np.arange(1, len(history) + 1), history, lw=2, color=color, label=f'{name} · {metric}')
        ax.axvline(best, color=color, ls='--', lw=1.5, label=f'{name} · лучшая {best}')
        ax.scatter(len(history), history[-1], color=color, marker='x', zorder=5)
    ax.set(xlabel='Число деревьев', ylabel='Качество на валидации', title='Ранняя остановка бустинга')
    ax.legend(loc='best')
    plt.tight_layout()
    plt.show()


def select_features(cb, data):
    values = np.asarray(cb.get_feature_importance(), dtype=float)
    if len(values) != len(data.numeric) or not np.isfinite(values).all() or values.sum() <= 0:
        raise ValueError('Модель не вернула пригодные значения важности.')
    importance = pd.Series(100 * values / values.sum(), index=data.numeric, name='Важность, %')
    importance = importance.sort_values(ascending=False, kind='stable')
    cumulative = importance.cumsum()
    count = int(np.searchsorted(cumulative.to_numpy(), 95, side='left') + 1)
    small = int((importance < 0.1).sum())
    top = importance.iloc[:count].index.tolist()
    reduced = evaluate(catboost(), data.features[top], data, 'CatBoost, 95% важности')
    return importance, cumulative, count, small, reduced


def plot_importance(importance):
    _, ax = plt.subplots(figsize=(10, 7))
    importance.head(20).sort_values().plot.barh(ax=ax, color='tab:blue')
    ax.set(xlabel='Вклад признака, %', ylabel='Признак', title='20 наиболее важных признаков CatBoost')
    plt.tight_layout()
    plt.show()
