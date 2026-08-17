from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from risk_pipeline.data_generation import generate_synthetic_data
from risk_pipeline.features import build_preprocessor, prepare_model_frame


def test_preprocessing_and_glm_fit_end_to_end():
    frame = prepare_model_frame(generate_synthetic_data(rows=500, seed=19))
    X = frame.drop(columns="high_risk")
    y = frame["high_risk"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=19
    )
    pipeline = Pipeline(
        [
            ("preprocessor", build_preprocessor(max_tfidf_features=30)),
            ("model", LogisticRegression(max_iter=1000, solver="liblinear")),
        ]
    )
    pipeline.fit(X_train, y_train)
    assert pipeline.predict_proba(X_test).shape == (125, 2)
    assert pipeline.score(X_test, y_test) >= 0.70
