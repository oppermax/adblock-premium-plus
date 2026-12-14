import mlflow
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src import modeling


@pytest.mark.parametrize("threshold", [0.04, 0.86])
def test_registered_model_exposes_probabilities_and_selected_threshold(tmp_path, monkeypatch, threshold):
    monkeypatch.setattr(modeling, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(modeling, "build_preprocessor", lambda cfg, scale: StandardScaler())
    monkeypatch.setattr(modeling, "best_threshold", lambda *args: threshold)
    monkeypatch.setattr(
        modeling,
        "get_model_zoo",
        lambda seed: {
            "logistic_regression": {
                "estimator": LogisticRegression(random_state=seed),
                "grid": {"clf__C": [1.0]},
                "scale": True,
            }
        },
    )
    X = pd.DataFrame({"feature": [-3.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 3.0]})
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    splits = {name: {"X": X, "y": y} for name in ("train", "val", "test")}
    trainer = modeling.ModelTrainer(
        {"domain_id": "test", "title": "test", "modeling": {"cv_folds": 2}}, {}
    )
    trainer.run(splits)

    model = mlflow.pyfunc.load_model("models:/test_classifier/1")
    probabilities = model.predict(X)
    assert model.metadata.metadata == {"threshold": threshold, "positive_class": 1}
    assert model.metadata.signature.outputs.inputs[0].shape == (-1, 2)
    np.testing.assert_allclose(probabilities[:, 1], trainer.results[trainer.best_name]["p_test"])
    predictions = (probabilities[:, 1] >= model.metadata.metadata["threshold"]).astype(int)
    np.testing.assert_array_equal(predictions, (trainer.results[trainer.best_name]["p_test"] >= threshold).astype(int))
    expected = trainer.results[trainer.best_name]["test"]
    assert int(predictions.sum()) == expected["tp"] + expected["fp"]
