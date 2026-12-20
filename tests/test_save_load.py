import joblib
import numpy as np

from tests.conftest import FEATURES, TARGET

def test_save_load_predictions_match(trained_model, small_df, tmp_path):
    preds_before = trained_model.predict(small_df[FEATURES])

    path = tmp_path / "pipeline_copy.pkl"
    joblib.dump(trained_model, path)
    loaded = joblib.load(path)

    preds_after = loaded.predict(small_df[FEATURES])
    assert np.allclose(preds_before, preds_after)
