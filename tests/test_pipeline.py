import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from tests.conftest import FEATURES, TARGET


def test_pipeline_predict_count(trained_model, small_df):
    preds = trained_model.predict(small_df[FEATURES])
    assert len(preds) == len(small_df)


def test_pipeline_transform_shape(trained_model, small_df):
    model = trained_model
    if isinstance(model, TransformedTargetRegressor):
        model = model.regressor_

    X_transformed = model[:-1].transform(small_df[FEATURES])
    assert X_transformed.shape[0] == len(small_df)

def test_single_row_prediction(trained_model, small_df):
    one = pd.DataFrame([small_df[FEATURES].iloc[0]])
    assert len(trained_model.predict(one)) == 1
