# FEATURES = [
#     "latitude", "longitude", "accommodates", "bathrooms", "bedrooms",
#     "beds", "minimum_nights", "neighbourhood_cleansed",
#     "property_type", "room_type",
# ]
# TARGET = "price"

from tests.conftest import FEATURES, TARGET

def test_sample_reads(raw_df):
    assert len(raw_df) > 0


def test_required_columns_present(raw_df):

    for col in FEATURES + [TARGET]:
        assert col in raw_df.columns


def test_cleaning_removes_missing(small_df):
    assert small_df.notna().all().all()
    assert (small_df["price"] > 0).all()
