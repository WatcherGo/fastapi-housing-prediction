import unittest
from unittest.mock import patch

from fastapi import HTTPException

from main import HouseFeatures, _validate_csv, predict


VALID_ROW = (
    "MedInc,HouseAge,AveRooms,AveBedrms,Population,AveOccup,Latitude,Longitude\n"
    "8.3252,41,6.984,1.023,322,2.555,37.88,-122.23\n"
)


class CsvValidationTests(unittest.TestCase):
    def test_valid_csv_is_parsed_with_numeric_features(self):
        frame = _validate_csv(VALID_ROW.encode())

        self.assertEqual(len(frame), 1)
        self.assertEqual(frame.loc[0, "MedInc"], 8.3252)

    def test_missing_feature_column_is_rejected(self):
        with self.assertRaises(HTTPException) as raised:
            _validate_csv(b"MedInc\n8.3\n")

        self.assertEqual(raised.exception.status_code, 400)
        self.assertIn("Missing required columns", raised.exception.detail)

    def test_non_numeric_feature_is_rejected(self):
        invalid_csv = VALID_ROW.replace("8.3252", "unknown").encode()

        with self.assertRaises(HTTPException) as raised:
            _validate_csv(invalid_csv)

        self.assertEqual(raised.exception.status_code, 400)

    def test_non_finite_feature_is_rejected(self):
        invalid_csv = VALID_ROW.replace("8.3252", "inf").encode()

        with self.assertRaises(HTTPException) as raised:
            _validate_csv(invalid_csv)

        self.assertEqual(raised.exception.status_code, 400)


class PredictionTests(unittest.TestCase):
    def test_prediction_includes_numeric_usd_price(self):
        features = HouseFeatures(
            MedInc=8.3252,
            HouseAge=41,
            AveRooms=6.984,
            AveBedrms=1.023,
            Population=322,
            AveOccup=2.555,
            Latitude=37.88,
            Longitude=-122.23,
        )
        with patch("main.model") as model:
            model.predict.return_value = [2.5]

            response = predict(features)

        self.assertEqual(response["price_usd"], 250_000)
        self.assertEqual(response["price"], "$250,000.00")


if __name__ == "__main__":
    unittest.main()
