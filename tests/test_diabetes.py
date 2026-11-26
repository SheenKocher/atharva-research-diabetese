import hashlib
import json
import os
import pickle
import tempfile
import unittest
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.model_selection import cross_validate
from streamlit.testing.v1 import AppTest

from diabetes_pipeline import (ROOT, DATA_PATH, MODEL_PATH, FEATURES, ZERO_AS_MISSING,
                               make_pipeline, make_search, split_data, evaluate, validate_inputs)


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with warnings.catch_warnings():
            warnings.simplefilter('error', InconsistentVersionWarning)
            cls.model = pickle.loads(MODEL_PATH.read_bytes())
        cls.x_train, cls.x_test, cls.y_train, cls.y_test = split_data()

    def test_serialization_and_raw_prediction(self):
        expected = self.model.predict(self.x_test)
        restored = pickle.loads(pickle.dumps(self.model))
        np.testing.assert_array_equal(expected, restored.predict(self.x_test))
        self.assertEqual(set(expected), {0, 1})
        self.assertEqual(len(expected), len(self.x_test))
        self.assertTrue(set(self.x_test.index).isdisjoint(self.x_train.index))
        self.assertEqual(list(self.model.feature_names_in_), FEATURES)

    def test_training_only_statistics_and_zero_handling(self):
        measurements = self.model.named_steps['preprocess'].named_transformers_['measurements']
        expected = self.x_train[ZERO_AS_MISSING].replace(0, np.nan).median()
        np.testing.assert_allclose(measurements.named_steps['impute'].statistics_, expected)
        before = measurements.named_steps['impute'].statistics_.copy()
        unknown = validate_inputs([0, 0, 0, 0, 0, 0, 0, 30])
        transformed = self.model.named_steps['preprocess'].transform(unknown)
        self.assertTrue(np.isfinite(transformed).all())
        self.assertEqual(transformed[0, 6], 0)  # Zero pregnancies stays zero.
        self.model.predict(unknown)
        np.testing.assert_array_equal(measurements.named_steps['impute'].statistics_, before)

    def test_each_cv_fold_fits_its_own_preprocessing_and_sampler(self):
        folds = list(make_search().cv.split(self.x_train, self.y_train))
        fitted = cross_validate(make_pipeline(), self.x_train, self.y_train,
                                cv=folds, return_estimator=True, error_score='raise')
        for (train, validation), model in zip(folds, fitted['estimator']):
            train_x = self.x_train.iloc[train]
            expected = train_x[ZERO_AS_MISSING].replace(0, np.nan).median()
            transformer = model.named_steps['preprocess'].named_transformers_['measurements']
            np.testing.assert_allclose(transformer.named_steps['impute'].statistics_, expected)
            counts = self.y_train.iloc[train].value_counts()
            self.assertEqual(sum(model.named_steps['smote'].sampling_strategy_.values()),
                             counts.max() - counts.min())
            self.assertEqual(len(model.predict(self.x_train.iloc[validation])), len(validation))

    def test_report_uses_true_label_support(self):
        metrics = evaluate(self.model, self.x_test, self.y_test)
        for label in (0, 1):
            self.assertEqual(metrics['classification_report'][str(label)]['support'],
                             int((self.y_test == label).sum()))
        metadata = json.loads((ROOT / 'model_metadata.json').read_text())
        self.assertEqual(metrics, metadata['held_out_metrics'])
        self.assertEqual(hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest(), metadata['model_sha256'])
        self.assertEqual(MODEL_PATH.read_bytes(), (ROOT / 'Diabetes Predictor/trained_model.sav').read_bytes())

    def test_validation_rejects_bad_inputs(self):
        valid = [1, 100, 70, 20, 80, 25, .5, 30]
        for index, bad in [(0, None), (0, ''), (1, 'abc'), (1, -1), (1, np.inf),
                           (1, np.nan), (1, 200), (0, 1.5), (7, 30.5), (7, 20)]:
            values = valid.copy()
            values[index] = bad
            with self.subTest(index=index, value=bad), self.assertRaises(ValueError):
                validate_inputs(values)
        with self.assertRaises(ValueError):
            validate_inputs(valid[:-1])

    def test_both_apps_from_unrelated_directory(self):
        previous = os.getcwd()
        try:
            with tempfile.TemporaryDirectory() as temporary:
                os.chdir(temporary)
                for path in [ROOT / 'DPS.py', ROOT / 'Diabetes Predictor/DPS.py']:
                    app = AppTest.from_file(str(path)).run(timeout=30)
                    self.assertFalse(app.exception)
                    self.assertEqual(len(app.success), 0)
                    app.button[0].click().run()
                    self.assertTrue(app.error)
                    self.assertFalse(app.success)
                    for field, value in zip(app.number_input, [1, 100., 70., 20., 80., 25., .5, 30]):
                        field.set_value(value)
                    app.button[0].click().run()
                    self.assertFalse(app.exception)
                    self.assertFalse(app.error)
                    self.assertEqual(len(app.success), 1)
                    for label in (0, 1):
                        row = self.x_test.loc[self.model.predict(self.x_test) == label].iloc[0]
                        for name, field in zip(FEATURES, app.number_input):
                            field.set_value(int(row[name]) if name in ('Pregnancies', 'Age') else float(row[name]))
                        app.button[0].click().run()
                        self.assertFalse(app.exception)
                        self.assertFalse(app.error)
                        self.assertIn('positive' if label else 'negative', app.success[0].value)
                    app.number_input[1].set_value(-1.)
                    app.button[0].click().run()
                    self.assertTrue(app.error)
                    self.assertFalse(app.success)
        finally:
            os.chdir(previous)


if __name__ == '__main__':
    unittest.main()
