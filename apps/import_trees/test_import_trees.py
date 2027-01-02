"""
Copyright (c) 2026 Dan McLeran

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

"""Tests for tinymind_import_trees. Run with `make test` (needs scikit-learn;
XGBoost / LightGBM tests are skipped when those are not installed, and
compile checks when no host C++ compiler is found)."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tinymind_import_trees as T  # noqa: E402

from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_iris, load_wine  # noqa: E402
from sklearn.ensemble import (ExtraTreesClassifier, GradientBoostingClassifier,  # noqa: E402
                              GradientBoostingRegressor, IsolationForest, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor  # noqa: E402

try:
    import xgboost as xgb
except ImportError:
    xgb = None
try:
    import lightgbm as lgb
except ImportError:
    lgb = None

GXX = shutil.which("g++")
CLANG = shutil.which("clang++")
ARM = shutil.which("arm-none-eabi-g++")

warnings.filterwarnings("ignore")


def split(X, y, seed=0):
    return train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y if y.dtype.kind in "iu" else None)


def int_digits():
    """Digits pixels (0..16) as integer features, a 3-class subset to keep it quick."""
    X, y = load_digits(return_X_y=True)
    keep = y < 3
    return X[keep], y[keep]


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def export(self, model, X, **kw):
        path = os.path.join(self.tmp, "m%d.hpp" % len(os.listdir(self.tmp)))
        return T.export_trees(model, X, path, namespace="m", **kw)

    def check_compiled(self, e, X, **kw):
        if GXX is None:
            self.skipTest("no g++")
        e.verify(X, cxx=GXX, **kw)


class IncludeDir(Base):
    def test_include_dir(self):
        from sklearn.tree import DecisionTreeClassifier
        X = np.array([[0.0], [1.0], [2.0], [3.0]])
        model = DecisionTreeClassifier().fit(X, [0, 0, 1, 1])
        for include_dir, line in (("", '#include "qtree.hpp"\n'), ("tinymind", "#include <tinymind/qtree.hpp>\n")):
            with open(self.export(model, X, include_dir=include_dir).path) as fh:
                lines = [text for text in fh if "qtree.hpp" in text]
            self.assertEqual(lines, [line])


class ThresholdRules(unittest.TestCase):
    def test_integer_grid_matches_brute_force(self):
        q = T.FeatureQuant.integer(1, "int8")
        grid = np.arange(-128, 128)
        for t in (-130.0, -128.0, -127.5, -0.5, 0.0, 3.5, 4.0, 4.000001, 126.5, 127.0, 200.0):
            for strict in (False, True):
                kind, thr = q.threshold(0, t, strict)
                want = (grid < t) if strict else (grid <= t)
                got = {"left": np.ones_like(want), "right": np.zeros_like(want)}.get(kind)
                if got is None:
                    got = grid <= thr
                np.testing.assert_array_equal(got, want, err_msg="t=%r strict=%r" % (t, strict))

    def test_quantize_matches_rounding_contract(self):
        q = T.FeatureQuant(np.array([0.5], np.float32), np.array([3]), "int8")
        x = np.array([[-1.25], [-0.25], [0.25], [0.75], [1000.0], [-1000.0]])
        # x / 0.5 = -2.5, -0.5, 0.5, 1.5 -> ties away from zero -> -3, -1, 1, 2; then + 3, clamped.
        np.testing.assert_array_equal(q.quantize(x)[:, 0], [0, 2, 4, 5, 127, -128])

    def test_quantize_rounds_to_nearest_exactly(self):
        # Adding 0.5 rounds the sum: it gave 1 for the largest float below a
        # half, and moved an odd number from 2^23 to 2^24 by one.
        below = float(np.nextafter(np.float32(0.5), np.float32(0.0)))
        q = T.FeatureQuant(np.array([1.0], np.float32), np.array([0]), "int16")
        x = np.array([[below], [-below], [0.5], [-0.5], [np.nan], [np.inf], [-np.inf]])
        np.testing.assert_array_equal(q.quantize(x)[:, 0], [0, 0, 1, -1, 0, 32767, -32768])
        q = T.FeatureQuant(np.array([1.0], np.float32), np.array([-8388609]), "int16")
        np.testing.assert_array_equal(q.quantize(np.array([[8388609.0], [8388611.0]]))[:, 0], [0, 2])

    def test_integer_quant_rejects_non_integers(self):
        with self.assertRaises(ValueError):
            T.FeatureQuant.integer(1).quantize(np.array([[1.5]]))
        with self.assertRaises(ValueError):
            T.FeatureQuant.integer(1).quantize(np.array([[300.0]]))


class IntegerFeaturesAreExact(Base):
    """On integer features every split is reproduced exactly, so the export
    must agree with the original on held-out data, sample for sample."""

    def run_exact(self, model, X, y, **kw):
        Xtr, Xte, ytr, _ = split(X, y)
        model.fit(Xtr, ytr)
        e = self.export(model, Xtr, quant=T.FeatureQuant.integer(X.shape[1], "int8"), **kw)
        self.assertEqual(e.agreement(Xte), 1.0, e.report)
        self.check_compiled(e, Xte[:40])
        return e

    def test_decision_tree(self):
        self.run_exact(DecisionTreeClassifier(max_depth=6, random_state=0), *int_digits())

    def test_random_forest_soft_vote(self):
        X, y = int_digits()
        self.run_exact(RandomForestClassifier(n_estimators=8, max_depth=6, random_state=0), X, y, voting="soft")

    def test_gradient_boosting_multiclass(self):
        self.run_exact(GradientBoostingClassifier(n_estimators=10, max_depth=3, random_state=0), *int_digits())

    def test_gradient_boosting_binary(self):
        X, y = int_digits()
        self.run_exact(GradientBoostingClassifier(n_estimators=10, max_depth=3, random_state=0), X, (y == 1).astype(int))

    @unittest.skipIf(xgb is None, "xgboost not installed")
    def test_xgboost_multiclass(self):
        self.run_exact(xgb.XGBClassifier(n_estimators=10, max_depth=3), *int_digits())

    @unittest.skipIf(xgb is None, "xgboost not installed")
    def test_xgboost_binary(self):
        X, y = int_digits()
        self.run_exact(xgb.XGBClassifier(n_estimators=10, max_depth=3), X, (y == 1).astype(int))

    @unittest.skipIf(lgb is None, "lightgbm not installed")
    def test_lightgbm_multiclass(self):
        self.run_exact(lgb.LGBMClassifier(n_estimators=10, num_leaves=7, verbose=-1), *int_digits())

    @unittest.skipIf(lgb is None, "lightgbm not installed")
    def test_lightgbm_binary(self):
        X, y = int_digits()
        self.run_exact(lgb.LGBMClassifier(n_estimators=10, num_leaves=7, verbose=-1), X, (y == 1).astype(int))

    def test_hard_vote_matches_its_own_definition(self):
        # A hard vote can differ from scikit-learn's probability-averaging
        # predict, so check it against a direct vote over the trees instead.
        X, y = int_digits()
        Xtr, Xte, ytr, _ = split(X, y)
        rf = RandomForestClassifier(n_estimators=8, max_depth=6, random_state=0).fit(Xtr, ytr)
        e = self.export(rf, Xtr, quant=T.FeatureQuant.integer(X.shape[1]))
        votes = np.zeros((len(Xte), 3), np.int64)
        for est in rf.estimators_:
            votes[np.arange(len(Xte)), est.predict(Xte).astype(int)] += 1
        np.testing.assert_array_equal(e.predict(Xte), votes.argmax(1))
        self.check_compiled(e, Xte[:40])


class CalibratedFloatFeatures(Base):
    """Real-valued features on a min/max int8 grid: agreement is not exact
    (a sample within one grid step of a threshold can flip), so it is held to
    a floor on held-out data, and the compiled header to bit-exactness."""

    def run_float(self, model, loader, floor, **kw):
        X, y = loader(return_X_y=True)
        Xtr, Xte, ytr, _ = split(X, y)
        model.fit(Xtr, ytr)
        e = self.export(model, Xtr, **kw)
        self.assertGreaterEqual(e.agreement(Xte), floor, e.report)
        self.check_compiled(e, Xte[:40])
        return e

    def test_random_forest_hard(self):
        self.run_float(RandomForestClassifier(n_estimators=10, max_depth=5, random_state=0), load_wine, 0.95)

    def test_random_forest_soft(self):
        self.run_float(RandomForestClassifier(n_estimators=10, max_depth=5, random_state=0), load_wine, 0.97, voting="soft")

    def test_extra_trees(self):
        self.run_float(ExtraTreesClassifier(n_estimators=10, max_depth=5, random_state=0), load_iris, 0.95)

    def test_gradient_boosting(self):
        self.run_float(GradientBoostingClassifier(n_estimators=20, max_depth=3, random_state=0), load_breast_cancer, 0.98)

    @unittest.skipIf(xgb is None, "xgboost not installed")
    def test_xgboost(self):
        self.run_float(xgb.XGBClassifier(n_estimators=20, max_depth=3), load_wine, 0.97)

    @unittest.skipIf(lgb is None, "lightgbm not installed")
    def test_lightgbm(self):
        self.run_float(lgb.LGBMClassifier(n_estimators=20, num_leaves=7, verbose=-1), load_wine, 0.97)


class FeatureGrid(Base):
    """from_data must spread each feature's calibration range over the whole
    grid. Features whose range excludes 0 (every iris and wine feature) need a
    zero point outside [qmin, qmax]; clipping it saturated most of the grid."""

    def test_calibration_range_covers_the_whole_grid(self):
        for loader in (load_iris, load_wine):
            X, _ = loader(return_X_y=True)
            for dtype in ("int8", "uint8", "int16"):
                q = T.FeatureQuant.from_data(X, dtype)
                Q = q.quantize(X)
                np.testing.assert_array_equal(Q.min(axis=0), q.qmin, "%s %s" % (loader.__name__, dtype))
                np.testing.assert_array_equal(Q.max(axis=0), q.qmax, "%s %s" % (loader.__name__, dtype))

    def test_offset_features_keep_their_resolution(self):
        # Petal width from the other three iris features: all strictly positive.
        X, _ = load_iris(return_X_y=True)
        Xr, yr = X[:, :3], X[:, 3]
        m = RandomForestRegressor(n_estimators=8, max_depth=4, random_state=0).fit(Xr, yr)
        e = self.export(m, Xr, quant=T.FeatureQuant.from_data(Xr, "int16"))
        self.assertLess(e.agreement(Xr), 0.01 * float(yr.max() - yr.min()), e.report)
        self.check_compiled(e, Xr[:40])

    def test_far_offset_falls_back_to_a_range_with_zero(self):
        # A zero point this far out would overflow quantizeFeatures' int32 sum,
        # so that one feature is widened to include 0. The other keeps its grid.
        rng = np.random.RandomState(0)
        X = np.stack([1.0e6 + rng.uniform(0.0, 1.0e-3, 200), rng.uniform(5.0, 6.0, 200)], axis=1)
        q = T.FeatureQuant.from_data(X, "int8")
        self.assertTrue(q.qmin <= q.zero_point[0] <= q.qmax, q.zero_point)
        self.assertEqual(q.quantize(X)[:, 0].max(), q.qmax)
        self.assertLess(q.zero_point[1], q.qmin)
        np.testing.assert_array_equal(q.quantize(X)[:, 1].min(), q.qmin)
        y = (X[:, 1] > 5.5).astype(int)
        e = self.export(DecisionTreeClassifier(max_depth=2, random_state=0).fit(X, y), X, quant=q)
        self.check_compiled(e, X[:40])

    def test_zero_point_limit(self):
        T.FeatureQuant([1.0, 1.0], [T._ZP_LIMIT, -T._ZP_LIMIT])
        for zp in (T._ZP_LIMIT + 1, -T._ZP_LIMIT - 1):
            with self.assertRaises(ValueError):
                T.FeatureQuant([1.0], [zp])


class Regressors(Base):
    """Regressors return raw / kOutputScale. Error against the original is held
    to a small fraction of the target range on held-out data."""

    def run_reg(self, model, quant_dtype="int16"):
        X, y = load_diabetes(return_X_y=True)
        Xtr, Xte, ytr, _ = train_test_split(X, y, test_size=0.3, random_state=0)
        model.fit(Xtr, ytr)
        e = self.export(model, Xtr, quant=T.FeatureQuant.from_data(Xtr, quant_dtype))
        rng = float(y.max() - y.min())
        err = e.agreement(Xte)
        self.assertLess(err, 0.05 * rng, e.report)
        self.check_compiled(e, Xte[:40])
        return e

    def test_decision_tree(self):
        self.run_reg(DecisionTreeRegressor(max_depth=5, random_state=0))

    def test_random_forest(self):
        self.run_reg(RandomForestRegressor(n_estimators=8, max_depth=5, random_state=0))

    def test_gradient_boosting(self):
        self.run_reg(GradientBoostingRegressor(n_estimators=20, max_depth=3, random_state=0))

    @unittest.skipIf(xgb is None, "xgboost not installed")
    def test_xgboost(self):
        self.run_reg(xgb.XGBRegressor(n_estimators=20, max_depth=3))

    @unittest.skipIf(lgb is None, "lightgbm not installed")
    def test_lightgbm(self):
        self.run_reg(lgb.LGBMRegressor(n_estimators=20, num_leaves=7, verbose=-1))

    def test_leaf_rounding_is_negligible_on_integer_features(self):
        # With exact splits only the int32 leaf rounding remains: tiny.
        X, y = int_digits()
        yr = y.astype(float) * 10.0 + X[:, 20]
        Xtr, Xte, ytr, _ = train_test_split(X, yr, test_size=0.3, random_state=0)
        m = GradientBoostingRegressor(n_estimators=20, max_depth=3, random_state=0).fit(Xtr, ytr)
        e = self.export(m, Xtr, quant=T.FeatureQuant.integer(X.shape[1]))
        self.assertLess(e.agreement(Xte), 1e-6 * float(yr.max() - yr.min()))


class Toolchains(Base):
    """The same header under both compilers and both language levels, other
    input dtypes, and a freestanding cross-compile without float support."""

    def model(self):
        X, y = load_wine(return_X_y=True)
        m = GradientBoostingClassifier(n_estimators=10, max_depth=3, random_state=0).fit(X, y)
        return m, X

    def test_compilers_and_standards(self):
        m, X = self.model()
        e = self.export(m, X)
        for cxx in (GXX, CLANG):
            if cxx is None:
                continue
            for std in ("c++14", "c++17"):
                e.verify(X[:30], cxx=cxx, std=std)

    def test_uint8_and_int16_grids(self):
        m, X = self.model()
        for dtype in ("uint8", "int16"):
            e = self.export(m, X, quant=T.FeatureQuant.from_data(X, dtype))
            self.assertIn("typedef %s InputType" % T._DTYPES[dtype][2], open(e.path).read())
            self.check_compiled(e, X[:30])

    def test_quantize_features_rounds_to_nearest_exactly(self):
        # The header against the importer's reference where adding 0.5 is
        # wrong, on both sides of each value, and against the expected values.
        if GXX is None:
            self.skipTest("no g++")
        X = np.arange(40.0).reshape(-1, 1)
        m = DecisionTreeRegressor(max_depth=2, random_state=0).fit(X, X[:, 0])
        below = float(np.nextafter(np.float32(0.5), np.float32(0.0)))
        for zp, x, want in (
                (0, [below, -below, 0.5, -0.5, 1.5, 1e30, -1e30, np.nan, np.inf, -np.inf],
                 [0, 0, 1, -1, 2, 32767, -32768, 0, 32767, -32768]),
                (-8388609, [8388609.0, 8388611.0, 8388610.0], [0, 2, 1]),
                (8388609, [-8388609.0, -8388611.0, -8388610.0], [0, -2, -1])):
            e = self.export(m, X, quant=T.FeatureQuant(np.array([1.0], np.float32), np.array([zp]), "int16"))
            np.testing.assert_array_equal(e.quant.quantize(np.array(x).reshape(-1, 1))[:, 0], want)
            src = os.path.join(self.tmp, "round.cpp")
            exe = os.path.join(self.tmp, "round")
            with open(src, "w") as fh:
                fh.write('#include <cstdio>\n#include <cstdlib>\n#include "%s"\n' % e.path)
                fh.write("int main(int argc, char** argv)\n{\n"
                         "    for (int a = 1; a < argc; ++a)\n    {\n"
                         "        const float x = std::strtof(argv[a], nullptr);\n"
                         "        m::InputType q;\n        m::quantizeFeatures(&x, &q);\n"
                         '        std::printf("%d\\n", static_cast<int>(q));\n    }\n    return 0;\n}\n')
            subprocess.run([GXX, "-std=c++14", "-O2", "-Wall", "-Wextra", "-Werror", "-fsanitize=undefined,float-cast-overflow",
                            "-fno-sanitize-recover=all", "-DTINYMIND_ENABLE_QUANTIZATION=1", "-DTINYMIND_ENABLE_FLOAT=1",
                            *("-I" + d for d in T._repo_include_dirs()), src, "-o", exe], check=True)
            got = subprocess.run([exe] + [repr(float(v)) for v in x], check=True, capture_output=True, text=True).stdout
            self.assertEqual([int(v) for v in got.split()], want)

    @unittest.skipIf(ARM is None, "no arm-none-eabi-g++")
    def test_freestanding_cortex_m0plus(self):
        # No float, no stdlib: the deployable shape. predict<> under every policy.
        m, X = self.model()
        e = self.export(m, X)
        src = os.path.join(self.tmp, "fs.cpp")
        with open(src, "w") as fh:
            fh.write('#include "%s"\n' % e.path)
            fh.write("int run(const m::InputType* x)\n{\n"
                     "    return static_cast<int>(m::predict<tinymind::QTreeInlineEval>(x)\n"
                     "        + m::predict<tinymind::QTreeCompactEval>(x) + m::predict<tinymind::QTreeWalkEval>(x));\n}\n")
        inc = ["-I" + d for d in T._repo_include_dirs()]
        for std in ("c++14", "c++17"):
            subprocess.run([ARM, "-std=" + std, "-mcpu=cortex-m0plus", "-mthumb", "-mfloat-abi=soft", "-O2",
                            "-Wall", "-Wextra", "-Werror", "-Wpedantic", "-c", src, "-o", os.devnull] + inc,
                           check=True, capture_output=True, text=True)


def anomaly_data(seed=0, integer=False):
    """Two normal clusters in 4 features, plus uniform outliers for testing."""
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(0, 1, (900, 4)), rng.normal([3, -2, 0, 1], 0.5, (300, 4))])
    out = rng.uniform(-6, 6, (100, 4))
    if integer:
        X, out = np.round(X * 10), np.round(out * 10)
    return X, out


class IsolationForests(Base):
    """IsolationForest: the summed path length, scikit-learn's score_samples
    rebuilt from it, and predict() through kAnomalyThreshold."""

    def test_float_features(self):
        X, out = anomaly_data()
        m = IsolationForest(n_estimators=40, random_state=0).fit(X)
        e = self.export(m, X)
        self.assertEqual(e.task, "anomaly")
        held_out = np.vstack([anomaly_data(seed=1)[0][:300], out])
        # A sample within a grid step of a split can flip; the int8 grid holds
        # agreement above 99% and the score within 0.02.
        self.assertGreaterEqual(e.agreement(held_out), 0.99, e.report)
        self.assertLess(np.max(np.abs(e.score_samples(held_out) - m.score_samples(held_out))), 0.02)
        # The outliers are found: almost all of the uniform samples.
        self.assertGreater(np.mean(e.predict(out)), 0.9)
        self.check_compiled(e, held_out[:60])

    def test_integer_features_are_exact(self):
        # On integer features every split is exact; only the leaves' rounding
        # (to 2^-k of a path step) is left, so predictions match sample for
        # sample and scores to 1e-6.
        X, out = anomaly_data(integer=True)
        for kw in (dict(), dict(max_features=0.5), dict(contamination=0.1, max_samples=64)):
            m = IsolationForest(n_estimators=30, random_state=0, **kw).fit(X)
            e = self.export(m, X, quant=T.FeatureQuant.integer(4, "int8"))
            both = np.vstack([X, out])
            self.assertEqual(e.agreement(both), 1.0, "%s: %s" % (kw, e.report))
            self.assertLess(np.max(np.abs(e.score_samples(both) - m.score_samples(both))), 1e-6, kw)
            self.check_compiled(e, both[::25])

    def test_contamination_sets_the_threshold(self):
        X, _ = anomaly_data(integer=True)
        m = IsolationForest(n_estimators=30, contamination=0.1, random_state=0).fit(X)
        e = self.export(m, X, quant=T.FeatureQuant.integer(4, "int8"))
        self.assertAlmostEqual(float(np.mean(e.predict(X))), 0.1, delta=0.005)
        with open(e.path) as fh:
            self.assertIn("kAnomalyThreshold = %d;" % e.anomaly_threshold, fh.read())

    def test_feature_subsets_are_mapped_back(self):
        # Plant the defect: ignore estimators_features_, so each tree splits
        # on its own subset's column numbers. The path sums then disagree
        # with score_samples sample by sample, and export must refuse.
        X, _ = anomaly_data()
        m = IsolationForest(n_estimators=10, max_features=0.5, random_state=0).fit(X)
        good = T._iforest_tree
        T._iforest_tree = lambda est, features: good(est, list(range(len(features))))
        try:
            with self.assertRaises(ValueError) as ctx:
                self.export(m, X)
            self.assertIn("does not reproduce", str(ctx.exception))
        finally:
            T._iforest_tree = good

    def test_freestanding_cortex_m0plus(self):
        if ARM is None:
            self.skipTest("no arm-none-eabi-g++")
        X, _ = anomaly_data(integer=True)
        m = IsolationForest(n_estimators=10, max_samples=64, random_state=0).fit(X)
        e = self.export(m, X, quant=T.FeatureQuant.integer(4, "int8"))
        src = os.path.join(self.tmp, "fs.cpp")
        with open(src, "w") as fh:
            fh.write('#include "%s"\n' % e.path)
            fh.write("int run(const m::InputType* x)\n{\n"
                     "    return static_cast<int>(m::predict<tinymind::QTreeCompactEval>(x));\n}\n")
        inc = ["-I" + d for d in T._repo_include_dirs()]
        subprocess.run([ARM, "-std=c++14", "-mcpu=cortex-m0plus", "-mthumb", "-mfloat-abi=soft", "-O2",
                        "-Wall", "-Wextra", "-Werror", "-Wpedantic", "-c", src, "-o", os.devnull] + inc,
                       check=True, capture_output=True, text=True)


class Rejections(Base):
    def test_nan_calibration(self):
        X, y = load_iris(return_X_y=True)
        m = DecisionTreeClassifier(max_depth=2).fit(X, y)
        Xn = X.copy()
        Xn[0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.export(m, Xn)

    def test_multi_output_tree(self):
        X, y = load_iris(return_X_y=True)
        m = DecisionTreeRegressor(max_depth=2).fit(X, np.stack([y, y], axis=1))
        with self.assertRaises(ValueError):
            self.export(m, X)

    def test_unsupported_model(self):
        from sklearn.linear_model import LogisticRegression
        X, y = load_iris(return_X_y=True)
        with self.assertRaises(ValueError):
            self.export(LogisticRegression(max_iter=200).fit(X, y), X)

    def test_base_check_catches_a_parsing_error(self):
        # Plant a parsing defect: shift every scikit-learn threshold. The
        # measured base then varies by sample, and export must refuse.
        X, y = load_diabetes(return_X_y=True)
        m = GradientBoostingRegressor(n_estimators=10, max_depth=3, random_state=0).fit(X, y)
        good = T._sklearn_tree

        def shifted(est, value_fn):
            tree = good(est, value_fn)
            for n in tree.nodes:
                if n.feature >= 0:
                    n.threshold += 0.01
            return tree

        T._sklearn_tree = shifted
        try:
            with self.assertRaises(ValueError) as ctx:
                self.export(m, X)
            self.assertIn("does not reproduce", str(ctx.exception))
        finally:
            T._sklearn_tree = good


if __name__ == "__main__":
    unittest.main()
