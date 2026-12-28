"""Offline tests for ImageNetV2 indexing, rank semantics, transitions and evidence guards."""

from hashlib import sha256
from http.client import IncompleteRead
from io import BytesIO
import lzma
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import artifact
import audit
import benchmark
import catalog
import corpus
import report
import run_catalog
import sparse_core
import sweep
from metrics import Measurement, order
from protocol import ALL, CPU, STEM, WIDTH, WITNESS, unpack
from witnesses import Cases, COUNTS, lane_rows


def vector(*pairs):
    row = bytearray(WIDTH)
    for i, value in pairs:
        row[i] = value
    return bytes(row)


def predictions(base, variant):
    return {mode: variant if mode in ("first", "single") else base for mode in ALL}


class CompilerInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.integer = artifact.canonical("integer").decode("ascii")
        cls.mixed = artifact.canonical("mixed").decode("ascii")
        cls.channels = artifact.read(artifact.ROOT / "channels.json")

    def test_constants(self):
        params, rows, payloads = artifact.inputs()
        self.assertEqual(len(params), 32)
        self.assertEqual(sum(map(len, rows)), 8224)
        self.assertEqual(sum(map(len, payloads["common"])), 992)
        self.assertEqual(rows[4][134], 114082)
        self.assertEqual(params[4][-1], 1028)

    def test_rescale_sweep(self):
        report = artifact.read(sweep.REPORT)
        self.assertEqual(report["coverage"], [h-l+1 for *_, l, h in self.channels])
        self.assertEqual(sum(report["coverage"]), report["distinct"])
        self.assertEqual(len(report["changes"]), 12)
        self.assertEqual(report["attainable"], list(sweep.attainable()))
        self.assertEqual(sum(report["attainable"]), 6746856)
        for name in sweep.MODES:
            with self.subTest(name):
                model = sweep.fragment(name)
                self.assertNotIn(b"tosa.conv2d", model)
                self.assertIn(b"%arg0: tensor<1x112x112x32xi32>", model)
                self.assertEqual(sha256(model).hexdigest(), report["mlir_sha256"][name])

    def test_changed_filter_or_table(self):
        for original, other in (("0xE0C5", "0xDFC5"), ("0x000000C09D", "0x000000C09E"),
                                ("0, 257, 514", "0, 258, 514")):
            with self.subTest(original), self.assertRaises(ValueError):
                artifact.extract(self.mixed, self.integer.replace(original, other), self.channels)

    def test_wrong_decimal(self):
        with self.assertRaisesRegex(ValueError, "binary32"):
            artifact.extract(self.mixed.replace("0.00318777096", "0.00318777"),
                             self.integer, self.channels)

    def test_changed_graph_edge(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            changed = self.integer.replace("gather %16, %25", "gather %16, %19")
            self.assertNotEqual(self.integer, changed)
            (root / "integer.mlir").write_text(changed[:-1], encoding="ascii")
            with patch.object(artifact, "ROOT", root), self.assertRaisesRegex(ValueError, "input changed"):
                artifact.canonical("integer")


class Catalogue(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trials, cls.raw, cls.ref, cls.alt = catalog.catalogue()

    def test_reachability(self):
        self.assertEqual((len(self.raw), len(self.trials)), (224*224*3, 12))
        params, _, _ = artifact.inputs()
        for k, (channel, acc, values) in enumerate(self.trials):
            w, z, *_ = params[channel]
            self.assertEqual(len(values), 27)
            self.assertEqual(catalog.dot(values, w, z), acc)
            self.assertNotEqual(self.ref[k*7168+channel], self.alt[k*7168+channel])
        self.assertEqual(sha256(run_catalog.source("single")).hexdigest(), run_catalog.SINGLE)

    def test_sparse_lookup(self):
        a, b, delta = sparse_core.constants()
        self.assertEqual((a[4], b[4], delta[4]), (114082, 168773, 1))
        self.assertEqual((a[10], b[10], delta[10]), (31413, 1 << 30, -1))
        negative = len([d for d in delta if d < 0])
        self.assertEqual((negative, delta.count(1)), (3, 8))
        for k, (channel, x, _) in enumerate(self.trials):
            index = 2 * k * 112 * 32 + channel
            self.assertIn(x, (a[channel], b[channel]))
            self.assertEqual((self.alt[index] + delta[channel]) & 255, self.ref[index])

    def test_sparse_rejects_unsupported_rows(self):
        for gaps in ([(0, 3, 1), (0, 4, -1)], [(0, 3, 1), (0, 4, 1), (0, 5, 1)]):
            with self.subTest(gaps), patch("sparse_core.corrections", return_value=gaps):
                with self.assertRaisesRegex(ValueError, "wider correction"):
                    sparse_core.sparse([None] * 32, [])

    def test_unreachable_inside_band(self):
        with self.assertRaisesRegex(ValueError, "unreachable accumulator"):
            catalog.patch([2], 0, 1)
        with self.assertRaisesRegex(ValueError, "outside"):
            catalog.patch([1], 1, 130)

    def test_incorrect_device_bytes(self):
        with self.assertRaisesRegex(ValueError, "401,408"):
            catalog.compare(self.alt[1:], self.ref, self.alt, "single")
        with patch("builtins.print"), self.assertRaisesRegex(ValueError, "mismatch"):
            catalog.compare(self.alt, self.ref, self.alt, "mixed")

    def test_changed_site(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "mutated.sites.xz"
            data = bytearray(lzma.decompress((catalog.ROOT / "matched.sites.xz").read_bytes()))
            data[4] ^= 1
            path.write_bytes(lzma.compress(data))
            with self.assertRaises(ValueError):
                catalog.census("matched", path)


class Deployment(unittest.TestCase):
    def test_compiler_lock_matches_parent(self):
        lock = (catalog.ROOT.parents[1] / "requirements-iree.txt").read_text().splitlines()
        parent = (catalog.ROOT.parents[2] / "requirements.txt").read_text().splitlines()
        requirements = [line for line in lock if not line.startswith("#")]
        self.assertEqual(len(requirements), 9)
        self.assertTrue(set(requirements).issubset(parent))

    def test_public_sparse_results(self):
        totals = artifact.read(catalog.ROOT / "sparse.json")
        for name in corpus.SPLITS:
            original = artifact.read(catalog.ROOT / f"{name}.json")
            current = totals[name]
            self.assertEqual(current["input_digest_of_row_digests"],
                             original["ordered_crop_hashes_sha256"])
            self.assertEqual(current["score_bytes_sha256"],
                             original["scores"]["modes"]["default"]["sha256"])
            self.assertEqual(current["stem_bytes"], 112*112*32*10000)
            self.assertEqual(current["score_bytes"], 1001*10000)

    def test_timing_replay(self):
        for path in benchmark.PUBLISHED:
            data = artifact.read(path)
            benchmark.verify(data)
            data["summary"]["wall_ms"]["sparse_faster_blocks"] += 1
            with self.assertRaisesRegex(ValueError, "summary"):
                benchmark.verify(data)
            data["blocks"][0].reverse()
            with self.assertRaisesRegex(ValueError, "order"):
                benchmark.verify(data)


class Corpus(unittest.TestCase):
    def test_size_digest_and_eof(self):
        digest = sha256(b"123").hexdigest()
        out = BytesIO()
        corpus.verify(BytesIO(b"123"), 3, digest, out)
        self.assertEqual(out.getvalue(), b"123")
        with self.assertRaises(IncompleteRead):
            corpus.verify(BytesIO(b"12"), 3, digest)
        for data in (b"132", b"1234"):
            with self.assertRaises(ValueError):
                corpus.verify(BytesIO(data), 3, digest)

    def test_malformed_cache_is_never_replaced(self):
        with TemporaryDirectory() as directory:
            cache = Path(directory)
            name = cache / "imagenetv2-matched-frequency.tar.gz"
            with patch("corpus.urlopen", side_effect=AssertionError("network used")):
                with self.assertRaises(ValueError):
                    corpus.archive(cache, "matched", True)
                name.write_bytes(b"junk")
                with self.assertRaises(ValueError):
                    corpus.archive(cache, "matched", False)
            self.assertEqual(name.read_bytes(), b"junk")

    @patch.multiple("corpus", CLASSES=2, REPEATS=2)
    def test_numeric_labels_and_stable_order(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "samples.tar"
            def emit(names):
                with tarfile.open(path, "w") as dst:
                    for label, name in names:
                        key = f"imagenetv2-matched-frequency-format-val/{label}/{name:040x}.jpeg"
                        info = tarfile.TarInfo(key)
                        info.size = 1
                        dst.addfile(info, BytesIO(bytes([name])))
            names = [(1, 7), (1, 1), (0, 2), (0, 0)]
            emit(names)
            cases = corpus.samples(path, "matched")
            self.assertEqual([(item.label, item.read()[0]) for item in cases],
                             [(1, 0), (2, 1), (1, 2), (2, 7)])
            for extra in ([(1, 1)], [("..", 2)], [("00", 2)], []):
                emit(names[:-1] + extra)
                with self.assertRaises(ValueError):
                    corpus.samples(path, "matched")


class Metrics(unittest.TestCase):
    def test_cutoff_ties_and_background(self):
        tied = order(vector((1, 17), (2, 17)), 5)
        self.assertEqual((tied.rank, tied.best, tied.worst), (5, 2, 1000))
        self.assertEqual(tied.leaders, (1, 2, 0, 3, 4))
        self.assertEqual(tied.ties, (True, True))
        self.assertEqual(order(bytes(WIDTH), 1).leaders[0], 0)
        with self.assertRaises(ValueError):
            order(bytes(WIDTH), 0)
        with self.assertRaises(ValueError):
            order(bytes(WIDTH - 1), 1)

    def test_ties_and_paired_transitions(self):
        samples = Measurement()
        base = vector((1, 255))
        other = vector((2, 245))
        samples.observe(predictions(base, other))  # loses label 1
        samples.observe(predictions(base, other))  # gains label 2
        samples.observe(predictions(base, other))  # both miss 3
        samples.observe(predictions(vector((4, 5), (5, 5)), vector((4, 8))))  # both hit 4
        table = samples.report()["modes"]["first"]
        top1 = table["top1"]
        self.assertEqual([top1[k] for k in ("lost", "gained", "both_wrong", "both_correct")],
                         [1, 1, 1, 1])
        self.assertEqual((top1["changed_set"], top1["correct"]), (3, 2))
        self.assertEqual((top1["guaranteed_lost"], top1["guaranteed_gained"]), (1, 1))
        self.assertEqual(table["top5"]["tied_cutoff"], 4)
        self.assertEqual((table["errors"]["changed"], table["errors"]["absolute_sum"],
                          table["errors"]["maximum"]), (8, 1508, 255))

    def test_signed_logits_and_broken_repair(self):
        source, wrong = vector((1, 128)), vector((1, 127))
        errors = Measurement(signed=True)
        observed = errors.observe(predictions(source, wrong))
        self.assertEqual((observed["source"].rank, observed["single"].rank), (1000, 0))
        self.assertEqual(errors.errors["single"].maximum, 255)
        with self.assertRaises(ValueError):
            errors.observe({**predictions(source, wrong), "portable": wrong})

    def test_exact_overlap(self):
        views = {"a": [(b"1", b"A", 1, b"a"), (b"2", b"B", 2, b"b")],
                 "b": [(b"1", b"A", 1, b"a"), (b"3", b"B", 3, b"b")]}
        report = audit.overlap(views)
        self.assertEqual(report["encoded"]["intersection"]["a+b"], 1)
        self.assertEqual(report["cropped"]["with_multiple_labels"], 1)
        views["b"].append((b"4", b"B", 3, b"changed"))
        with self.assertRaises(ValueError):
            audit.overlap(views)

    @patch("audit.TOTAL", 1)
    def test_evidence_shape_and_digest(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "scores.xz"
            block = b"".join(vector((1, 150 + i)) for i in range(len(ALL)))
            digest = sha256(block).hexdigest()
            path.write_bytes(lzma.compress(block))
            rows, = audit.score_rows(path, digest)
            self.assertEqual(tuple(row[1] for row in rows.values()), (150, 151, 152, 153, 154))
            for broken in (block[1:], block + b"z", b"z" + block[1:]):
                path.write_bytes(lzma.compress(broken))
                with self.assertRaises(ValueError):
                    list(audit.score_rows(path, digest))
            with self.assertRaises(ValueError):
                unpack(block)


class Partitions(unittest.TestCase):
    def setUp(self):
        self.cases = Cases(audit.load(audit.directory(STEM) / "channels.json"))
        self.example = [(38 * 112 + 40) * 32 + 5, 114082, 6, 5, 1286660403, 40,
                        983130563, 1124433920]

    def test_detect_profiles_with_exact_graph_names(self):
        for modes in (ALL, CPU, STEM):
            names = modes[-2:] if modes == CPU else modes[1:]
            suffixes = ("",) if modes == STEM else ("", "-taps")
            graphs = {name + suffix: "hash" for name in names for suffix in suffixes}
            self.assertEqual(audit.profile({"tosa_sha256": graphs}), modes)
            graphs.pop(next(iter(graphs)))
            with self.assertRaises(ValueError):
                audit.profile({"tosa_sha256": graphs})

    def test_muzzle_boundary(self):
        case = self.cases.verify(WITNESS.pack(*self.example))
        self.assertEqual(case["coordinate"], [38, 40, 4])
        self.assertEqual(case["thresholds"], [113228, 114082])
        for j in range(len(self.example)):
            values = self.example.copy()
            values[j] += 1
            with self.subTest(j=j), self.assertRaises(ValueError):
                self.cases.verify(WITNESS.pack(*values))

    def test_lane_consistency(self):
        old, new = vector((677, 83), (152, 78)), vector((677, 70), (152, 91))
        outputs = {"default": old, "single": new}
        orders = {k: order(v, 677) for k, v in outputs.items()}
        packed = WITNESS.pack(*self.example)
        self.cases.observe(2676, COUNTS.pack(1, 609, 302827) + packed, outputs, orders)
        self.assertEqual(self.cases.categories, {"strict_lost": 1})
        for counts in ((0, 609, 302827), (3, 609, 302827), (1, 0, 1), (1, 609, 609)):
            with self.assertRaises(ValueError):
                self.cases.observe(2676, COUNTS.pack(*counts) + packed, outputs, orders)

    def test_sentinels_and_limits(self):
        for row in self.cases.tables:
            self.assertEqual((len(row), row[0], row[-1]), (257, -(1 << 30), 1 << 30))
            self.assertEqual(sorted(set(row)), row)
        bad = [record.copy() for record in self.cases.channels]
        bad[0][6] = (1 << 24) + 1
        with self.assertRaises(ValueError):
            Cases(bad)

    @patch("witnesses.TOTAL", 1)
    def test_lane_digest_and_length(self):
        block = COUNTS.pack(1, 609, 302827) + WITNESS.pack(*self.example)
        digest = sha256(block).hexdigest()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "test.xz"
            path.write_bytes(lzma.compress(block))
            self.assertEqual(list(lane_rows(path, digest)), [block])
            for broken in (block[1:], block + b"z", b"z" + block[1:]):
                path.write_bytes(lzma.compress(broken))
                with self.assertRaises(ValueError):
                    list(lane_rows(path, digest))


class Report(unittest.TestCase):
    def test_mask_order_and_ties(self):
        a = order(vector((1, 10), (2, 10)), 1)
        b = order(vector((2, 12), (1, 8)), 1)
        self.assertEqual(report.encode(a, b), 0b11011101)
        self.assertEqual(report.encode(b, a), 0b11011110)
        self.assertEqual(report.encode(b, b), 0b10001100)
        # A different winner can preserve the same top-five set.
        self.assertEqual(report.encode(a, b) & 32, 0)

    def test_json_cannot_terminate_script(self):
        text = report.OPEN + "{}" + report.CLOSE
        result = report.replace(text, {"text": "</script>"})
        self.assertEqual(result.count(report.CLOSE), 1)
        with self.assertRaises(ValueError):
            report.replace(text + text, {})

    def test_published_tables_are_current(self):
        for cn, file in ((False, "README.md"), (True, "README.zh-CN.md")):
            intro = (report.HERE / file).read_text(encoding="utf-8")
            self.assertEqual(report.table_section(intro, cn), intro)


if __name__ == "__main__":
    unittest.main()
